# Copyright 2024 NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from __future__ import annotations

import os
from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, cast

import numpy as np

from cupynumeric._utils import is_np2_1

from .._array.thunk import perform_unary_reduction
from .._array.util import (
    add_boilerplate,
    check_writeable,
    convert_to_cupynumeric_ndarray,
)
from ..config import BinaryOpCode, UnaryOpCode, UnaryRedCode
from ..settings import settings
from ..types import NdShape

from .._utils.profiling import profiling_wrapper

if TYPE_CHECKING:
    from typing import Sequence, TypeAlias
    import numpy.typing as npt

    from .._array.array import ndarray
    from ..types import CastingKind

    PostResolutionCheckFunc: TypeAlias = Callable[
        [ndarray, ndarray, Any, Any, BinaryOpCode],
        tuple[ndarray, ndarray, BinaryOpCode],
    ]


_UNARY_DOCSTRING_TEMPLATE = """{}

Parameters
----------
x : array_like
    Input array.
out : ndarray, or None, optional
    A location into which the result is stored. If provided, it must have
    a shape that the inputs broadcast to. If not provided or None,
    a freshly-allocated array is returned. A tuple (possible only as a
    keyword argument) must have length equal to the number of outputs.
where : array_like, optional
    This condition is broadcast over the input. At locations where the
    condition is True, the `out` array will be set to the ufunc result.
    Elsewhere, the `out` array will retain its original value.
    Note that if an uninitialized `out` array is created via the default
    ``out=None``, locations within it where the condition is False will
    remain uninitialized.
**kwargs
    For other keyword-only arguments, see the
    :ref:`ufunc docs <ufuncs.kwargs>`.

Returns
-------
out : ndarray or scalar
    Result.
    This is a scalar if `x` is a scalar.

See Also
--------
numpy.{}

Availability
------------
Multiple GPUs, Multiple CPUs
"""

_MULTIOUT_UNARY_DOCSTRING_TEMPLATE = """{}

Parameters
----------
x : array_like
    Input array.
out : tuple[ndarray or None], or None, optional
    A location into which the result is stored. If provided, it must have
    a shape that the inputs broadcast to. If not provided or None,
    a freshly-allocated array is returned. A tuple (possible only as a
    keyword argument) must have length equal to the number of outputs.
where : array_like, optional
    This condition is broadcast over the input. At locations where the
    condition is True, the `out` array will be set to the ufunc result.
    Elsewhere, the `out` array will retain its original value.
    Note that if an uninitialized `out` array is created via the default
    ``out=None``, locations within it where the condition is False will
    remain uninitialized.
**kwargs
    For other keyword-only arguments, see the
    :ref:`ufunc docs <ufuncs.kwargs>`.

Returns
-------
y1 : ndarray
    This is a scalar if `x` is a scalar.
y2 : ndarray
    This is a scalar if `x` is a scalar.

See Also
--------
numpy.{}

Availability
------------
Multiple GPUs, Multiple CPUs
"""

_BINARY_DOCSTRING_TEMPLATE = """{}

Parameters
----------
x1, x2 : array_like
    Input arrays. If ``x1.shape != x2.shape``, they must be broadcastable
    to a common shape (which becomes the shape of the output).
out : ndarray, None, or tuple[ndarray or None], optional
    A location into which the result is stored. If provided, it must have
    a shape that the inputs broadcast to. If not provided or None,
    a freshly-allocated array is returned. A tuple (possible only as a
    keyword argument) must have length equal to the number of outputs.
where : array_like, optional
    This condition is broadcast over the input. At locations where the
    condition is True, the `out` array will be set to the ufunc result.
    Elsewhere, the `out` array will retain its original value.
    Note that if an uninitialized `out` array is created via the default
    ``out=None``, locations within it where the condition is False will
    remain uninitialized.
**kwargs
    For other keyword-only arguments, see the
    :ref:`ufunc docs <ufuncs.kwargs>`.

Returns
-------
y : ndarray or scalar
    Result.
    This is a scalar if both `x1` and `x2` are scalars.

See Also
--------
numpy.{}

Availability
------------
Multiple GPUs, Multiple CPUs
"""

float_dtypes = ["e", "f", "d"]

complex_dtypes = ["F", "D"]

float_and_complex = float_dtypes + complex_dtypes

integer_dtypes = ["b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"]

all_but_boolean = integer_dtypes + float_and_complex

all_dtypes = ["?"] + all_but_boolean


def predicate_types_of(dtypes: Sequence[str]) -> list[str]:
    return [ty + "?" for ty in dtypes]


def relation_types_of(dtypes: Sequence[str]) -> list[str]:
    return [ty * 2 + "?" for ty in dtypes]


def to_dtypes(chars: str) -> tuple[np.dtype[Any], ...]:
    return tuple(np.dtype(char) for char in chars)


def _get_kind_score(kind: type) -> int:
    if issubclass(kind, np.bool_):
        return 0
    if issubclass(kind, (np.integer, int)):
        return 1
    if issubclass(kind, (np.inexact, float, complex)):
        return 2
    # unknown type, assume higher score
    return 3


def _check_should_use_weak_scalar(key: tuple[str | type, ...]) -> bool:
    """Helper function for promotion, where we need to check whether we
    should use weak promotion for python floats/integers (NEP 50/NumPy 2).
    """
    max_scalar_kind = -1
    max_array_kind = -1

    for in_t in key:
        if isinstance(in_t, str):
            kind = _get_kind_score(np.dtype(in_t).type)
            max_array_kind = max(max_array_kind, kind)
        else:
            kind = _get_kind_score(in_t)
            max_scalar_kind = max(max_scalar_kind, kind)

    all_scalars_or_arrays = max_scalar_kind == -1 or max_array_kind == -1
    return not all_scalars_or_arrays and max_array_kind >= max_scalar_kind


def _check_where(where: Any) -> None:
    if not isinstance(where, bool) or not where:
        raise NotImplementedError("the 'where' keyword is not yet supported")


_MISSING = object()
_STRICT_NATIVE_ENV = "CUPYNUMERIC_UFUNC_NATIVE_STRICT"


class _NativeUfuncModule(Protocol):
    def _has_native_ufunc(self, name: str) -> bool: ...
    def _try_unary(
        self, name: str, input: Any, out: Any | None = None
    ) -> Any | None: ...
    def _try_binary(
        self, name: str, lhs: Any, rhs: Any, out: Any | None = None
    ) -> Any | None: ...


def _load_native_ufunc_module() -> _NativeUfuncModule | None:
    try:
        return cast(
            _NativeUfuncModule, import_module("cupynumeric._lib.ufunc")
        )
    except ModuleNotFoundError as ex:
        if ex.name != "cupynumeric._lib.ufunc":
            raise
        if settings.ufunc_native():
            raise
        return None


_NATIVE_UFUNC_MODULE = _load_native_ufunc_module()


def _find_native_ufunc_name(name: str) -> str | None:
    return (
        name
        if _NATIVE_UFUNC_MODULE is not None
        and _NATIVE_UFUNC_MODULE._has_native_ufunc(name)
        else None
    )


def _default_post_resolution_check(
    arr_x: ndarray,
    arr_y: ndarray,
    obj_x: Any,
    obj_y: Any,
    op_code: BinaryOpCode,
) -> tuple[ndarray, ndarray, BinaryOpCode]:
    """Check whether Python integers fit into integer operand dtypes.
    This check is overloaded by comparisons to always succeed.
    """
    if type(obj_x) is int and arr_x.dtype.kind in "iu":
        # Check if original Python integer fits first operand.
        arr_x.dtype.type(obj_x)
    if type(obj_y) is int and arr_y.dtype.kind in "iu":
        # Check if original Python integer fits second operand.
        arr_y.dtype.type(obj_y)

    return arr_x, arr_y, op_code


T = TypeVar("T")


class ufunc(Generic[T]):
    _types: dict[Any, str]
    _nin: int
    _nout: int
    _op_code: T

    def __init__(
        self,
        name: str,
        doc: str,
        op_code: T,
        *,
        native_ufunc_name: str | None = None,
    ) -> None:
        self._name = name
        self._op_code = op_code
        self._native_ufunc_name = native_ufunc_name
        self.__doc__ = doc

    @property
    def __name__(self) -> str:
        return self._name

    @property
    def nin(self) -> int:
        return self._nin

    @property
    def nout(self) -> int:
        return self._nout

    @property
    def types(self) -> list[str]:
        return [
            f"{''.join(in_tys)}->{''.join(out_tys)}"
            for in_tys, out_tys in self._types.items()
        ]

    @property
    def ntypes(self) -> int:
        return len(self._types)

    @staticmethod
    def _native_options_supported(
        where: bool,
        casting: CastingKind,
        order: str,
        dtype: np.dtype[Any] | None,
    ) -> bool:
        return (
            where is True
            and casting == "same_kind"
            and order == "K"
            and dtype is None
        )

    def _native_dispatch_enabled(self) -> bool:
        return (
            settings.ufunc_native()
            and self._native_ufunc_name is not None
            and _NATIVE_UFUNC_MODULE is not None
        )

    def _raise_strict_native_fallback(self) -> None:
        if os.environ.get(_STRICT_NATIVE_ENV) == "1":
            raise RuntimeError(
                f"native ufunc dispatch fell back for {self._name}"
            )

    def _wrap_native_result(
        self, native_result: Any, out: ndarray | None
    ) -> ndarray:
        from .._array.array import ndarray

        if out is not None:
            return out
        return ndarray._from_native_array_handle(native_result)

    def _maybe_cast_input(
        self, arr: ndarray, to_dtype: np.dtype[Any], casting: CastingKind
    ) -> ndarray:
        if arr.dtype == to_dtype:
            return arr

        if not np.can_cast(arr.dtype, to_dtype, casting=casting):
            raise TypeError(
                f"Cannot cast ufunc '{self._name}' input from "
                f"{arr.dtype} to {to_dtype} with casting rule '{casting}'"
            )

        return arr._astype(to_dtype, temporary=True)

    def _maybe_create_result(
        self,
        out: ndarray | None,
        out_shape: NdShape,
        res_dtype: np.dtype[Any],
        casting: CastingKind,
    ) -> ndarray:
        from .._array.array import ndarray

        if out is None:
            return ndarray._from_inputs(out_shape, res_dtype)
        elif out.dtype != res_dtype:
            if not np.can_cast(res_dtype, out.dtype, casting=casting):
                raise TypeError(
                    f"Cannot cast ufunc '{self._name}' output from "
                    f"{res_dtype} to {out.dtype} with casting rule "
                    f"'{casting}'"
                )
            return ndarray._from_inputs(out.shape, res_dtype)
        else:
            return out

    @staticmethod
    def _maybe_cast_output(out: ndarray | None, result: ndarray) -> ndarray:
        if out is None or out is result:
            return result
        out._thunk.convert(result._thunk, warn=False)
        return out

    @staticmethod
    def _maybe_convert_output_to_cupynumeric_ndarray(
        out: ndarray | npt.NDArray[Any] | None,
    ) -> ndarray | None:
        from .._array.array import ndarray

        if out is None:
            return None
        if isinstance(out, ndarray):
            return out
        if isinstance(out, np.ndarray):
            return convert_to_cupynumeric_ndarray(out, share=True)
        raise TypeError("return arrays must be of ArrayType")

    def _prepare_single_output(
        self,
        positional_out: Any = _MISSING,
        *,
        out: ndarray | npt.NDArray[Any] | tuple[Any, ...] | None,
    ) -> ndarray | None:
        if positional_out is not _MISSING:
            if out is not None:
                raise TypeError(
                    "cannot specify 'out' as both a positional and keyword "
                    "argument"
                )
            computed_out = positional_out
        else:
            computed_out = out

        if isinstance(computed_out, tuple):
            outputs = tuple(
                self._maybe_convert_output_to_cupynumeric_ndarray(arr)
                for arr in computed_out
            )
            if len(outputs) != 1:
                raise ValueError(
                    "The 'out' tuple must have exactly one entry per ufunc "
                    "output"
                )
            return outputs[0]

        return self._maybe_convert_output_to_cupynumeric_ndarray(computed_out)

    def _prepare_multiout_outputs(
        self,
        positional_outs: tuple[Any, ...],
        *,
        out: ndarray | npt.NDArray[Any] | tuple[Any, ...] | None,
    ) -> tuple[ndarray | None, ...]:
        if len(positional_outs) > 0:
            if out is not None:
                raise TypeError(
                    "cannot specify 'out' as both a positional and keyword "
                    "argument"
                )
            # Missing outputs are treated as Nones.
            computed_out = positional_outs + (
                (None,) * (self.nout - len(positional_outs))
            )
        elif out is None:
            computed_out = (None,) * self.nout
        elif not isinstance(out, tuple):
            computed_out = (out,)
        else:
            computed_out = out

        outputs = tuple(
            self._maybe_convert_output_to_cupynumeric_ndarray(arr)
            for arr in computed_out
        )
        if len(outputs) != self.nout:
            raise ValueError(
                "The 'out' tuple must have exactly one entry per ufunc output"
            )
        return outputs

    @staticmethod
    def _validate_output(
        out: ndarray | None, out_shape: tuple[int, ...]
    ) -> None:
        if out is not None and out.shape != out_shape:
            raise ValueError(
                f"non-broadcastable output operand with shape "
                f"{out.shape} doesn't match the broadcast shape "
                f"{out_shape}"
            )
        check_writeable(out)

    def _prepare_unary_operands(
        self,
        args: tuple[Any, ...],
        out: ndarray | npt.NDArray[Any] | tuple[Any, ...] | None,
    ) -> tuple[ndarray, ndarray | None, tuple[int, ...]]:
        max_nargs = self.nin + self.nout
        if len(args) < self.nin or len(args) > max_nargs:
            raise TypeError(
                f"{self._name}() takes from {self.nin} to {max_nargs} "
                f"positional arguments but {len(args)} were given"
            )

        x = convert_to_cupynumeric_ndarray(args[0])

        output = self._prepare_single_output(
            args[1] if len(args) == 2 else _MISSING, out=out
        )
        out_shape = (
            x.shape
            if output is None
            else np.broadcast_shapes(x.shape, output.shape)
        )
        self._validate_output(output, out_shape)
        return x, output, out_shape

    def _prepare_binary_operands(
        self,
        args: tuple[Any, ...],
        out: ndarray | npt.NDArray[Any] | tuple[Any, ...] | None,
    ) -> tuple[tuple[ndarray, ndarray], ndarray | None, tuple[int, ...]]:
        max_nargs = self.nin + self.nout
        if len(args) < self.nin or len(args) > max_nargs:
            raise TypeError(
                f"{self._name}() takes from {self.nin} to {max_nargs} "
                f"positional arguments but {len(args)} were given"
            )

        x1 = convert_to_cupynumeric_ndarray(args[0])
        x2 = convert_to_cupynumeric_ndarray(args[1])

        output = self._prepare_single_output(
            args[2] if len(args) == 3 else _MISSING, out=out
        )
        out_shape = (
            np.broadcast_shapes(x1.shape, x2.shape)
            if output is None
            else np.broadcast_shapes(x1.shape, x2.shape, output.shape)
        )
        self._validate_output(output, out_shape)
        return (x1, x2), output, out_shape

    def _prepare_multiout_unary_operands(
        self,
        args: tuple[Any, ...],
        out: ndarray | npt.NDArray[Any] | tuple[Any, ...] | None,
    ) -> tuple[ndarray, tuple[ndarray | None, ...], tuple[int, ...]]:
        max_nargs = self.nin + self.nout
        if len(args) < self.nin or len(args) > max_nargs:
            raise TypeError(
                f"{self._name}() takes from {self.nin} to {max_nargs} "
                f"positional arguments but {len(args)} were given"
            )

        x = convert_to_cupynumeric_ndarray(args[0])
        outputs = self._prepare_multiout_outputs(args[1:], out=out)

        out_shape = x.shape
        for output in outputs:
            if output is not None:
                out_shape = np.broadcast_shapes(out_shape, output.shape)

        for output in outputs:
            self._validate_output(output, out_shape)

        return x, outputs, out_shape

    def __repr__(self) -> str:
        return f"<ufunc {self._name}>"


def _ufunc_profile_name(func: ufunc[Any], *_args: Any, **_kwargs: Any) -> str:
    return f"cupynumeric.{func._name}"


class unary_ufunc(ufunc[UnaryOpCode]):
    _nin = 1
    _nout = 1

    def __init__(
        self,
        name: str,
        doc: str,
        op_code: UnaryOpCode,
        types: dict[str, str],
        overrides: dict[str, UnaryOpCode],
        *,
        native_ufunc_name: str | None = None,
    ) -> None:
        super().__init__(
            name, doc, op_code, native_ufunc_name=native_ufunc_name
        )

        self._types = types
        assert len(self._types)

        in_ty, out_ty = next(iter(self._types.items()))
        assert len(in_ty) == self.nin
        assert len(out_ty) == self.nout

        self._result_dtypes = {
            in_ty: np.dtype(out_ty) for in_ty, out_ty in self._types.items()
        }
        self._resolution_cache: dict[np.dtype[Any], np.dtype[Any]] = {}
        self._overrides = overrides

    def _resolve_dtype(
        self, arr: ndarray, precision_fixed: bool
    ) -> tuple[ndarray, np.dtype[Any]]:
        if arr.dtype.char in self._types:
            return arr, self._result_dtypes[arr.dtype.char]

        if not precision_fixed:
            if arr.dtype in self._resolution_cache:
                to_dtype = self._resolution_cache[arr.dtype]
                arr = arr._astype(to_dtype, temporary=True)
                return arr, self._result_dtypes[to_dtype.char]

        chosen = None
        if not precision_fixed:
            for in_ty in self._types.keys():
                if np.can_cast(arr.dtype, in_ty):
                    chosen = in_ty
                    break

        if chosen is None:
            raise TypeError(
                f"No matching signature of ufunc {self._name} is found "
                "for the given casting"
            )

        to_dtype = np.dtype(chosen)
        self._resolution_cache[arr.dtype] = to_dtype

        return arr._astype(to_dtype, temporary=True), self._result_dtypes[
            to_dtype.char
        ]

    def _try_native_unary(
        self,
        x: ndarray,
        out: ndarray | None,
        where: bool,
        casting: CastingKind,
        order: str,
        dtype: np.dtype[Any] | None,
    ) -> ndarray | object:
        if not self._native_dispatch_enabled():
            return _MISSING
        if not self._native_options_supported(where, casting, order, dtype):
            return _MISSING

        assert _NATIVE_UFUNC_MODULE is not None
        assert self._native_ufunc_name is not None
        native_result = _NATIVE_UFUNC_MODULE._try_unary(
            self._native_ufunc_name,
            x._native_array_handle(),
            None if out is None else out._native_array_handle(),
        )
        if native_result is None:
            self._raise_strict_native_fallback()
            return _MISSING
        return self._wrap_native_result(native_result, out)

    def _call_impl(
        self,
        *args: Any,
        out: ndarray | None = None,
        where: bool = True,
        casting: CastingKind = "same_kind",
        order: str = "K",
        dtype: np.dtype[Any] | None = None,
    ) -> ndarray:
        max_nargs = self.nin + self.nout
        if len(args) < self.nin or len(args) > max_nargs:
            raise TypeError(
                f"{self._name}() takes from {self.nin} to {max_nargs} "
                f"positional arguments but {len(args)} were given"
            )

        x = convert_to_cupynumeric_ndarray(args[0])
        out = self._prepare_single_output(
            args[1] if len(args) == 2 else _MISSING, out=out
        )

        native_result = self._try_native_unary(
            x, out, where, casting, order, dtype
        )
        if native_result is not _MISSING:
            return cast("ndarray", native_result)

        result = getattr(x._thunk, f"_{self._name}")(
            out=out, where=where, casting=casting, order=order, dtype=dtype
        )

        return convert_to_cupynumeric_ndarray(result)

    __call__ = profiling_wrapper(_call_impl, _ufunc_profile_name)

    def _call_full(
        self,
        *args: Any,
        out: ndarray | None = None,
        where: bool = True,
        casting: CastingKind = "same_kind",
        order: str = "K",
        dtype: np.dtype[Any] | None = None,
    ) -> ndarray:
        _check_where(where)

        x, out, out_shape = self._prepare_unary_operands(args, out)

        # If no dtype is given to prescribe the accuracy, we use the dtype
        # of the input
        precision_fixed = False
        if dtype is not None:
            # If a dtype is given, that determines the precision
            # of the computation.
            precision_fixed = True
            x = self._maybe_cast_input(x, dtype, casting)

        if (
            self._name in {"ceil", "floor", "trunc"}
            and is_np2_1
            and np.issubdtype(x.dtype, np.integer)
        ):
            result = x
            return self._maybe_cast_output(out, result)

        # Resolve the dtype to use for the computation and cast the input
        # if necessary. If the dtype is already fixed by the caller,
        # the dtype must be one of the dtypes supported by this operation.
        x, res_dtype = self._resolve_dtype(x, precision_fixed)

        result = self._maybe_create_result(out, out_shape, res_dtype, casting)

        op_code = self._overrides.get(x.dtype.char, self._op_code)
        result._thunk.unary_op(op_code, x._thunk, where)

        return self._maybe_cast_output(out, result)


class multiout_unary_ufunc(ufunc[UnaryOpCode]):
    _nin = 1

    def __init__(
        self,
        name: str,
        doc: str,
        op_code: UnaryOpCode,
        types: dict[Any, Any],
        *,
        native_ufunc_name: str | None = None,
    ) -> None:
        super().__init__(
            name, doc, op_code, native_ufunc_name=native_ufunc_name
        )

        self._types = types
        assert len(self._types)

        in_ty, out_ty = next(iter(self._types.items()))
        self._nout = len(out_ty)
        assert len(in_ty) == self.nin

        self._result_dtypes = {
            in_ty: to_dtypes(out_ty) for in_ty, out_ty in self._types.items()
        }
        self._resolution_cache: dict[np.dtype[Any], np.dtype[Any]] = {}

    def _resolve_dtype(
        self, arr: ndarray, precision_fixed: bool
    ) -> tuple[ndarray, tuple[np.dtype[Any], ...]]:
        if arr.dtype.char in self._types:
            return arr, self._result_dtypes[arr.dtype.char]

        if not precision_fixed:
            if arr.dtype in self._resolution_cache:
                to_dtype = self._resolution_cache[arr.dtype]
                arr = arr._astype(to_dtype, temporary=True)
                return arr, self._result_dtypes[to_dtype.char]

        chosen = None
        if not precision_fixed:
            for in_ty in self._types.keys():
                if np.can_cast(arr.dtype, in_ty):
                    chosen = in_ty
                    break

        if chosen is None:
            raise TypeError(
                f"No matching signature of ufunc {self._name} is found "
                "for the given casting"
            )

        to_dtype = np.dtype(chosen)
        self._resolution_cache[arr.dtype] = to_dtype

        return arr._astype(to_dtype, temporary=True), self._result_dtypes[
            to_dtype.char
        ]

    def _call_impl(
        self,
        *args: Any,
        out: ndarray | tuple[ndarray, ...] | None = None,
        where: bool = True,
        casting: CastingKind = "same_kind",
        order: str = "K",
        dtype: np.dtype[Any] | None = None,
        **kwargs: Any,
    ) -> tuple[ndarray, ...]:
        _check_where(where)

        x, outs, out_shape = self._prepare_multiout_unary_operands(args, out)

        # If no dtype is given to prescribe the accuracy, we use the dtype
        # of the input
        precision_fixed = False
        if dtype is not None:
            # If a dtype is given, that determines the precision
            # of the computation.
            precision_fixed = True
            x = self._maybe_cast_input(x, dtype, casting)

        # Resolve the dtype to use for the computation and cast the input
        # if necessary. If the dtype is already fixed by the caller,
        # the dtype must be one of the dtypes supported by this operation.
        x, res_dtypes = self._resolve_dtype(x, precision_fixed)

        results = tuple(
            self._maybe_create_result(out, out_shape, res_dtype, casting)
            for out, res_dtype in zip(outs, res_dtypes)
        )

        result_thunks = tuple(result._thunk for result in results)
        result_thunks[0].unary_op(
            self._op_code, x._thunk, where, (), multiout=result_thunks[1:]
        )

        return tuple(
            self._maybe_cast_output(out, result)
            for out, result in zip(outs, results)
        )

    __call__ = profiling_wrapper(_call_impl, _ufunc_profile_name)


class binary_ufunc(ufunc[BinaryOpCode]):
    _nin = 2
    _nout = 1
    _post_resolution_check: PostResolutionCheckFunc

    def __init__(
        self,
        name: str,
        doc: str,
        op_code: BinaryOpCode,
        types: dict[tuple[str, str], str],
        red_code: UnaryRedCode | None = None,
        use_common_type: bool = True,
        post_resolution_check: PostResolutionCheckFunc | None = None,
        native_ufunc_name: str | None = None,
    ) -> None:
        super().__init__(
            name, doc, op_code, native_ufunc_name=native_ufunc_name
        )

        self._types = types
        assert len(self._types)

        in_ty, out_ty = next(iter(self._types.items()))
        assert len(in_ty) == self.nin
        assert len(out_ty) == self.nout

        self._result_dtypes = {
            in_ty: np.dtype(out_ty) for in_ty, out_ty in self._types.items()
        }
        self._resolution_cache: dict[
            tuple[str | type, str | type], tuple[str, str]
        ] = {}
        self._red_code = red_code
        self._use_common_type = use_common_type
        if post_resolution_check is None:
            self._post_resolution_check = _default_post_resolution_check
        else:
            self._post_resolution_check = post_resolution_check

    @staticmethod
    def _find_common_type(
        arrs: Sequence[ndarray], orig_args: Sequence[Any]
    ) -> np.dtype[Any]:
        from .._array.array import ndarray

        x1, x2 = arrs
        orig_arg1, orig_arg2 = orig_args
        orig_arg1_is_scalar = type(orig_arg1) in (int, float, complex)
        orig_arg2_is_scalar = type(orig_arg2) in (int, float, complex)

        if not orig_arg1_is_scalar and not orig_arg2_is_scalar:
            if (
                isinstance(orig_arg1, ndarray)
                and isinstance(orig_arg2, ndarray)
                and x1.dtype == x2.dtype
            ):
                return x1.dtype
            return np.result_type(x1.dtype, x2.dtype)
        if orig_arg1_is_scalar and orig_arg2_is_scalar:
            return np.result_type(orig_arg1, orig_arg2)
        if orig_arg1_is_scalar:
            return np.result_type(x2.dtype, orig_arg1)
        return np.result_type(x1.dtype, orig_arg2)

    @staticmethod
    def _maybe_cast_binary_inputs(
        arrs: Sequence[ndarray], to_dtypes: tuple[npt.DTypeLike, npt.DTypeLike]
    ) -> tuple[ndarray, ndarray]:
        x1, x2 = arrs
        to_dtype1, to_dtype2 = to_dtypes
        if x1.dtype != to_dtype1:
            x1 = x1._astype(to_dtype1, temporary=True)
        if x2.dtype != to_dtype2:
            x2 = x2._astype(to_dtype2, temporary=True)
        return x1, x2

    def _resolve_dtype(
        self,
        arrs: Sequence[ndarray],
        orig_args: Sequence[Any],
        casting: CastingKind,
        precision_fixed: bool,
    ) -> tuple[Sequence[ndarray], np.dtype[Any]]:
        to_dtypes: tuple[npt.DTypeLike, npt.DTypeLike]
        key: tuple[str | type, str | type]
        if self._use_common_type:
            common_dtype = self._find_common_type(arrs, orig_args)
            to_dtypes = (common_dtype, common_dtype)
            key = (common_dtype.char, common_dtype.char)
        else:
            x1, x2 = arrs
            orig_arg1, orig_arg2 = orig_args
            to_dtypes = (x1.dtype, x2.dtype)
            weak_key: tuple[str | type, str | type] = (
                type(orig_arg1)
                if type(orig_arg1) in (int, float, complex)
                else x1.dtype.char,
                type(orig_arg2)
                if type(orig_arg2) in (int, float, complex)
                else x2.dtype.char,
            )
            # When all inputs are scalars, cannot use weak logic below.
            # (Using arr.dtype.char may be off for huge integers that map to
            # an unsigned int.  But NumPy should mostly do the same currently.)
            key = (
                weak_key
                if _check_should_use_weak_scalar(weak_key)
                else (x1.dtype.char, x2.dtype.char)
            )

        if isinstance(key[0], str) and isinstance(key[1], str):
            signature_key = (key[0], key[1])
            if signature_key in self._types:
                arrs = self._maybe_cast_binary_inputs(arrs, to_dtypes)
                return arrs, self._result_dtypes[signature_key]

        if not precision_fixed:
            if key in self._resolution_cache:
                signature_key = self._resolution_cache[key]
                arrs = self._maybe_cast_binary_inputs(arrs, signature_key)
                return arrs, self._result_dtypes[signature_key]

        chosen: tuple[str, str] | None = None
        if not precision_fixed:
            for in_dtypes in self._types.keys():
                for in_t, to_dtype in zip(key, in_dtypes):
                    # Break if `to_dtype` doesn't work.
                    if isinstance(in_t, str):
                        if not np.can_cast(in_t, to_dtype):
                            break
                    else:
                        # In NumPy 2, the value doesn't matter.  In NumPy 1.x
                        # it could matter (but caching wouldn't work anyway).
                        if np.result_type(in_t(0), to_dtype) != to_dtype:
                            break
                else:
                    # dtypes OK (no break), choose them and break outer
                    chosen = in_dtypes
                    break

            # If there's no safe match and the operands have different types,
            # try to find a match based on the leading operand
            if chosen is None and not self._use_common_type:
                for in_dtypes in self._types.keys():
                    if not np.can_cast(arrs[0].dtype, in_dtypes[0]):
                        # Check next in_dtypes
                        continue

                    for in_t, to_dtype in zip(key[1:], in_dtypes[1:]):
                        # Break if `to_dtype` doesn't work.
                        if isinstance(in_t, str):
                            if not np.can_cast(
                                in_t, to_dtype, casting=casting
                            ):
                                break
                        elif casting != "unsafe":
                            # Same-kind/safe can use result_type (see above)
                            if np.result_type(in_t(0), to_dtype) != to_dtype:
                                break
                    else:
                        # dtypes OK (no break), choose them and break outer
                        chosen = in_dtypes
                        break

        if chosen is None:
            raise TypeError(
                f"No matching signature of ufunc {self._name} is found "
                "for the given casting"
            )

        self._resolution_cache[key] = chosen
        arrs = self._maybe_cast_binary_inputs(arrs, chosen)

        return arrs, self._result_dtypes[chosen]

    def _try_native_binary(
        self,
        args: tuple[Any, ...],
        out: ndarray | npt.NDArray[Any] | tuple[Any, ...] | None,
        where: bool,
        casting: CastingKind,
        order: str,
        dtype: np.dtype[Any] | None,
    ) -> ndarray | object:
        if not self._native_dispatch_enabled():
            return _MISSING
        if not self._native_options_supported(where, casting, order, dtype):
            return _MISSING

        max_nargs = self.nin + self.nout
        if len(args) < self.nin or len(args) > max_nargs:
            raise TypeError(
                f"{self._name}() takes from {self.nin} to {max_nargs} "
                f"positional arguments but {len(args)} were given"
            )

        x1 = convert_to_cupynumeric_ndarray(args[0])
        x2 = convert_to_cupynumeric_ndarray(args[1])
        output = self._prepare_single_output(
            args[2] if len(args) == 3 else _MISSING, out=out
        )

        assert _NATIVE_UFUNC_MODULE is not None
        assert self._native_ufunc_name is not None
        native_result = _NATIVE_UFUNC_MODULE._try_binary(
            self._native_ufunc_name,
            x1._native_array_handle(),
            x2._native_array_handle(),
            None if output is None else output._native_array_handle(),
        )
        if native_result is None:
            self._raise_strict_native_fallback()
            return _MISSING
        return self._wrap_native_result(native_result, output)

    def _call_full(
        self,
        *args: Any,
        out: ndarray | None = None,
        where: bool = True,
        casting: CastingKind = "same_kind",
        order: str = "K",
        dtype: np.dtype[Any] | None = None,
    ) -> ndarray:
        native_result = self._try_native_binary(
            args, out, where, casting, order, dtype
        )
        if native_result is not _MISSING:
            return cast("ndarray", native_result)

        _check_where(where)

        arrs, out, out_shape = self._prepare_binary_operands(args, out)
        resolved_arrs: Sequence[ndarray] = arrs

        orig_args = args[: self.nin]

        # If no dtype is given to prescribe the accuracy, we use the dtype
        # of the input
        precision_fixed = False
        if dtype is not None:
            # If a dtype is given, that determines the precision
            # of the computation.
            precision_fixed = True
            resolved_arrs = [
                self._maybe_cast_input(arr, dtype, casting)
                for arr in resolved_arrs
            ]

        # Resolve the dtype to use for the computation and cast the input
        # if necessary. If the dtype is already fixed by the caller,
        # the dtype must be one of the dtypes supported by this operation.
        resolved_arrs, res_dtype = self._resolve_dtype(
            resolved_arrs, orig_args, casting, precision_fixed
        )

        # Check python integers operands.  For comparisons, this may return
        # new values and op_code when the integer is out-of-bounds.
        x1, x2 = resolved_arrs
        x1, x2, op_code = self._post_resolution_check(
            x1, x2, orig_args[0], orig_args[1], self._op_code
        )

        result = self._maybe_create_result(out, out_shape, res_dtype, casting)
        result._thunk.binary_op(op_code, x1._thunk, x2._thunk, where, ())

        return self._maybe_cast_output(out, result)

    __call__ = profiling_wrapper(_call_full, _ufunc_profile_name)

    @add_boilerplate("array")
    def reduce(
        self,
        array: ndarray,
        axis: int | tuple[int, ...] | None = 0,
        dtype: np.dtype[Any] | None = None,
        out: ndarray | None = None,
        keepdims: bool = False,
        initial: Any | None = None,
        where: ndarray | None = None,
    ) -> ndarray:
        """
        reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no
        value>, where=True)

        Reduces `array`'s dimension by one, by applying ufunc along one axis.

        For example, add.reduce() is equivalent to sum().

        Parameters
        ----------
        array : array_like
            The array to act on.
        axis : None or int or tuple of ints, optional
            Axis or axes along which a reduction is performed.  The default
            (`axis` = 0) is perform a reduction over the first dimension of the
            input array. `axis` may be negative, in which case it counts from
            the last to the first axis.
        dtype : data-type code, optional
            The type used to represent the intermediate results. Defaults to
            the data-type of the output array if this is provided, or the
            data-type
            of the input array if no output array is provided.
        out : ndarray, None, or tuple of ndarray and None, optional
            A location into which the result is stored. If not provided or
            None, a freshly-allocated array is returned. For consistency with
            ``ufunc.__call__``, if given as a keyword, this may be wrapped in a
            1-element tuple.
        keepdims : bool, optional
            If this is set to True, the axes which are reduced are left in the
            result as dimensions with size one. With this option, the result
            will broadcast correctly against the original `array`.
        initial : scalar, optional
            The value with which to start the reduction.  If the ufunc has no
            identity or the dtype is object, this defaults to None - otherwise
            it defaults to ufunc.identity.  If ``None`` is given, the first
            element of the reduction is used, and an error is thrown if the
            reduction is empty.
        where : array_like of bool, optional
            A boolean array which is broadcasted to match the dimensions of
            `array`, and selects elements to include in the reduction. Note
            that for ufuncs like ``minimum`` that do not have an identity
            defined, one has to pass in also ``initial``.

        Returns
        -------
        r : ndarray
            The reduced array. If `out` was supplied, `r` is a reference to it.

        See Also
        --------
        numpy.ufunc.reduce
        """
        if self._red_code is None:
            raise NotImplementedError(
                f"reduction for {self} is not yet implemented"
            )

        # NumPy seems to be using None as the default axis value for scalars
        if array.ndim == 0 and axis == 0:
            axis = None

        # TODO: Unary reductions still need to be refactored
        return perform_unary_reduction(
            self._red_code,
            array,
            axis=axis,
            dtype=dtype,
            out=out,
            keepdims=keepdims,
            initial=initial,
            where=where,
        )


def _parse_unary_ufunc_type(ty: str) -> tuple[str, str]:
    if len(ty) == 1:
        return (ty, ty)
    return (ty[0], ty[1:])


def create_unary_ufunc(
    summary: str,
    name: str,
    op_code: UnaryOpCode,
    types: Sequence[str],
    overrides: dict[str, UnaryOpCode] = {},
) -> unary_ufunc:
    doc = _UNARY_DOCSTRING_TEMPLATE.format(summary, name)
    types_dict = dict(_parse_unary_ufunc_type(ty) for ty in types)
    return unary_ufunc(
        name,
        doc,
        op_code,
        types_dict,
        overrides,
        native_ufunc_name=_find_native_ufunc_name(name),
    )


def create_multiout_unary_ufunc(
    summary: str, name: str, op_code: UnaryOpCode, types: Sequence[str]
) -> multiout_unary_ufunc:
    doc = _MULTIOUT_UNARY_DOCSTRING_TEMPLATE.format(summary, name)
    types_dict = dict(_parse_unary_ufunc_type(ty) for ty in types)
    return multiout_unary_ufunc(
        name,
        doc,
        op_code,
        types_dict,
        native_ufunc_name=_find_native_ufunc_name(name),
    )


def _parse_binary_ufunc_type(ty: str) -> tuple[tuple[str, str], str]:
    if len(ty) == 1:
        return ((ty, ty), ty)
    if len(ty) == 3:
        return ((ty[0], ty[1]), ty[2])
    raise NotImplementedError(
        "Binary ufunc must have two inputs and one output"
    )


def create_binary_ufunc(
    summary: str,
    name: str,
    op_code: BinaryOpCode,
    types: Sequence[str],
    red_code: UnaryRedCode | None = None,
    use_common_type: bool = True,
    post_resolution_check: PostResolutionCheckFunc | None = None,
) -> binary_ufunc:
    doc = _BINARY_DOCSTRING_TEMPLATE.format(summary, name)
    types_dict = dict(_parse_binary_ufunc_type(ty) for ty in types)
    result = binary_ufunc(
        name,
        doc,
        op_code,
        types_dict,
        red_code=red_code,
        use_common_type=use_common_type,
        post_resolution_check=post_resolution_check,
        native_ufunc_name=_find_native_ufunc_name(name),
    )
    return result
