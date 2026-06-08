# Copyright 2026 NVIDIA Corporation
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

import gc
import sys
from typing import Any

import numpy as np
import pytest

import cupynumeric as num


def import_ufunc_module() -> Any:
    return pytest.importorskip("cupynumeric._lib.ufunc")


def unary_factory_signatures(op: Any) -> list[str]:
    return [
        in_ty if in_ty == out_ty else in_ty + out_ty
        for in_ty, out_ty in op._types.items()
    ]


def binary_factory_signatures(op: Any) -> list[str]:
    signatures = []
    for (lhs_ty, rhs_ty), out_ty in op._types.items():
        if lhs_ty == rhs_ty == out_ty:
            signatures.append(lhs_ty)
        else:
            signatures.append(lhs_ty + rhs_ty + out_ty)
    return signatures


def multiout_unary_factory_signatures(op: Any) -> list[str]:
    return [in_ty + out_tys for in_ty, out_tys in op._types.items()]


def binary_resolver_kind(op: Any) -> str:
    return "common_type" if op._use_common_type else "match_signature"


def assert_attached_descriptor_key(
    attached: Any, expected_kind: str, expected_name: str
) -> None:
    assert attached is not None
    assert attached.kind == expected_kind
    assert attached.name == expected_name


def test_private_ufunc_module_importable() -> None:
    module = import_ufunc_module()
    assert module._is_available() is True


def test_native_array_handle_is_private_boundary_type() -> None:
    module = import_ufunc_module()

    assert module._NativeArrayHandle.__name__ == "_NativeArrayHandle"
    with pytest.raises(TypeError):
        module._NativeArrayHandle()


def test_native_descriptors_match_python_factory_metadata() -> None:
    from cupynumeric.config import BinaryOpCode, UnaryOpCode, UnaryRedCode
    from cupynumeric._ufunc.math import add, negative
    from cupynumeric._ufunc.ufunc import all_dtypes, relation_types_of
    from cupynumeric._ufunc.floating import frexp, ldexp
    from cupynumeric._ufunc.comparison import less

    module = import_ufunc_module()

    assert module._find_unary_descriptor("missing") is None
    assert module._find_binary_descriptor("missing") is None
    assert module._find_multiout_unary_descriptor("missing") is None
    assert module._has_unary_descriptor("missing") is False
    assert module._has_binary_descriptor("missing") is False
    assert module._has_multiout_unary_descriptor("missing") is False

    negative_desc = module._find_unary_descriptor("negative")
    assert module._has_unary_descriptor("negative") is True
    assert isinstance(negative_desc, module._UnaryUfuncDescriptor)
    assert negative_desc.name == negative.__name__
    assert negative_desc.nin == negative.nin
    assert negative_desc.nout == negative.nout
    assert negative_desc.op_code == UnaryOpCode.NEGATIVE
    assert negative_desc.types == unary_factory_signatures(negative)
    assert negative_desc.dtype_op_code_overrides == []
    assert negative_desc.post_resolution_policy == "none"
    assert_attached_descriptor_key(
        negative._native_descriptor_key, "unary", negative_desc.name
    )

    add_desc = module._find_binary_descriptor("add")
    assert module._has_binary_descriptor("add") is True
    assert isinstance(add_desc, module._BinaryUfuncDescriptor)
    assert add_desc.name == add.__name__
    assert add_desc.nin == add.nin
    assert add_desc.nout == add.nout
    assert add_desc.op_code == BinaryOpCode.ADD
    assert add_desc.reduction_op_code == UnaryRedCode.SUM
    assert add_desc.types == binary_factory_signatures(add)
    assert add_desc.dtype_resolver_kind == binary_resolver_kind(add)
    assert add_desc.post_resolution_policy == "none"
    assert_attached_descriptor_key(
        add._native_descriptor_key, "binary", add_desc.name
    )

    ldexp_desc = module._find_binary_descriptor("ldexp")
    assert isinstance(ldexp_desc, module._BinaryUfuncDescriptor)
    assert ldexp_desc.name == ldexp.__name__
    assert ldexp_desc.op_code == BinaryOpCode.LDEXP
    assert ldexp_desc.reduction_op_code is None
    assert ldexp_desc.types == binary_factory_signatures(ldexp)
    assert ldexp_desc.dtype_resolver_kind == binary_resolver_kind(ldexp)
    assert ldexp_desc.post_resolution_policy == "none"
    assert_attached_descriptor_key(
        ldexp._native_descriptor_key, "binary", ldexp_desc.name
    )

    less_desc = module._find_binary_descriptor("less")
    assert isinstance(less_desc, module._BinaryUfuncDescriptor)
    assert less_desc.name == less.__name__
    assert less_desc.op_code == BinaryOpCode.LESS
    assert less_desc.reduction_op_code is None
    assert less_desc.types == relation_types_of(all_dtypes)
    assert less_desc.dtype_resolver_kind == binary_resolver_kind(less)
    assert less_desc.post_resolution_policy == "comparison"
    assert_attached_descriptor_key(
        less._native_descriptor_key, "binary", less_desc.name
    )

    frexp_desc = module._find_multiout_unary_descriptor("frexp")
    assert module._has_multiout_unary_descriptor("frexp") is True
    assert isinstance(frexp_desc, module._MultioutUnaryUfuncDescriptor)
    assert frexp_desc.name == frexp.__name__
    assert frexp_desc.nin == frexp.nin
    assert frexp_desc.nout == frexp.nout
    assert frexp_desc.op_code == UnaryOpCode.FREXP
    assert frexp_desc.types == multiout_unary_factory_signatures(frexp)
    assert frexp_desc.post_resolution_policy == "none"
    assert_attached_descriptor_key(
        frexp._native_descriptor_key, "multiout_unary", frexp_desc.name
    )


def test_ndarray_extracts_native_array_handle() -> None:
    module = import_ufunc_module()

    array = num.zeros((2, 3))
    handle = array._native_array_handle()

    assert isinstance(handle, module._NativeArrayHandle)
    assert handle.dim() == 2
    assert handle.shape() == [2, 3]
    assert handle.writeable() is True


def test_ndarray_extraction_preserves_writeability() -> None:
    module = import_ufunc_module()

    array = num.zeros((2, 3))
    array.setflags(write=False)

    handle = array._native_array_handle()

    assert isinstance(handle, module._NativeArrayHandle)
    assert handle.writeable() is False


def test_ndarray_wraps_native_array_handle() -> None:
    module = import_ufunc_module()

    array = num.zeros((2, 3))
    handle = array._native_array_handle()

    wrapped = num.ndarray._from_native_array_handle(handle)

    assert isinstance(handle, module._NativeArrayHandle)
    assert isinstance(wrapped, num.ndarray)
    assert wrapped is not array
    assert wrapped.shape == (2, 3)
    assert wrapped.flags["W"] is True
    assert wrapped._thunk.base.equal_storage(array._thunk.base)


def test_ndarray_wrapping_preserves_writeability() -> None:
    module = import_ufunc_module()

    array = num.zeros((2, 3))
    array.setflags(write=False)
    handle = array._native_array_handle()

    wrapped = num.ndarray._from_native_array_handle(handle)

    assert isinstance(handle, module._NativeArrayHandle)
    assert isinstance(wrapped, num.ndarray)
    assert wrapped.flags["W"] is False
    assert wrapped._thunk.base.equal_storage(array._thunk.base)
    with pytest.raises(ValueError, match="not writeable"):
        wrapped[0, 0] = 1


def test_native_array_handle_keeps_store_alive_after_ndarray_release() -> None:
    module = import_ufunc_module()

    array = num.array([[1, 2, 3], [4, 5, 6]])
    expected = array.__array__()
    handle = array._native_array_handle()

    del array
    gc.collect()

    wrapped = num.ndarray._from_native_array_handle(handle)

    assert isinstance(handle, module._NativeArrayHandle)
    assert wrapped.shape == (2, 3)
    assert np.array_equal(wrapped.__array__(), expected)


def test_wrapped_ndarray_keeps_store_alive_after_handle_release() -> None:
    import_ufunc_module()

    array = num.array([[1, 2, 3], [4, 5, 6]])
    expected = array.__array__()
    handle = array._native_array_handle()
    wrapped = num.ndarray._from_native_array_handle(handle)

    del handle
    del array
    gc.collect()

    assert isinstance(wrapped, num.ndarray)
    assert wrapped.shape == (2, 3)
    assert np.array_equal(wrapped.__array__(), expected)


if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv))
