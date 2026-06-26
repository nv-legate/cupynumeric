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
from importlib import import_module
from typing import Any

import numpy as np
import pytest

import cupynumeric as num


def import_ufunc_module() -> Any:
    return import_module("cupynumeric._lib.ufunc")


def assert_attached_native_name(attached: Any, expected_name: str) -> None:
    assert attached is not None
    assert attached == expected_name


def test_private_ufunc_module_importable() -> None:
    module = import_ufunc_module()
    assert module._is_available() is True


def test_native_array_handle_is_private_boundary_type() -> None:
    module = import_ufunc_module()

    assert module._NativeArrayHandle.__name__ == "_NativeArrayHandle"
    with pytest.raises(TypeError):
        module._NativeArrayHandle()


def test_native_ufunc_availability_predicate() -> None:
    module = import_ufunc_module()

    assert module._has_native_ufunc("absolute") is True
    assert module._has_native_ufunc("negative") is True
    assert module._has_native_ufunc("sqrt") is True
    assert module._has_native_ufunc("exp") is True
    assert module._has_native_ufunc("log") is True
    assert module._has_native_ufunc("add") is True
    assert module._has_native_ufunc("subtract") is True
    assert module._has_native_ufunc("multiply") is True
    assert module._has_native_ufunc("true_divide") is True
    assert module._has_native_ufunc("greater") is True
    assert module._has_native_ufunc("ldexp") is True
    assert module._has_native_ufunc("less") is True
    assert module._has_native_ufunc("frexp") is True

    assert module._has_native_ufunc("missing") is False


def test_native_availability_attaches_to_python_ufuncs() -> None:
    from cupynumeric._ufunc.math import (
        absolute,
        add,
        exp,
        log,
        multiply,
        negative,
        sqrt,
        subtract,
        true_divide,
    )
    from cupynumeric._ufunc.floating import frexp, ldexp
    from cupynumeric._ufunc.comparison import greater, less

    assert_attached_native_name(absolute._native_ufunc_name, "absolute")
    assert_attached_native_name(negative._native_ufunc_name, "negative")
    assert_attached_native_name(sqrt._native_ufunc_name, "sqrt")
    assert_attached_native_name(exp._native_ufunc_name, "exp")
    assert_attached_native_name(log._native_ufunc_name, "log")
    assert_attached_native_name(add._native_ufunc_name, "add")
    assert_attached_native_name(subtract._native_ufunc_name, "subtract")
    assert_attached_native_name(multiply._native_ufunc_name, "multiply")
    assert_attached_native_name(true_divide._native_ufunc_name, "true_divide")
    assert_attached_native_name(greater._native_ufunc_name, "greater")
    assert_attached_native_name(ldexp._native_ufunc_name, "ldexp")
    assert_attached_native_name(less._native_ufunc_name, "less")
    assert_attached_native_name(frexp._native_ufunc_name, "frexp")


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


def test_try_unary_dispatch_returns_native_array_handle() -> None:
    module = import_ufunc_module()

    x_np = np.array([1.0, 4.0, 9.0], dtype=np.float32)
    x = num.array(x_np)

    handle = module._try_unary("sqrt", x._native_array_handle())
    result = num.ndarray._from_native_array_handle(handle)

    assert isinstance(handle, module._NativeArrayHandle)
    assert np.array_equal(result.__array__(), np.sqrt(x_np))


def test_try_binary_dispatch_handles_array_scalar() -> None:
    module = import_ufunc_module()

    x_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    x = num.array(x_np)
    scalar = num.array(2.5)

    handle = module._try_binary(
        "multiply", x._native_array_handle(), scalar._native_array_handle()
    )
    result = num.ndarray._from_native_array_handle(handle)

    assert isinstance(handle, module._NativeArrayHandle)
    assert result.__array__().dtype == x_np.dtype
    assert np.array_equal(result.__array__(), x_np * np.float32(2.5))


def test_try_binary_dispatch_writes_output() -> None:
    module = import_ufunc_module()

    x_np = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    y_np = np.array([3.0, 2.0, 1.0], dtype=np.float64)
    x = num.array(x_np)
    y = num.array(y_np)
    out = num.empty(x.shape, dtype=bool)

    handle = module._try_binary(
        "greater",
        x._native_array_handle(),
        y._native_array_handle(),
        out._native_array_handle(),
    )

    assert isinstance(handle, module._NativeArrayHandle)
    assert np.array_equal(out.__array__(), x_np > y_np)


if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv))
