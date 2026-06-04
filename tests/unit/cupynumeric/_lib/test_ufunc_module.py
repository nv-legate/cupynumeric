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


def test_private_ufunc_module_importable() -> None:
    module = import_ufunc_module()
    assert module._is_available() is True


def test_native_array_handle_is_private_boundary_type() -> None:
    module = import_ufunc_module()

    assert module._native_array_handle_kind() == "NativeArrayHandle"
    assert module._NativeArrayHandle.__name__ == "_NativeArrayHandle"
    with pytest.raises(TypeError):
        module._NativeArrayHandle()


def test_native_array_handle_capabilities_are_registered() -> None:
    module = import_ufunc_module()

    assert module._native_array_handle_capabilities() == (
        "shape",
        "dtype",
        "writeability",
        "store",
        "result_allocation",
        "conversion",
        "task_launch",
        "ndarray_extraction",
        "ndarray_wrapping",
    )


def test_native_ufunc_descriptor_types_are_registered() -> None:
    from cupynumeric.config import BinaryOpCode, UnaryOpCode, UnaryRedCode

    module = import_ufunc_module()

    assert module._descriptor_type_names() == (
        "_UnaryUfuncDescriptor",
        "_BinaryUfuncDescriptor",
        "_MultioutUnaryUfuncDescriptor",
    )

    unary, binary, multiout = module._descriptor_probes()

    assert isinstance(unary, module._UnaryUfuncDescriptor)
    assert unary.name == "invert"
    assert unary.nin == 1
    assert unary.nout == 1
    assert unary.op_code == UnaryOpCode.INVERT
    assert unary.types == ["b", "?"]
    assert unary.dtype_op_code_overrides == [
        ("?", int(UnaryOpCode.LOGICAL_NOT))
    ]
    assert unary.post_resolution_policy == "none"

    assert isinstance(binary, module._BinaryUfuncDescriptor)
    assert binary.name == "add"
    assert binary.nin == 2
    assert binary.nout == 1
    assert binary.op_code == BinaryOpCode.ADD
    assert binary.reduction_op_code == UnaryRedCode.SUM
    assert binary.types == ["i"]
    assert binary.dtype_resolver_kind == "common_type"
    assert binary.post_resolution_policy == "none"

    assert isinstance(multiout, module._MultioutUnaryUfuncDescriptor)
    assert multiout.name == "modf"
    assert multiout.nin == 1
    assert multiout.nout == 2
    assert multiout.op_code == UnaryOpCode.MODF
    assert multiout.types == ["fff"]
    assert multiout.post_resolution_policy == "none"


def test_native_ufunc_dtype_plan_scaffolding_is_registered() -> None:
    from cupynumeric.config import BinaryOpCode, UnaryOpCode, UnaryRedCode

    module = import_ufunc_module()

    assert module._dtype_plan_type_names() == (
        "_UnaryDtypePlan",
        "_BinaryDtypePlan",
        "_MultioutUnaryDtypePlan",
        "_ReductionDtypePlan",
    )

    unary, binary, multiout, reduction = module._dtype_plan_probes()

    assert isinstance(unary, module._UnaryDtypePlan)
    assert unary.input_type_code == unary.result_type_code
    assert unary.op_code == UnaryOpCode.NEGATIVE

    assert isinstance(binary, module._BinaryDtypePlan)
    assert binary.lhs_type_code == binary.rhs_type_code
    assert binary.rhs_type_code == binary.result_type_code
    assert binary.op_code == BinaryOpCode.ADD

    assert isinstance(multiout, module._MultioutUnaryDtypePlan)
    assert multiout.result_type_codes == [
        multiout.input_type_code,
        multiout.input_type_code,
    ]
    assert multiout.op_code == UnaryOpCode.MODF

    assert isinstance(reduction, module._ReductionDtypePlan)
    assert (
        reduction.numpy_accumulator_type_code
        != reduction.task_accumulator_type_code
    )
    assert reduction.task_accumulator_type_code == reduction.output_type_code
    assert reduction.reduction_op_code == UnaryRedCode.SUM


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
