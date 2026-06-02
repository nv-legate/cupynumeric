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

from typing import Any

import pytest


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
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(sys.argv))
