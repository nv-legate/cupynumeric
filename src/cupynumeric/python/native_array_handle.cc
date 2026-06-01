/*
 * Copyright 2026 NVIDIA Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cupynumeric/python/native_array_handle.h"

#include <utility>

namespace cupynumeric::python {

NativeArrayHandle::NativeArrayHandle(NDArray array, bool writeable)
  : array_{std::move(array)}, writeable_{writeable}
{
}

NDArray& NativeArrayHandle::array() noexcept { return array_; }

const NDArray& NativeArrayHandle::array() const noexcept { return array_; }

bool NativeArrayHandle::writeable() const noexcept { return writeable_; }

int32_t NativeArrayHandle::dim() const { return array_.dim(); }

std::vector<uint64_t> NativeArrayHandle::shape() const { return array_.shape(); }

legate::Type NativeArrayHandle::type() const { return array_.type(); }

legate::LogicalStore NativeArrayHandle::store() { return array_.get_store(); }

}  // namespace cupynumeric::python
