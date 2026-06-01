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

#pragma once

#include <cstdint>
#include <vector>

#include "legate.h"
#include "cupynumeric/ndarray.h"

namespace cupynumeric::python {

class NativeArrayHandle {
 public:
  NativeArrayHandle(NDArray array, bool writeable);

  NativeArrayHandle(const NativeArrayHandle&)            = default;
  NativeArrayHandle& operator=(const NativeArrayHandle&) = default;

  NativeArrayHandle(NativeArrayHandle&&)            = default;
  NativeArrayHandle& operator=(NativeArrayHandle&&) = default;

  NDArray& array() noexcept;
  const NDArray& array() const noexcept;

  bool writeable() const noexcept;
  int32_t dim() const;
  std::vector<uint64_t> shape() const;
  legate::Type type() const;
  legate::LogicalStore store();

 private:
  NDArray array_;
  bool writeable_{true};
};

}  // namespace cupynumeric::python
