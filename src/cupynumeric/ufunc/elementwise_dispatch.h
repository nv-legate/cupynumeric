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

#include <optional>
#include <string_view>

#include "cupynumeric/ufunc/native_array_handle.h"

namespace cupynumeric::ufunc {

[[nodiscard]] std::optional<NativeArrayHandle> try_unary_elementwise_dispatch(
  std::string_view name,
  const NativeArrayHandle& input,
  const std::optional<NativeArrayHandle>& output);

[[nodiscard]] std::optional<NativeArrayHandle> try_binary_elementwise_dispatch(
  std::string_view name,
  const NativeArrayHandle& lhs,
  const NativeArrayHandle& rhs,
  const std::optional<NativeArrayHandle>& output);

}  // namespace cupynumeric::ufunc
