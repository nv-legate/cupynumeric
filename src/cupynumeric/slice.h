/* Copyright 2024 NVIDIA Corporation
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
 *
 */

#pragma once

#include <legate/data/slice.h>

#include <cstdint>
#include <optional>
#include <variant>

namespace cupynumeric {

using slice = legate::Slice;

constexpr auto open = legate::Slice::OPEN;

using slice_index = std::variant<slice, std::int64_t, std::uint64_t>;

}  // namespace cupynumeric
