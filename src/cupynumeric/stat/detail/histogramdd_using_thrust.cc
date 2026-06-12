/* Copyright 2025 NVIDIA Corporation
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

#include <legate/data/buffer.h>
#include <cupynumeric/stat/detail/histogramdd_using_thrust.h>

namespace cupynumeric {

namespace detail {

using namespace legate::mapping;

// use this large alignment because it is sometimes used in cub (and so transitively affects us
// through thrust)
static constexpr size_t DEFAULT_ALIGNMENT = 256;

namespace {
size_t pad(size_t bytes)
{
  size_t blocks = (bytes + DEFAULT_ALIGNMENT - 1) / DEFAULT_ALIGNMENT;
  return blocks * DEFAULT_ALIGNMENT;
}
}  // namespace

std::optional<size_t> histogramdd_using_thrust_allocation_pool_size(const Task&, StoreTarget)
{
  return 0;
}

}  // namespace detail

}  // namespace cupynumeric
