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

#include "cupynumeric/mapper.h"
#include "legate/utilities/assert.h"

#include <cupynumeric/stat/histogramdd.h>

using namespace legate;
using namespace legate::mapping;

namespace cupynumeric {

Scalar CuPyNumericMapper::tunable_value(TunableID tunable_id)
{
  LEGATE_ABORT("cuPyNumeric does not use any tunable values");
}

std::vector<StoreMapping> CuPyNumericMapper::store_mappings(
  const mapping::Task&, const std::vector<mapping::StoreTarget>&)
{
  return {};
}

namespace {

// Use an accessor type with the maximum number of dimensions for the size approximation
using ACC_TYPE = legate::AccessorRO<std::int8_t, LEGATE_MAX_DIM>;

[[nodiscard]] constexpr std::size_t aligned_size(std::size_t size, std::size_t alignment)
{
  return (size + alignment - 1) / alignment * alignment;
}

constexpr std::size_t DEFAULT_ALIGNMENT = 16;

// Compute the total batch size for a given array and number of fixed dimensions
// Fixed dimensions are the trailing dimensions that are not part of the batch
// For example, for batched matrix operations, num_fixed_dims would be 2 (the matrix dimensions)
template <typename Array>
[[nodiscard]] std::int64_t compute_batchsize(const Array& array, std::int32_t num_fixed_dims)
{
  auto domain                  = array.domain();
  std::int64_t batchsize_total = 1;
  auto dim                     = domain.dim;

  for (std::int32_t i = 0; i < dim - num_fixed_dims; ++i) {
    auto extent = domain.rect_data[i + dim] - domain.rect_data[i] + 1;
    batchsize_total *= extent;
  }

  return batchsize_total;
}

}  // namespace

std::optional<std::size_t> CuPyNumericMapper::allocation_pool_size(const legate::mapping::Task&,
                                                                   legate::mapping::StoreTarget)
{
  return {};
}

}  // namespace cupynumeric
