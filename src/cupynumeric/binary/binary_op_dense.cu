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

#include "cupynumeric/binary/binary_op_dense.h"

#include "cupynumeric/utilities/thrust_util.h"

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/zip_iterator.h>

namespace cupynumeric {

template <typename FUNC, typename LHS, typename RHS1, typename RHS2>
void dense_case(
  size_t volume, FUNC func, LHS* out, const RHS1* in1, const RHS2* in2, cudaStream_t stream)
{
  thrust::transform(DEFAULT_POLICY.on(stream),
                    thrust::make_zip_iterator(thrust::make_tuple(in1, in2)),
                    thrust::make_zip_iterator(thrust::make_tuple(in1 + volume, in2 + volume)),
                    out,
                    [func] __device__(auto&& pair) noexcept {
                      return func(thrust::get<0>(pair), thrust::get<1>(pair));
                    });
}

namespace {

struct DenseCaseReferencer {
  template <typename FUNC, typename LHS, typename RHS1, typename RHS2>
  static void reference()
  {
    detail::force_instantiation(&dense_case<FUNC, LHS, RHS1, RHS2>);
  }
};

}  // namespace

// Never executed; defined solely so this translation unit emits every
// dense_case specialization binary_op.cu references.
void reference_binary_dense_case_instantiations()
{
  reference_binary_dense_instantiations<DenseCaseReferencer>();
}

}  // namespace cupynumeric
