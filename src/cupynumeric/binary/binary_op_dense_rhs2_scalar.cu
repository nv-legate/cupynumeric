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

namespace cupynumeric {

template <typename FUNC, typename LHS, typename RHS1, typename RHS2>
void dense_rhs2_scalar_case(
  size_t volume, FUNC func, LHS* out, const RHS1* in1, const RHS2* in2, cudaStream_t stream)
{
  thrust::transform(DEFAULT_POLICY.on(stream),
                    in1,
                    in1 + volume,
                    out,
                    [func, in2] __device__(auto&& value) noexcept { return func(value, *in2); });
}

namespace {

struct DenseRhs2ScalarReferencer {
  template <typename FUNC, typename LHS, typename RHS1, typename RHS2>
  static void reference()
  {
    detail::force_instantiation(&dense_rhs2_scalar_case<FUNC, LHS, RHS1, RHS2>);
  }
};

}  // namespace

// Never executed; defined solely so this translation unit emits every
// dense_rhs2_scalar_case specialization binary_op.cu references.
void reference_binary_dense_rhs2_scalar_case_instantiations()
{
  reference_binary_dense_instantiations<DenseRhs2ScalarReferencer>();
}

}  // namespace cupynumeric
