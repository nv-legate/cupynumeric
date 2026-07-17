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

#include "cupynumeric/unary/convert_dense.h"

#include "cupynumeric/utilities/thrust_util.h"

#include <thrust/execution_policy.h>
#include <thrust/functional.h>

namespace cupynumeric {

template <typename FUNC, typename ARG, typename RES>
void dense_case(size_t volume, FUNC func, RES* out, const ARG* in, cudaStream_t stream)
{
  thrust::transform(DEFAULT_POLICY.on(stream), in, in + volume, out, func);
}

// Never executed; defined solely so this translation unit emits every dense_case
// specialization convert.cu references.
void reference_convert_dense_case_instantiations()
{
  // opaque() keeps the type_dispatch switch from folding to the BOOL case, so
  // every source type's instantiations are emitted; the nested referencers do the
  // same for the per-nan-op and per-destination-type switches.
  legate::type_dispatch(detail::opaque(legate::Type::Code::BOOL),
                        detail::ConvertDenseSrcReferencer{});
}

}  // namespace cupynumeric
