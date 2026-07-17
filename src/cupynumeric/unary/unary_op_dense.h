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

#include "cupynumeric/unary/unary_op.h"
#include "cupynumeric/utilities/force_instantiation.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

namespace cupynumeric {

// The dense-case helper wraps the Thrust call used by the unary op GPU variant.
// Its definition lives in unary_op_dense.cu so the (expensive) Thrust
// instantiations compile in parallel with unary_op.cu instead of serializing
// its build. unary_op.cu only sees this declaration, so it emits external
// references rather than instantiating Thrust itself.
template <typename FUNC, typename ARG, typename RES>
void dense_case(size_t volume, FUNC func, RES* out, const ARG* in, cudaStream_t stream);

namespace detail {

// Walks the same (op, type) space as the real dispatch and ODR-uses the dense_case
// specialization for every valid combination, so the owning translation unit
// emits its definition.
template <UnaryOpCode OP_CODE>
struct UnaryDenseTypeReferencer {
  template <legate::Type::Code CODE,
            int DIM,
            std::enable_if_t<UnaryOp<OP_CODE, CODE>::valid>* = nullptr>
  void operator()() const
  {
    using OP  = UnaryOp<OP_CODE, CODE>;
    using ARG = typename OP::T;
    using RES = std::result_of_t<OP(ARG)>;
    force_instantiation(&dense_case<OP, ARG, RES>);
  }

  template <legate::Type::Code CODE,
            int DIM,
            std::enable_if_t<!UnaryOp<OP_CODE, CODE>::valid>* = nullptr>
  void operator()() const
  {
  }
};

struct UnaryDenseOpReferencer {
  template <UnaryOpCode OP_CODE>
  void operator()() const
  {
    // Mirror unary_op_template.inl's double_dispatch so we enumerate exactly the
    // (type, dim) set the task can reach. The dim is pinned to 1 (dense_case does
    // not depend on it), but the type selector is laundered through opaque() so the
    // switch cannot fold to a single case and drop the other types.
    legate::double_dispatch(
      1, opaque(legate::Type::Code::BOOL), UnaryDenseTypeReferencer<OP_CODE>{});
  }
};

}  // namespace detail

}  // namespace cupynumeric
