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

#include "cupynumeric/binary/binary_op.h"
#include "cupynumeric/utilities/force_instantiation.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

namespace cupynumeric {

// The dense-case helpers below wrap the Thrust calls used by the binary op GPU
// variant. Their definitions live in dedicated translation units
// (binary_op_dense*.cu) so that the expensive Thrust instantiations compile in
// parallel with binary_op.cu instead of serializing its build. binary_op.cu
// only sees these declarations, so it emits external references rather than
// instantiating Thrust itself.
template <typename FUNC, typename LHS, typename RHS1, typename RHS2>
void dense_case(
  size_t volume, FUNC func, LHS* out, const RHS1* in1, const RHS2* in2, cudaStream_t stream);

template <typename FUNC, typename LHS, typename RHS1, typename RHS2>
void dense_rhs1_scalar_case(
  size_t volume, FUNC func, LHS* out, const RHS1* in1, const RHS2* in2, cudaStream_t stream);

template <typename FUNC, typename LHS, typename RHS1, typename RHS2>
void dense_rhs2_scalar_case(
  size_t volume, FUNC func, LHS* out, const RHS1* in1, const RHS2* in2, cudaStream_t stream);

namespace detail {

// Walks the same (op, type) space as the real dispatch and hands every valid
// combination to Referencer::reference<FUNC, LHS, RHS1, RHS2>(), which ODR-uses
// the matching dense-case specialization so the owning translation unit emits
// its definition.
template <typename Referencer, BinaryOpCode OP_CODE>
struct BinaryDenseTypeReferencer {
  template <legate::Type::Code CODE,
            int DIM,
            std::enable_if_t<BinaryOp<OP_CODE, CODE>::valid>* = nullptr>
  void operator()() const
  {
    using OP   = BinaryOp<OP_CODE, CODE>;
    using RHS1 = legate::type_of<CODE>;
    using RHS2 = rhs2_of_binary_op<OP_CODE, CODE>;
    using LHS  = std::result_of_t<OP(RHS1, RHS2)>;
    Referencer::template reference<OP, LHS, RHS1, RHS2>();
  }

  template <legate::Type::Code CODE,
            int DIM,
            std::enable_if_t<!BinaryOp<OP_CODE, CODE>::valid>* = nullptr>
  void operator()() const
  {
  }
};

template <typename Referencer>
struct BinaryDenseOpReferencer {
  template <BinaryOpCode OP_CODE>
  void operator()() const
  {
    // Mirror binary_op_template.inl's double_dispatch so we enumerate exactly the
    // (type, dim) set the task can reach. The dim is pinned to 1 (dense_case does
    // not depend on it), but the type selector is laundered through opaque() so
    // the switch cannot fold to a single case and drop the other types.
    legate::double_dispatch(
      1, opaque(legate::Type::Code::BOOL), BinaryDenseTypeReferencer<Referencer, OP_CODE>{});
  }
};

}  // namespace detail

// Instantiated (but never executed) from each binary_op_dense*.cu to force that
// translation unit to emit the dense-case definition for every valid (op, type)
// the binary op task can reference.
template <typename Referencer>
void reference_binary_dense_instantiations()
{
  // opaque() keeps the op_dispatch switch from folding to the ADD case, so every
  // op's instantiations are emitted; BinaryDenseOpReferencer does the same for the
  // per-type switch.
  op_dispatch(detail::opaque(BinaryOpCode::ADD), detail::BinaryDenseOpReferencer<Referencer>{});
}

}  // namespace cupynumeric
