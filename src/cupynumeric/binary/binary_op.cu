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

#include "cupynumeric/binary/binary_op.h"
#include "cupynumeric/binary/binary_op_template.inl"

#include "cupynumeric/cuda_help.h"
#include "cupynumeric/utilities/thrust_util.h"

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>

namespace cupynumeric {

template <typename Function, typename LHS, typename RHS1, typename RHS2>
static __global__ void __launch_bounds__(THREADS_PER_BLOCK, MIN_CTAS_PER_SM)
  dense_kernel(size_t volume, Function func, LHS* out, const RHS1* in1, const RHS2* in2)
{
  const size_t idx = global_tid_1d();
  if (idx >= volume) {
    return;
  }
  out[idx] = func(in1[idx], in2[idx]);
}

template <typename Function,
          typename WriteAcc,
          typename ReadAcc1,
          typename ReadAcc2,
          typename Pitches,
          typename Rect>
static __global__ void __launch_bounds__(THREADS_PER_BLOCK, MIN_CTAS_PER_SM)
  generic_kernel(size_t volume,
                 Function func,
                 WriteAcc out,
                 ReadAcc1 in1,
                 ReadAcc2 in2,
                 Pitches pitches,
                 Rect rect)
{
  const size_t idx = global_tid_1d();
  if (idx >= volume) {
    return;
  }
  auto point = pitches.unflatten(idx, rect.lo);
  out[point] = func(in1[point], in2[point]);
}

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

template <typename FUNC, typename LHS, typename RHS1, typename RHS2>
void dense_rhs1_scalar_case(
  size_t volume, FUNC func, LHS* out, const RHS1* in1, const RHS2* in2, cudaStream_t stream)
{
  thrust::transform(DEFAULT_POLICY.on(stream),
                    in2,
                    in2 + volume,
                    out,
                    [func, in1] __device__(auto&& value) noexcept { return func(*in1, value); });
}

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

template <BinaryOpCode OP_CODE, Type::Code CODE, int DIM>
struct BinaryOpImplBody<VariantKind::GPU, OP_CODE, CODE, DIM> {
  TaskContext context;
  explicit BinaryOpImplBody(TaskContext context) : context(context) {}

  using OP   = BinaryOp<OP_CODE, CODE>;
  using RHS1 = type_of<CODE>;
  using RHS2 = rhs2_of_binary_op<OP_CODE, CODE>;
  using LHS  = std::result_of_t<OP(RHS1, RHS2)>;

  void operator()(OP func,
                  AccessorWO<LHS, DIM> out,
                  AccessorRO<RHS1, DIM> in1,
                  AccessorRO<RHS2, DIM> in2,
                  const Pitches<DIM - 1>& pitches,
                  const Rect<DIM>& rect,
                  bool dense,
                  bool dense_rhs1_scalar,
                  bool dense_rhs2_scalar) const
  {
    size_t volume       = rect.volume();
    const size_t blocks = (volume + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    auto stream         = context.get_task_stream();
    if (dense) {
      auto outptr = out.ptr(rect);
      auto in1ptr = in1.ptr(rect);
      auto in2ptr = in2.ptr(rect);
      dense_case(volume, func, outptr, in1ptr, in2ptr, stream);
    } else if (dense_rhs1_scalar) {
      size_t strides[DIM];
      auto outptr = out.ptr(rect);
      auto in1ptr = in1.ptr(rect, strides);
      auto in2ptr = in2.ptr(rect);
      dense_rhs1_scalar_case(volume, func, outptr, in1ptr, in2ptr, stream);
    } else if (dense_rhs2_scalar) {
      size_t strides[DIM];
      auto outptr = out.ptr(rect);
      auto in1ptr = in1.ptr(rect);
      auto in2ptr = in2.ptr(rect, strides);
      dense_rhs2_scalar_case(volume, func, outptr, in1ptr, in2ptr, stream);
    } else {
      generic_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
        volume, func, out, in1, in2, pitches, rect);
    }
    CUPYNUMERIC_CHECK_CUDA_STREAM(stream);
  }
};

/*static*/ void BinaryOpTask::gpu_variant(TaskContext context)
{
  binary_op_template<VariantKind::GPU>(context);
}

}  // namespace cupynumeric
