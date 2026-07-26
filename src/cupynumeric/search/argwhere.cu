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

#include "cupynumeric/search/argwhere.h"
#include "cupynumeric/search/argwhere_template.inl"
#include "cupynumeric/search/nonzero.cuh"

#include "cupynumeric/cuda_help.h"

namespace cupynumeric {

template <typename VAL, int32_t DIM>
static __global__ void __launch_bounds__(THREADS_PER_BLOCK, MIN_CTAS_PER_SM)
  argwhere_kernel(size_t volume,
                  AccessorRO<VAL, DIM> in,
                  Pitches<DIM - 1> pitches,
                  NDPoint<DIM> origin,
                  NDBuffer<int64_t> offsets,
                  NDBuffer<int64_t, 2> output,
                  int32_t actual_ndim)
{
  const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= volume) {
    return;
  }

  auto in_p = pitches.unflatten(tid, origin);
  if (in[in_p] != VAL(0)) {
    auto offset = offsets[tid];
    for (int32_t dim = 0; dim < actual_ndim; ++dim) {
      output[NDPoint<2>(offset, dim)] = in_p[dim];
    }
  }
}

template <Type::Code CODE, int DIM>
struct ArgWhereImplBody<VariantKind::GPU, CODE, DIM> {
  TaskContext context;
  explicit ArgWhereImplBody(TaskContext context) : context(context) {}

  using VAL = type_of<CODE>;

  void operator()(legate::PhysicalStore& out_array,
                  AccessorRO<VAL, DIM> input,
                  const Pitches<DIM - 1>& pitches,
                  const NDRect<DIM>& rect,
                  size_t volume,
                  int32_t actual_ndim) const
  {
    auto stream = context.get_task_stream();

    auto offsets = create_buffer<int64_t>(volume, legate::Memory::Kind::GPU_FB_MEM);
    auto size    = compute_offsets(input, pitches, rect, volume, offsets, stream);
    CUPYNUMERIC_CHECK_CUDA_STREAM(stream);

    auto out = out_array.create_output_buffer<int64_t, 2>(NDPoint<2>(size, actual_ndim), true);

    if (size > 0) {
      const size_t blocks = (volume + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
      argwhere_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
        volume, input, pitches, rect.lo, offsets, out, actual_ndim);
      CUPYNUMERIC_CHECK_CUDA_STREAM(stream);
    }
  }
};

/*static*/ void ArgWhereTask::gpu_variant(TaskContext context)
{
  argwhere_template<VariantKind::GPU>(context);
}

}  // namespace cupynumeric
