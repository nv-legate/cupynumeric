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

#include "cupynumeric/stat/histogram.h"
#include "cupynumeric/stat/histogram_template.inl"

#include "cupynumeric/cuda_help.h"

#include "cupynumeric/stat/histogram.cuh"
#include "cupynumeric/stat/histogram_impl.h"

#include "cupynumeric/utilities/thrust_util.h"
#include <cupynumeric/utilities/thrust_allocator.h>

#include <tuple>

// #define _DEBUG
#ifdef _DEBUG
#include <iostream>
#include <iterator>
#include <algorithm>
#include <numeric>

#include <thrust/host_vector.h>
#endif

namespace cupynumeric {

template <Type::Code CODE>
struct HistogramImplBody<VariantKind::GPU, CODE> {
  TaskContext context;
  explicit HistogramImplBody(TaskContext context) : context(context) {}

  using VAL = type_of<CODE>;

  // for now, it has been decided to hardcode these types:
  //
  using BinType    = double;
  using WeightType = double;

  // in the future we might relax relax that requirement,
  // but complicate dispatching:
  //
  // template <typename BinType = VAL, typename WeightType = VAL>
  void operator()(const AccessorRO<VAL, 1>& src,
                  const NDRect<1>& src_rect,
                  const AccessorRO<BinType, 1>& bins,
                  const NDRect<1>& bins_rect,
                  const AccessorRO<WeightType, 1>& weights,
                  const NDRect<1>& weights_rect,
                  const AccessorRD<SumReduction<WeightType>, true, 1>& result,
                  const NDRect<1>& result_rect) const
  {
    auto alloc   = ThrustAllocator(Memory::Kind::GPU_FB_MEM);
    auto stream  = context.get_task_stream();
    auto exe_pol = DEFAULT_POLICY(alloc).on(stream);

    detail::histogram_wrapper(exe_pol,
                              src,
                              src_rect,
                              bins,
                              bins_rect,
                              weights,
                              weights_rect,
                              result,
                              result_rect,
                              static_cast<cudaStream_t>(stream));
  }
};

/*static*/ void HistogramTask::gpu_variant(TaskContext context)
{
  histogram_template<VariantKind::GPU>(context);
}

}  // namespace cupynumeric
