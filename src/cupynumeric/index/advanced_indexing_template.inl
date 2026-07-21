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

// Useful for IDEs
#include "cupynumeric/index/advanced_indexing.h"
#include "cupynumeric/pitches.h"

namespace cupynumeric {

using namespace legate;

template <VariantKind KIND, Type::Code CODE, int IN_DIM, int OUT_DIM, typename OUT_TYPE>
struct AdvancedIndexingImplBody;

template <VariantKind KIND, Type::Code CODE>
struct AdvancedIndexingImpl {
  TaskContext context;
  explicit AdvancedIndexingImpl(TaskContext context) : context(context) {}

  // current implementaion of the ND-output regions requires all regions
  // to have the same DIM.
  template <int IN_DIM, int OUT_DIM, std::enable_if_t<(OUT_DIM <= IN_DIM)>* = nullptr>
  void operator()(AdvancedIndexingArgs& args) const
  {
    using VAL = type_of<CODE>;

    constexpr auto KEY_DIM = IN_DIM - OUT_DIM + 1;
    const auto input_rect  = args.input_array.shape<IN_DIM>();
    auto input_arr         = args.input_array.read_accessor<VAL, IN_DIM>(input_rect);
    Pitches<IN_DIM - 1> input_pitches{};
    size_t volume = input_pitches.flatten(input_rect);

    const auto index_rect = args.indexing_array.shape<IN_DIM>();
    // this task is executed only for the case when index array is a bool type
    auto index_arr = args.indexing_array.read_accessor<bool, IN_DIM>(index_rect);
#ifdef DEBUG_CUPYNUMERIC
    // we make sure that index and input shapes are the same on the python side.
    // checking this one more time here
    assert(index_rect == input_rect);
#endif

    if (volume == 0) {
      args.output.bind_empty_data();
      return;
    }

    // skip_size is number of elements per each out[KEY_DIM-1] sub-array
    size_t skip_size = 1;
    for (int dim = KEY_DIM; dim < IN_DIM; ++dim) {
      skip_size *= (input_rect.hi[dim] - input_rect.lo[dim]) + 1;
    }

    if (args.is_set) {
      AdvancedIndexingImplBody<KIND, CODE, IN_DIM, OUT_DIM, NDPoint<IN_DIM>>{context}(
        args.output, input_arr, index_arr, input_pitches, input_rect, volume, skip_size);
    } else {
      AdvancedIndexingImplBody<KIND, CODE, IN_DIM, OUT_DIM, VAL>{context}(
        args.output, input_arr, index_arr, input_pitches, input_rect, volume, skip_size);
    }
  }

  template <int IN_DIM, int OUT_DIM, std::enable_if_t<!(OUT_DIM <= IN_DIM)>* = nullptr>
  void operator()(AdvancedIndexingArgs& args) const
  {
  }
};

template <VariantKind KIND>
struct AdvancedIndexingDispatcher {
  template <Type::Code CODE>
  void operator()(AdvancedIndexingArgs& args, TaskContext context) const
  {
    double_dispatch(std::max(1, args.input_array.dim()),
                    args.output.dim(),
                    AdvancedIndexingImpl<KIND, CODE>{context},
                    args);
  }
};

template <VariantKind KIND>
static void advanced_indexing_template(TaskContext& context)
{
  // is_set flag is used to fill NDPoint<N> field for in-place assignment operation
  bool is_set = context.scalar(0).value<bool>();
  AdvancedIndexingArgs args{context.output(0), context.input(0), context.input(1), is_set};

  type_dispatch(args.input_array.code(), AdvancedIndexingDispatcher<KIND>{}, args, context);
}

}  // namespace cupynumeric
