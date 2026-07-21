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

#include "cupynumeric/nullary/fill.h"
#include "cupynumeric/nullary/fill_template.inl"

namespace cupynumeric {

using namespace legate;

template <typename VAL, int32_t DIM>
struct FillImplBody<VariantKind::CPU, VAL, DIM> {
  TaskContext context;
  explicit FillImplBody(TaskContext context) : context(context) {}

  void operator()(AccessorWO<VAL, DIM> out,
                  bool /*host_fill_value*/,
                  const VAL* in,
                  const Pitches<DIM - 1>& pitches,
                  const NDRect<DIM>& rect,
                  bool dense) const
  {
    auto fill_value = *in;
    size_t volume   = rect.volume();
    if (dense) {
      auto outptr = out.ptr(rect);
      for (size_t idx = 0; idx < volume; ++idx) {
        outptr[idx] = fill_value;
      }
    } else {
      for (size_t idx = 0; idx < volume; ++idx) {
        const auto point = pitches.unflatten(idx, rect.lo);
        out[point]       = fill_value;
      }
    }
  }
};

/*static*/ void FillTask::cpu_variant(TaskContext context)
{
  fill_template<VariantKind::CPU>(context);
}

namespace  // unnamed
{
static const auto cupynumeric_reg_task_ = []() -> char {
  FillTask::register_variants();
  return 0;
}();
}  // namespace

}  // namespace cupynumeric
