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

#include "cupynumeric/unary/convert.h"
#include "cupynumeric/utilities/force_instantiation.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

namespace cupynumeric {

// The dense-case helper wraps the Thrust call used by the convert GPU variant.
// Its definition lives in convert_dense.cu so the (expensive) Thrust
// instantiations compile in parallel with convert.cu instead of serializing its
// build. convert.cu only sees this declaration, so it emits external references
// rather than instantiating Thrust itself.
template <typename FUNC, typename ARG, typename RES>
void dense_case(size_t volume, FUNC func, RES* out, const ARG* in, cudaStream_t stream);

namespace detail {

// Walks the same (src, nan-op, dst) space as convert_template.inl and ODR-uses
// the dense_case specialization for every valid combination, so the owning
// translation unit emits its definition. Each dispatch selector is laundered
// through opaque() so its switch cannot fold to a single case and drop the other
// combinations.
template <ConvertCode NAN_OP, legate::Type::Code SRC_TYPE>
struct ConvertDenseDstReferencer {
  template <legate::Type::Code DST_TYPE, int DIM, std::enable_if_t<SRC_TYPE != DST_TYPE>* = nullptr>
  void operator()() const
  {
    using OP  = ConvertOp<NAN_OP, DST_TYPE, SRC_TYPE>;
    using SRC = legate::type_of<SRC_TYPE>;
    using DST = legate::type_of<DST_TYPE>;
    force_instantiation(&dense_case<OP, SRC, DST>);
  }

  template <legate::Type::Code DST_TYPE, int DIM, std::enable_if_t<SRC_TYPE == DST_TYPE>* = nullptr>
  void operator()() const
  {
  }
};

template <legate::Type::Code SRC_TYPE>
struct ConvertDenseNanReferencer {
  template <ConvertCode NAN_OP,
            std::enable_if_t<(legate::is_floating_point<SRC_TYPE>::value ||
                              legate::is_complex<SRC_TYPE>::value) ||
                             NAN_OP == ConvertCode::NOOP>* = nullptr>
  void operator()() const
  {
    legate::double_dispatch(
      1, opaque(legate::Type::Code::BOOL), ConvertDenseDstReferencer<NAN_OP, SRC_TYPE>{});
  }

  template <ConvertCode NAN_OP,
            std::enable_if_t<!((legate::is_floating_point<SRC_TYPE>::value ||
                                legate::is_complex<SRC_TYPE>::value) ||
                               (NAN_OP == ConvertCode::NOOP))>* = nullptr>
  void operator()() const
  {
  }
};

struct ConvertDenseSrcReferencer {
  template <legate::Type::Code SRC_TYPE>
  void operator()() const
  {
    op_dispatch(opaque(ConvertCode::NOOP), ConvertDenseNanReferencer<SRC_TYPE>{});
  }
};

}  // namespace detail

}  // namespace cupynumeric
