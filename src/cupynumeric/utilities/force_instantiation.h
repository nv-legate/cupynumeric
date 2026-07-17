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

namespace cupynumeric {

namespace detail {

// Helpers for reliably emitting template instantiations in a translation unit
// whose definitions are referenced from other TUs across a compilation boundary.
//
// The dense-case helpers (dense_case, dense_rhs*_scalar_case) are declared in
// headers and defined in dedicated *_dense.cu TUs, so their callers (binary_op.cu,
// unary_op.cu, convert.cu) emit external references rather than instantiating the
// expensive Thrust code themselves. Each defining TU must therefore emit a
// definition for every specialization its callers can reference. The natural
// idiom -- walk the dispatch space and ODR-use each specialization with a
// discarded `&fn` -- does not survive optimization under nvcc at -O3:
//
//   1. The dispatch switches (op_dispatch/double_dispatch/type_dispatch) are
//      handed a compile-time-constant selector, so the optimizer folds each
//      switch to that single case and drops the ODR-uses in every other case.
//   2. A discarded address-take (`static_cast<void>(&fn)`) has no observable
//      effect, so it is deleted before the linkonce_odr definition is emitted.
//
// The two helpers below defeat each effect. They are only ever reached from the
// never-executed reference_*_dense_case_instantiations() functions, so their tiny
// runtime cost is irrelevant.

// Launders a value through a volatile object so the optimizer cannot see it as a
// compile-time constant. Passing the result as a dispatch selector keeps every
// switch case live (none is provably dead), preserving the instantiations they
// reference.
template <typename T>
T opaque(T value)
{
  volatile T v = value;
  return v;
}

// ODR-uses fn through a volatile store. A volatile store is an observable side
// effect the optimizer must keep, so the address is genuinely materialized and
// the referenced function's definition is emitted in this translation unit.
template <typename Fn>
void force_instantiation(Fn* fn)
{
  static Fn* volatile sink;
  sink = fn;
}

}  // namespace detail

}  // namespace cupynumeric
