/*
 * Copyright 2026 NVIDIA Corporation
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
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "legate/utilities/span.h"

#include "cupynumeric/binary/binary_op_util.h"
#include "cupynumeric/ufunc/signature.h"
#include "cupynumeric/unary/unary_op_util.h"
#include "cupynumeric/unary/unary_red_util.h"

namespace cupynumeric::ufunc {

enum class DtypeResolverKind : std::uint8_t {
  COMMON_TYPE,
  MATCH_SIGNATURE,
};

enum class PostResolutionPolicy : std::uint8_t {
  NONE,
  COMPARISON,
};

struct DtypeOpCodeOverride {
  char dtype;
  UnaryOpCode op_code;
};

struct UnaryUfuncDescriptor {
  static constexpr std::int32_t NIN  = 1;
  static constexpr std::int32_t NOUT = 1;

  std::string_view name;
  UnaryOpCode op_code;
  legate::Span<const UfuncSignature> signatures;
  legate::Span<const DtypeOpCodeOverride> dtype_op_code_overrides;
  PostResolutionPolicy post_resolution_policy{PostResolutionPolicy::NONE};

  [[nodiscard]] constexpr std::int32_t nin() const noexcept { return NIN; }
  [[nodiscard]] constexpr std::int32_t nout() const noexcept { return NOUT; }
};

struct BinaryUfuncDescriptor {
  static constexpr std::int32_t NIN  = 2;
  static constexpr std::int32_t NOUT = 1;

  std::string_view name;
  BinaryOpCode op_code;
  std::optional<UnaryRedCode> reduction_op_code;
  legate::Span<const UfuncSignature> signatures;
  DtypeResolverKind dtype_resolver_kind{DtypeResolverKind::COMMON_TYPE};
  PostResolutionPolicy post_resolution_policy{PostResolutionPolicy::NONE};

  [[nodiscard]] constexpr std::int32_t nin() const noexcept { return NIN; }
  [[nodiscard]] constexpr std::int32_t nout() const noexcept { return NOUT; }
};

struct MultioutUnaryUfuncDescriptor {
  static constexpr std::int32_t NIN = 1;

  std::string_view name;
  UnaryOpCode op_code;
  std::int32_t nout;
  legate::Span<const UfuncSignature> signatures;
  PostResolutionPolicy post_resolution_policy{PostResolutionPolicy::NONE};

  [[nodiscard]] constexpr std::int32_t nin() const noexcept { return NIN; }
};

}  // namespace cupynumeric::ufunc
