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

class DtypeOpCodeOverride {
 public:
  constexpr DtypeOpCodeOverride(char dtype, UnaryOpCode op_code) noexcept
    : dtype_{dtype}, op_code_{op_code}
  {
  }

  [[nodiscard]] constexpr char dtype() const noexcept { return dtype_; }
  [[nodiscard]] constexpr UnaryOpCode op_code() const noexcept { return op_code_; }

 private:
  const char dtype_;
  const UnaryOpCode op_code_;
};

class UnaryUfuncDescriptor {
 public:
  static constexpr std::int32_t NIN  = 1;
  static constexpr std::int32_t NOUT = 1;

  constexpr UnaryUfuncDescriptor(std::string_view name,
                                 UnaryOpCode op_code,
                                 legate::Span<const UfuncSignature> signatures,
                                 legate::Span<const DtypeOpCodeOverride> dtype_op_code_overrides,
                                 PostResolutionPolicy post_resolution_policy) noexcept
    : name_{name},
      op_code_{op_code},
      signatures_{signatures},
      dtype_op_code_overrides_{dtype_op_code_overrides},
      post_resolution_policy_{post_resolution_policy}
  {
  }

  [[nodiscard]] constexpr std::string_view name() const noexcept { return name_; }
  [[nodiscard]] constexpr std::int32_t nin() const noexcept { return NIN; }
  [[nodiscard]] constexpr std::int32_t nout() const noexcept { return NOUT; }
  [[nodiscard]] constexpr UnaryOpCode op_code() const noexcept { return op_code_; }
  [[nodiscard]] legate::Span<const UfuncSignature> signatures() const noexcept
  {
    return signatures_;
  }
  [[nodiscard]] legate::Span<const DtypeOpCodeOverride> dtype_op_code_overrides() const noexcept
  {
    return dtype_op_code_overrides_;
  }
  [[nodiscard]] constexpr PostResolutionPolicy post_resolution_policy() const noexcept
  {
    return post_resolution_policy_;
  }

 private:
  const std::string_view name_;
  const UnaryOpCode op_code_;
  const legate::Span<const UfuncSignature> signatures_;
  const legate::Span<const DtypeOpCodeOverride> dtype_op_code_overrides_;
  const PostResolutionPolicy post_resolution_policy_;
};

class BinaryUfuncDescriptor {
 public:
  static constexpr std::int32_t NIN  = 2;
  static constexpr std::int32_t NOUT = 1;

  constexpr BinaryUfuncDescriptor(std::string_view name,
                                  BinaryOpCode op_code,
                                  std::optional<UnaryRedCode> reduction_op_code,
                                  legate::Span<const UfuncSignature> signatures,
                                  DtypeResolverKind dtype_resolver_kind,
                                  PostResolutionPolicy post_resolution_policy) noexcept
    : name_{name},
      op_code_{op_code},
      reduction_op_code_{reduction_op_code},
      signatures_{signatures},
      dtype_resolver_kind_{dtype_resolver_kind},
      post_resolution_policy_{post_resolution_policy}
  {
  }

  [[nodiscard]] constexpr std::string_view name() const noexcept { return name_; }
  [[nodiscard]] constexpr std::int32_t nin() const noexcept { return NIN; }
  [[nodiscard]] constexpr std::int32_t nout() const noexcept { return NOUT; }
  [[nodiscard]] constexpr BinaryOpCode op_code() const noexcept { return op_code_; }
  [[nodiscard]] constexpr std::optional<UnaryRedCode> reduction_op_code() const noexcept
  {
    return reduction_op_code_;
  }
  [[nodiscard]] legate::Span<const UfuncSignature> signatures() const noexcept
  {
    return signatures_;
  }
  [[nodiscard]] constexpr DtypeResolverKind dtype_resolver_kind() const noexcept
  {
    return dtype_resolver_kind_;
  }
  [[nodiscard]] constexpr PostResolutionPolicy post_resolution_policy() const noexcept
  {
    return post_resolution_policy_;
  }

 private:
  const std::string_view name_;
  const BinaryOpCode op_code_;
  const std::optional<UnaryRedCode> reduction_op_code_;
  const legate::Span<const UfuncSignature> signatures_;
  const DtypeResolverKind dtype_resolver_kind_;
  const PostResolutionPolicy post_resolution_policy_;
};

class MultioutUnaryUfuncDescriptor {
 public:
  static constexpr std::int32_t NIN = 1;

  constexpr MultioutUnaryUfuncDescriptor(std::string_view name,
                                         UnaryOpCode op_code,
                                         std::int32_t nout,
                                         legate::Span<const UfuncSignature> signatures,
                                         PostResolutionPolicy post_resolution_policy) noexcept
    : name_{name},
      op_code_{op_code},
      nout_{nout},
      signatures_{signatures},
      post_resolution_policy_{post_resolution_policy}
  {
  }

  [[nodiscard]] constexpr std::string_view name() const noexcept { return name_; }
  [[nodiscard]] constexpr std::int32_t nin() const noexcept { return NIN; }
  [[nodiscard]] constexpr std::int32_t nout() const noexcept { return nout_; }
  [[nodiscard]] constexpr UnaryOpCode op_code() const noexcept { return op_code_; }
  [[nodiscard]] legate::Span<const UfuncSignature> signatures() const noexcept
  {
    return signatures_;
  }
  [[nodiscard]] constexpr PostResolutionPolicy post_resolution_policy() const noexcept
  {
    return post_resolution_policy_;
  }

 private:
  const std::string_view name_;
  const UnaryOpCode op_code_;
  const std::int32_t nout_;
  const legate::Span<const UfuncSignature> signatures_;
  const PostResolutionPolicy post_resolution_policy_;
};

}  // namespace cupynumeric::ufunc
