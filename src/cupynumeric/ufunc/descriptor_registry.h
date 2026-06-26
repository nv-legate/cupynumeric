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

#include <array>
#include <cstddef>
#include <string_view>

#include "cupynumeric/ufunc/descriptor.h"

namespace cupynumeric::ufunc {
namespace detail {

template <typename T, std::size_t SIZE>
[[nodiscard]] constexpr legate::Span<const T> span_from(const std::array<T, SIZE>& values) noexcept
{
  return legate::Span<const T>{values.data(), values.size()};
}

template <std::size_t LHS_SIZE, std::size_t RHS_SIZE>
[[nodiscard]] constexpr std::array<std::string_view, LHS_SIZE + RHS_SIZE> concat_types(
  const std::array<std::string_view, LHS_SIZE>& lhs,
  const std::array<std::string_view, RHS_SIZE>& rhs) noexcept
{
  std::array<std::string_view, LHS_SIZE + RHS_SIZE> result{};
  for (std::size_t idx = 0; idx < LHS_SIZE; ++idx) {
    result[idx] = lhs[idx];
  }
  for (std::size_t idx = 0; idx < RHS_SIZE; ++idx) {
    result[LHS_SIZE + idx] = rhs[idx];
  }
  return result;
}

template <std::size_t SIZE>
[[nodiscard]] constexpr std::array<std::array<char, 4>, SIZE> relation_type_storage(
  const std::array<std::string_view, SIZE>& dtypes) noexcept
{
  std::array<std::array<char, 4>, SIZE> result{};
  for (std::size_t idx = 0; idx < SIZE; ++idx) {
    result[idx] = {dtypes[idx][0], dtypes[idx][0], '?', '\0'};
  }
  return result;
}

template <std::size_t SIZE>
[[nodiscard]] constexpr std::array<std::string_view, SIZE> relation_types_from_storage(
  const std::array<std::array<char, 4>, SIZE>& storage) noexcept
{
  std::array<std::string_view, SIZE> result{};
  for (std::size_t idx = 0; idx < SIZE; ++idx) {
    result[idx] = std::string_view{storage[idx].data(), 3};
  }
  return result;
}

inline constexpr std::array<std::string_view, 1> kBooleanTypes{"?"};

inline constexpr std::array<std::string_view, 10> kIntegerTypes{
  "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"};

inline constexpr std::array<std::string_view, 3> kFloatTypes{"e", "f", "d"};

inline constexpr std::array<std::string_view, 2> kComplexTypes{"F", "D"};

inline constexpr auto kFloatAndComplexTypes = concat_types(kFloatTypes, kComplexTypes);

inline constexpr auto kAllButBooleanTypes = concat_types(kIntegerTypes, kFloatAndComplexTypes);

inline constexpr auto kAllTypes = concat_types(kBooleanTypes, kAllButBooleanTypes);

inline constexpr auto kInvertTypes = concat_types(kBooleanTypes, kIntegerTypes);

inline constexpr auto kRelationAllTypeStorage = relation_type_storage(kAllTypes);

inline constexpr auto kRelationAllTypes = relation_types_from_storage(kRelationAllTypeStorage);

inline constexpr auto kRelationFloatTypeStorage = relation_type_storage(kFloatTypes);

inline constexpr auto kRelationFloatTypes = relation_types_from_storage(kRelationFloatTypeStorage);

inline constexpr std::array<std::string_view, 3> kLdexpTypes{"eie", "fif", "did"};

inline constexpr std::array<std::string_view, 3> kModfTypes{"eee", "fff", "ddd"};

inline constexpr std::array<std::string_view, 3> kFrexpTypes{"eei", "ffi", "ddi"};

inline constexpr auto kAllButBooleanUnarySignatures = parse_unary_signatures(kAllButBooleanTypes);

inline constexpr auto kFloatUnarySignatures = parse_unary_signatures(kFloatTypes);

inline constexpr auto kInvertUnarySignatures = parse_unary_signatures(kInvertTypes);

inline constexpr auto kAllBinarySignatures = parse_binary_signatures(kAllTypes);

inline constexpr auto kFloatBinarySignatures = parse_binary_signatures(kFloatTypes);

inline constexpr auto kLdexpBinarySignatures = parse_binary_signatures(kLdexpTypes);

inline constexpr auto kRelationAllBinarySignatures = parse_binary_signatures(kRelationAllTypes);

inline constexpr auto kRelationFloatBinarySignatures = parse_binary_signatures(kRelationFloatTypes);

inline constexpr auto kModfMultioutUnarySignatures = parse_unary_signatures(kModfTypes);

inline constexpr auto kFrexpMultioutUnarySignatures = parse_unary_signatures(kFrexpTypes);

static_assert(all_signatures_valid(kAllButBooleanUnarySignatures));
static_assert(all_signatures_valid(kFloatUnarySignatures));
static_assert(all_signatures_valid(kInvertUnarySignatures));
static_assert(all_signatures_valid(kAllBinarySignatures));
static_assert(all_signatures_valid(kFloatBinarySignatures));
static_assert(all_signatures_valid(kLdexpBinarySignatures));
static_assert(all_signatures_valid(kRelationAllBinarySignatures));
static_assert(all_signatures_valid(kRelationFloatBinarySignatures));
static_assert(all_signatures_valid(kModfMultioutUnarySignatures));
static_assert(all_signatures_valid(kFrexpMultioutUnarySignatures));

inline constexpr std::array<DtypeOpCodeOverride, 1> kInvertOverrides{
  DtypeOpCodeOverride{'?', UnaryOpCode::LOGICAL_NOT}};

inline const std::array<UnaryUfuncDescriptor, 6> kUnaryDescriptors{
  UnaryUfuncDescriptor{"absolute",
                       UnaryOpCode::ABSOLUTE,
                       span_from(kFloatUnarySignatures),
                       legate::Span<const DtypeOpCodeOverride>{},
                       PostResolutionPolicy::NONE},
  UnaryUfuncDescriptor{"exp",
                       UnaryOpCode::EXP,
                       span_from(kFloatUnarySignatures),
                       legate::Span<const DtypeOpCodeOverride>{},
                       PostResolutionPolicy::NONE},
  UnaryUfuncDescriptor{"log",
                       UnaryOpCode::LOG,
                       span_from(kFloatUnarySignatures),
                       legate::Span<const DtypeOpCodeOverride>{},
                       PostResolutionPolicy::NONE},
  UnaryUfuncDescriptor{"negative",
                       UnaryOpCode::NEGATIVE,
                       span_from(kAllButBooleanUnarySignatures),
                       legate::Span<const DtypeOpCodeOverride>{},
                       PostResolutionPolicy::NONE},
  UnaryUfuncDescriptor{"sqrt",
                       UnaryOpCode::SQRT,
                       span_from(kFloatUnarySignatures),
                       legate::Span<const DtypeOpCodeOverride>{},
                       PostResolutionPolicy::NONE},
  UnaryUfuncDescriptor{"invert",
                       UnaryOpCode::INVERT,
                       span_from(kInvertUnarySignatures),
                       span_from(kInvertOverrides),
                       PostResolutionPolicy::NONE}};

inline const std::array<BinaryUfuncDescriptor, 7> kBinaryDescriptors{
  BinaryUfuncDescriptor{"add",
                        BinaryOpCode::ADD,
                        UnaryRedCode::SUM,
                        span_from(kAllBinarySignatures),
                        DtypeResolverKind::COMMON_TYPE,
                        PostResolutionPolicy::NONE},
  BinaryUfuncDescriptor{"subtract",
                        BinaryOpCode::SUBTRACT,
                        std::nullopt,
                        span_from(kAllBinarySignatures),
                        DtypeResolverKind::COMMON_TYPE,
                        PostResolutionPolicy::NONE},
  BinaryUfuncDescriptor{"multiply",
                        BinaryOpCode::MULTIPLY,
                        UnaryRedCode::PROD,
                        span_from(kAllBinarySignatures),
                        DtypeResolverKind::COMMON_TYPE,
                        PostResolutionPolicy::NONE},
  BinaryUfuncDescriptor{"true_divide",
                        BinaryOpCode::DIVIDE,
                        std::nullopt,
                        span_from(kFloatBinarySignatures),
                        DtypeResolverKind::COMMON_TYPE,
                        PostResolutionPolicy::NONE},
  BinaryUfuncDescriptor{"greater",
                        BinaryOpCode::GREATER,
                        std::nullopt,
                        span_from(kRelationFloatBinarySignatures),
                        DtypeResolverKind::COMMON_TYPE,
                        PostResolutionPolicy::COMPARISON},
  BinaryUfuncDescriptor{"ldexp",
                        BinaryOpCode::LDEXP,
                        std::nullopt,
                        span_from(kLdexpBinarySignatures),
                        DtypeResolverKind::MATCH_SIGNATURE,
                        PostResolutionPolicy::NONE},
  BinaryUfuncDescriptor{"less",
                        BinaryOpCode::LESS,
                        std::nullopt,
                        span_from(kRelationAllBinarySignatures),
                        DtypeResolverKind::COMMON_TYPE,
                        PostResolutionPolicy::COMPARISON}};

inline const std::array<MultioutUnaryUfuncDescriptor, 2> kMultioutUnaryDescriptors{
  MultioutUnaryUfuncDescriptor{"modf",
                               UnaryOpCode::MODF,
                               2,
                               span_from(kModfMultioutUnarySignatures),
                               PostResolutionPolicy::NONE},
  MultioutUnaryUfuncDescriptor{"frexp",
                               UnaryOpCode::FREXP,
                               2,
                               span_from(kFrexpMultioutUnarySignatures),
                               PostResolutionPolicy::NONE}};

template <typename Descriptor>
[[nodiscard]] inline const Descriptor* find_by_name(
  std::string_view name, legate::Span<const Descriptor> descriptors) noexcept
{
  for (const auto& descriptor : descriptors) {
    if (descriptor.name() == name) {
      return &descriptor;
    }
  }
  return nullptr;
}

}  // namespace detail

[[nodiscard]] inline const UnaryUfuncDescriptor* find_unary_ufunc_descriptor(
  std::string_view name) noexcept
{
  return detail::find_by_name(name, detail::span_from(detail::kUnaryDescriptors));
}

[[nodiscard]] inline const BinaryUfuncDescriptor* find_binary_ufunc_descriptor(
  std::string_view name) noexcept
{
  return detail::find_by_name(name, detail::span_from(detail::kBinaryDescriptors));
}

[[nodiscard]] inline const MultioutUnaryUfuncDescriptor* find_multiout_unary_ufunc_descriptor(
  std::string_view name) noexcept
{
  return detail::find_by_name(name, detail::span_from(detail::kMultioutUnaryDescriptors));
}

}  // namespace cupynumeric::ufunc
