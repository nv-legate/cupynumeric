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
#include <cstdint>
#include <optional>
#include <string_view>

#include "legate/type/types.h"

namespace cupynumeric::ufunc {

inline constexpr std::int32_t MAX_DESCRIPTOR_SIGNATURE_INPUTS  = 2;
inline constexpr std::int32_t MAX_DESCRIPTOR_SIGNATURE_OUTPUTS = 2;
inline constexpr std::int32_t MAX_DESCRIPTOR_SIGNATURE_TEXT_CHARS =
  MAX_DESCRIPTOR_SIGNATURE_INPUTS + MAX_DESCRIPTOR_SIGNATURE_OUTPUTS;

struct UfuncSignature {
  std::int32_t nin{0};
  std::int32_t nout{0};
  std::int32_t text_size{0};
  std::array<char, MAX_DESCRIPTOR_SIGNATURE_INPUTS> input_dtypes{};
  std::array<char, MAX_DESCRIPTOR_SIGNATURE_OUTPUTS> output_dtypes{};
  std::array<legate::Type::Code, MAX_DESCRIPTOR_SIGNATURE_INPUTS> input_type_codes{
    legate::Type::Code::NIL, legate::Type::Code::NIL};
  std::array<legate::Type::Code, MAX_DESCRIPTOR_SIGNATURE_OUTPUTS> output_type_codes{
    legate::Type::Code::NIL, legate::Type::Code::NIL};
  bool valid{false};
};

struct UfuncSignatureText {
  std::array<char, MAX_DESCRIPTOR_SIGNATURE_TEXT_CHARS> chars{};
  std::int32_t size{0};
};

[[nodiscard]] constexpr std::optional<legate::Type::Code> type_code_from_dtype_char(
  char dtype) noexcept
{
  switch (dtype) {
    case '?': return legate::Type::Code::BOOL;
    case 'b': return legate::Type::Code::INT8;
    case 'B': return legate::Type::Code::UINT8;
    case 'h': return legate::Type::Code::INT16;
    case 'H': return legate::Type::Code::UINT16;
    case 'i': return legate::Type::Code::INT32;
    case 'I': return legate::Type::Code::UINT32;
    case 'l': return legate::Type::Code::INT64;
    case 'L': return legate::Type::Code::UINT64;
    case 'q': return legate::Type::Code::INT64;
    case 'Q': return legate::Type::Code::UINT64;
    case 'e': return legate::Type::Code::FLOAT16;
    case 'f': return legate::Type::Code::FLOAT32;
    case 'd': return legate::Type::Code::FLOAT64;
    case 'F': return legate::Type::Code::COMPLEX64;
    case 'D': return legate::Type::Code::COMPLEX128;
  }
  return std::nullopt;
}

namespace detail {

[[nodiscard]] constexpr bool set_input_dtype(UfuncSignature& signature,
                                             std::int32_t index,
                                             char dtype) noexcept
{
  const auto type_code = type_code_from_dtype_char(dtype);
  if (!type_code.has_value()) {
    return false;
  }
  signature.input_dtypes[static_cast<std::size_t>(index)]     = dtype;
  signature.input_type_codes[static_cast<std::size_t>(index)] = *type_code;
  return true;
}

[[nodiscard]] constexpr bool set_output_dtype(UfuncSignature& signature,
                                              std::int32_t index,
                                              char dtype) noexcept
{
  const auto type_code = type_code_from_dtype_char(dtype);
  if (!type_code.has_value()) {
    return false;
  }
  signature.output_dtypes[static_cast<std::size_t>(index)]     = dtype;
  signature.output_type_codes[static_cast<std::size_t>(index)] = *type_code;
  return true;
}

}  // namespace detail

[[nodiscard]] constexpr UfuncSignature parse_unary_signature(std::string_view text) noexcept
{
  UfuncSignature result{};
  if (text.empty() || text.size() > MAX_DESCRIPTOR_SIGNATURE_OUTPUTS + 1) {
    return result;
  }

  result.nin       = 1;
  result.text_size = static_cast<std::int32_t>(text.size());
  if (!detail::set_input_dtype(result, 0, text[0])) {
    return result;
  }

  if (text.size() == 1) {
    result.nout = 1;
    if (!detail::set_output_dtype(result, 0, text[0])) {
      return result;
    }
  } else {
    result.nout = static_cast<std::int32_t>(text.size() - 1);
    for (std::int32_t idx = 0; idx < result.nout; ++idx) {
      if (!detail::set_output_dtype(result, idx, text[static_cast<std::size_t>(idx + 1)])) {
        return result;
      }
    }
  }

  result.valid = true;
  return result;
}

[[nodiscard]] constexpr UfuncSignature parse_binary_signature(std::string_view text) noexcept
{
  UfuncSignature result{};
  if (text.empty() || (text.size() != 1 && text.size() != 3)) {
    return result;
  }

  result.nin       = 2;
  result.nout      = 1;
  result.text_size = static_cast<std::int32_t>(text.size());
  if (text.size() == 1) {
    if (!detail::set_input_dtype(result, 0, text[0]) ||
        !detail::set_input_dtype(result, 1, text[0]) ||
        !detail::set_output_dtype(result, 0, text[0])) {
      return result;
    }
  } else if (!detail::set_input_dtype(result, 0, text[0]) ||
             !detail::set_input_dtype(result, 1, text[1]) ||
             !detail::set_output_dtype(result, 0, text[2])) {
    return result;
  }

  result.valid = true;
  return result;
}

template <std::size_t SIZE>
[[nodiscard]] constexpr std::array<UfuncSignature, SIZE> parse_unary_signatures(
  const std::array<std::string_view, SIZE>& texts) noexcept
{
  std::array<UfuncSignature, SIZE> result{};
  for (std::size_t idx = 0; idx < SIZE; ++idx) {
    result[idx] = parse_unary_signature(texts[idx]);
  }
  return result;
}

template <std::size_t SIZE>
[[nodiscard]] constexpr std::array<UfuncSignature, SIZE> parse_binary_signatures(
  const std::array<std::string_view, SIZE>& texts) noexcept
{
  std::array<UfuncSignature, SIZE> result{};
  for (std::size_t idx = 0; idx < SIZE; ++idx) {
    result[idx] = parse_binary_signature(texts[idx]);
  }
  return result;
}

template <std::size_t SIZE>
[[nodiscard]] constexpr bool all_signatures_valid(
  const std::array<UfuncSignature, SIZE>& signatures) noexcept
{
  for (const auto& signature : signatures) {
    if (!signature.valid) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] constexpr UfuncSignatureText signature_text(const UfuncSignature& signature) noexcept
{
  UfuncSignatureText result{};
  if (!signature.valid) {
    return result;
  }

  if (signature.text_size == 1) {
    result.chars[0] = signature.input_dtypes[0];
    result.size     = 1;
    return result;
  }

  for (std::int32_t idx = 0; idx < signature.nin; ++idx) {
    result.chars[static_cast<std::size_t>(result.size)] =
      signature.input_dtypes[static_cast<std::size_t>(idx)];
    ++result.size;
  }
  for (std::int32_t idx = 0; idx < signature.nout; ++idx) {
    result.chars[static_cast<std::size_t>(result.size)] =
      signature.output_dtypes[static_cast<std::size_t>(idx)];
    ++result.size;
  }
  return result;
}

}  // namespace cupynumeric::ufunc
