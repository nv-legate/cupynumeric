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

#include "cupynumeric/ufunc/elementwise_dispatch.h"

#include "cupynumeric/ufunc/descriptor_registry.h"
#include "cupynumeric/ufunc/prepare.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cupynumeric::ufunc {
namespace {

[[nodiscard]] legate::Type primitive_type_for_code(legate::Type::Code code)
{
  return legate::primitive_type(code);
}

[[nodiscard]] bool same_shape(const std::vector<std::uint64_t>& lhs,
                              const std::vector<std::uint64_t>& rhs)
{
  return lhs == rhs;
}

[[nodiscard]] std::optional<std::vector<std::uint64_t>> broadcast_shapes(
  const std::vector<std::uint64_t>& lhs, const std::vector<std::uint64_t>& rhs)
{
  const auto lhs_ndim = lhs.size();
  const auto rhs_ndim = rhs.size();
  const auto ndim     = std::max(lhs_ndim, rhs_ndim);
  std::vector<std::uint64_t> result(ndim, 1);

  for (std::size_t idx = 0; idx < ndim; ++idx) {
    const auto lhs_dim = idx < lhs_ndim ? lhs[lhs_ndim - 1 - idx] : 1;
    const auto rhs_dim = idx < rhs_ndim ? rhs[rhs_ndim - 1 - idx] : 1;
    if (lhs_dim == rhs_dim) {
      result[ndim - 1 - idx] = lhs_dim;
    } else if (lhs_dim == 1) {
      result[ndim - 1 - idx] = rhs_dim;
    } else if (rhs_dim == 1) {
      result[ndim - 1 - idx] = lhs_dim;
    } else {
      return std::nullopt;
    }
  }

  return result;
}

[[nodiscard]] bool is_scalar(const NativeArrayHandle& handle) { return handle.shape().empty(); }

[[nodiscard]] bool dtype_matches(const NativeArrayHandle& handle, const legate::Type& dtype)
{
  return handle.dtype().code() == dtype.code();
}

[[nodiscard]] std::optional<UnaryDtypePlan> resolve_unary_dtype(
  const UnaryUfuncDescriptor& descriptor, const NativeArrayHandle& input)
{
  const auto input_code = input.dtype().code();
  for (const auto& signature : descriptor.signatures()) {
    if (signature.input_type_codes[0] != input_code) {
      continue;
    }

    auto op_code = descriptor.op_code();
    for (const auto& override : descriptor.dtype_op_code_overrides()) {
      if (override.dtype() == signature.input_dtypes[0]) {
        op_code = override.op_code();
        break;
      }
    }

    return UnaryDtypePlan{primitive_type_for_code(signature.input_type_codes[0]),
                          primitive_type_for_code(signature.output_type_codes[0]),
                          op_code};
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<BinaryDtypePlan> resolve_binary_dtype(
  const BinaryUfuncDescriptor& descriptor,
  const NativeArrayHandle& lhs,
  const NativeArrayHandle& rhs)
{
  const auto lhs_code   = lhs.dtype().code();
  const auto rhs_code   = rhs.dtype().code();
  const auto lhs_scalar = is_scalar(lhs);
  const auto rhs_scalar = is_scalar(rhs);

  auto target_lhs_code = lhs_code;
  auto target_rhs_code = rhs_code;
  if (lhs_code != rhs_code) {
    if (lhs_scalar && !rhs_scalar) {
      target_lhs_code = rhs_code;
    } else if (rhs_scalar && !lhs_scalar) {
      target_rhs_code = lhs_code;
    } else {
      return std::nullopt;
    }
  }

  for (const auto& signature : descriptor.signatures()) {
    if (signature.input_type_codes[0] == target_lhs_code &&
        signature.input_type_codes[1] == target_rhs_code) {
      return BinaryDtypePlan{primitive_type_for_code(signature.input_type_codes[0]),
                             primitive_type_for_code(signature.input_type_codes[1]),
                             primitive_type_for_code(signature.output_type_codes[0]),
                             descriptor.op_code()};
    }
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<NativeArrayHandle> prepare_output(
  const std::vector<std::uint64_t>& shape,
  const legate::Type& dtype,
  const std::optional<NativeArrayHandle>& output)
{
  if (!output.has_value()) {
    return NativeArrayHandle::allocate_result(shape, dtype);
  }

  if (!output->writeable() || !same_shape(output->shape(), shape) ||
      !dtype_matches(*output, dtype)) {
    return std::nullopt;
  }

  return *output;
}

}  // namespace

std::optional<NativeArrayHandle> try_unary_elementwise_dispatch(
  std::string_view name,
  const NativeArrayHandle& input,
  const std::optional<NativeArrayHandle>& output)
{
  const auto* descriptor = find_unary_ufunc_descriptor(name);
  if (descriptor == nullptr) {
    return std::nullopt;
  }

  const auto dtype_plan = resolve_unary_dtype(*descriptor, input);
  if (!dtype_plan.has_value()) {
    return std::nullopt;
  }

  auto result = prepare_output(input.shape(), dtype_plan->result_type, output);
  if (!result.has_value()) {
    return std::nullopt;
  }

  const auto actual_input = dtype_matches(input, dtype_plan->input_type)
                              ? input
                              : input.converted_to(dtype_plan->input_type);
  result->launch_unary_op(static_cast<std::int32_t>(dtype_plan->op_code), actual_input);
  return result;
}

std::optional<NativeArrayHandle> try_binary_elementwise_dispatch(
  std::string_view name,
  const NativeArrayHandle& lhs,
  const NativeArrayHandle& rhs,
  const std::optional<NativeArrayHandle>& output)
{
  const auto* descriptor = find_binary_ufunc_descriptor(name);
  if (descriptor == nullptr) {
    return std::nullopt;
  }

  const auto result_shape = broadcast_shapes(lhs.shape(), rhs.shape());
  if (!result_shape.has_value()) {
    return std::nullopt;
  }

  const auto dtype_plan = resolve_binary_dtype(*descriptor, lhs, rhs);
  if (!dtype_plan.has_value()) {
    return std::nullopt;
  }

  auto result = prepare_output(*result_shape, dtype_plan->result_type, output);
  if (!result.has_value()) {
    return std::nullopt;
  }

  const auto actual_lhs =
    dtype_matches(lhs, dtype_plan->lhs_type) ? lhs : lhs.converted_to(dtype_plan->lhs_type);
  const auto actual_rhs =
    dtype_matches(rhs, dtype_plan->rhs_type) ? rhs : rhs.converted_to(dtype_plan->rhs_type);
  result->launch_binary_op(static_cast<std::int32_t>(dtype_plan->op_code), actual_lhs, actual_rhs);
  return result;
}

}  // namespace cupynumeric::ufunc
