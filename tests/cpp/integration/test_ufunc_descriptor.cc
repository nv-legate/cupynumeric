/* Copyright 2026 NVIDIA Corporation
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

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <vector>

#include "legate.h"

#include "cupynumeric/binary/binary_op_util.h"
#include "cupynumeric/ufunc/descriptor_registry.h"
#include "cupynumeric/ufunc/prepare.h"
#include "cupynumeric/unary/unary_op_util.h"
#include "cupynumeric/unary/unary_red_util.h"

namespace {

namespace ufunc = cupynumeric::ufunc;

std::vector<std::string> signatures(legate::Span<const std::string_view> signatures)
{
  std::vector<std::string> result;
  result.reserve(signatures.size());
  for (auto signature : signatures) {
    result.emplace_back(signature);
  }
  return result;
}

}  // namespace

TEST(UfuncDescriptorRegistry, FindsRegisteredDescriptorsByName)
{
  EXPECT_NE(ufunc::find_unary_ufunc_descriptor("negative"), nullptr);
  EXPECT_NE(ufunc::find_unary_ufunc_descriptor("invert"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("add"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("ldexp"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("less"), nullptr);
  EXPECT_NE(ufunc::find_multiout_unary_ufunc_descriptor("modf"), nullptr);
  EXPECT_NE(ufunc::find_multiout_unary_ufunc_descriptor("frexp"), nullptr);
}

TEST(UfuncDescriptorRegistry, FindsDescriptorsByName)
{
  const auto* negative = ufunc::find_unary_ufunc_descriptor("negative");
  ASSERT_NE(negative, nullptr);
  EXPECT_EQ(negative->name, "negative");
  EXPECT_EQ(negative->nin(), 1);
  EXPECT_EQ(negative->nout(), 1);
  EXPECT_EQ(negative->op_code, cupynumeric::UnaryOpCode::NEGATIVE);
  EXPECT_EQ(negative->post_resolution_policy, ufunc::PostResolutionPolicy::NONE);
  EXPECT_EQ(signatures(negative->signatures),
            (std::vector<std::string>{
              "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "e", "f", "d", "F", "D"}));

  const auto* add = ufunc::find_binary_ufunc_descriptor("add");
  ASSERT_NE(add, nullptr);
  EXPECT_EQ(add->name, "add");
  EXPECT_EQ(add->nin(), 2);
  EXPECT_EQ(add->nout(), 1);
  EXPECT_EQ(add->op_code, cupynumeric::BinaryOpCode::ADD);
  ASSERT_TRUE(add->reduction_op_code.has_value());
  EXPECT_EQ(*add->reduction_op_code, cupynumeric::UnaryRedCode::SUM);
  EXPECT_EQ(add->dtype_resolver_kind, ufunc::DtypeResolverKind::COMMON_TYPE);
  EXPECT_EQ(signatures(add->signatures),
            (std::vector<std::string>{
              "?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "e", "f", "d", "F", "D"}));

  const auto* frexp = ufunc::find_multiout_unary_ufunc_descriptor("frexp");
  ASSERT_NE(frexp, nullptr);
  EXPECT_EQ(frexp->name, "frexp");
  EXPECT_EQ(frexp->nin(), 1);
  EXPECT_EQ(frexp->nout, 2);
  EXPECT_EQ(frexp->op_code, cupynumeric::UnaryOpCode::FREXP);
  EXPECT_EQ(signatures(frexp->signatures), (std::vector<std::string>{"eei", "ffi", "ddi"}));

  EXPECT_EQ(ufunc::find_unary_ufunc_descriptor("missing"), nullptr);
  EXPECT_EQ(ufunc::find_binary_ufunc_descriptor("missing"), nullptr);
  EXPECT_EQ(ufunc::find_multiout_unary_ufunc_descriptor("missing"), nullptr);
}

TEST(UfuncDescriptorRegistry, StoresSpecializedSignatureMetadata)
{
  const auto* invert = ufunc::find_unary_ufunc_descriptor("invert");
  ASSERT_NE(invert, nullptr);
  EXPECT_EQ(signatures(invert->signatures),
            (std::vector<std::string>{"?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"}));
  ASSERT_EQ(invert->dtype_op_code_overrides.size(), 1);
  EXPECT_EQ(invert->dtype_op_code_overrides[0].dtype, '?');
  EXPECT_EQ(invert->dtype_op_code_overrides[0].op_code, cupynumeric::UnaryOpCode::LOGICAL_NOT);

  const auto* ldexp = ufunc::find_binary_ufunc_descriptor("ldexp");
  ASSERT_NE(ldexp, nullptr);
  EXPECT_FALSE(ldexp->reduction_op_code.has_value());
  EXPECT_EQ(ldexp->dtype_resolver_kind, ufunc::DtypeResolverKind::MATCH_SIGNATURE);
  EXPECT_EQ(signatures(ldexp->signatures), (std::vector<std::string>{"eie", "fif", "did"}));

  const auto* modf = ufunc::find_multiout_unary_ufunc_descriptor("modf");
  ASSERT_NE(modf, nullptr);
  EXPECT_EQ(signatures(modf->signatures), (std::vector<std::string>{"eee", "fff", "ddd"}));
}

TEST(UfuncDescriptorRegistry, BuildsComparisonSignaturesFromAllTypes)
{
  const auto* less = ufunc::find_binary_ufunc_descriptor("less");
  ASSERT_NE(less, nullptr);
  EXPECT_EQ(less->op_code, cupynumeric::BinaryOpCode::LESS);
  EXPECT_FALSE(less->reduction_op_code.has_value());
  EXPECT_EQ(less->dtype_resolver_kind, ufunc::DtypeResolverKind::COMMON_TYPE);
  EXPECT_EQ(less->post_resolution_policy, ufunc::PostResolutionPolicy::COMPARISON);
  EXPECT_EQ(signatures(less->signatures),
            (std::vector<std::string>{"???",
                                      "bb?",
                                      "BB?",
                                      "hh?",
                                      "HH?",
                                      "ii?",
                                      "II?",
                                      "ll?",
                                      "LL?",
                                      "qq?",
                                      "QQ?",
                                      "ee?",
                                      "ff?",
                                      "dd?",
                                      "FF?",
                                      "DD?"}));
}

TEST(UfuncPrepare, BuildsDtypePlans)
{
  auto unary = ufunc::make_unary_dtype_plan(
    legate::int32(), legate::int64(), cupynumeric::UnaryOpCode::NEGATIVE);
  EXPECT_EQ(unary.input_type.code(), legate::Type::Code::INT32);
  EXPECT_EQ(unary.result_type.code(), legate::Type::Code::INT64);
  EXPECT_EQ(unary.op_code, cupynumeric::UnaryOpCode::NEGATIVE);

  auto binary = ufunc::make_binary_dtype_plan(
    legate::float32(), legate::float32(), legate::float64(), cupynumeric::BinaryOpCode::ADD);
  EXPECT_EQ(binary.lhs_type.code(), legate::Type::Code::FLOAT32);
  EXPECT_EQ(binary.rhs_type.code(), legate::Type::Code::FLOAT32);
  EXPECT_EQ(binary.result_type.code(), legate::Type::Code::FLOAT64);
  EXPECT_EQ(binary.op_code, cupynumeric::BinaryOpCode::ADD);

  auto multiout = ufunc::make_multiout_unary_dtype_plan(
    legate::float64(), {legate::float64(), legate::int32()}, cupynumeric::UnaryOpCode::FREXP);
  ASSERT_EQ(multiout.result_types.size(), 2);
  EXPECT_EQ(multiout.input_type.code(), legate::Type::Code::FLOAT64);
  EXPECT_EQ(multiout.result_types[0].code(), legate::Type::Code::FLOAT64);
  EXPECT_EQ(multiout.result_types[1].code(), legate::Type::Code::INT32);
  EXPECT_EQ(multiout.op_code, cupynumeric::UnaryOpCode::FREXP);

  auto reduction = ufunc::make_reduction_dtype_plan(
    legate::int32(), legate::int64(), legate::int64(), cupynumeric::UnaryRedCode::SUM);
  EXPECT_EQ(reduction.numpy_accumulator_type.code(), legate::Type::Code::INT32);
  EXPECT_EQ(reduction.task_accumulator_type.code(), legate::Type::Code::INT64);
  EXPECT_EQ(reduction.output_type.code(), legate::Type::Code::INT64);
  EXPECT_EQ(reduction.reduction_op_code, cupynumeric::UnaryRedCode::SUM);
}
