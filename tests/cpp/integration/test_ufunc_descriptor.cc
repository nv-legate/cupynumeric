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
#include <vector>

#include "legate.h"

#include "cupynumeric/binary/binary_op_util.h"
#include "cupynumeric/ufunc/descriptor_registry.h"
#include "cupynumeric/ufunc/prepare.h"
#include "cupynumeric/unary/unary_op_util.h"
#include "cupynumeric/unary/unary_red_util.h"

namespace {

namespace ufunc = cupynumeric::ufunc;
using Code      = legate::Type::Code;

std::string signature_text_string(const ufunc::UfuncSignature& signature)
{
  const auto text = ufunc::signature_text(signature);
  return std::string(text.chars.data(), static_cast<std::size_t>(text.size));
}

std::vector<std::string> signature_texts(legate::Span<const ufunc::UfuncSignature> signatures)
{
  std::vector<std::string> result;
  result.reserve(signatures.size());
  for (auto signature : signatures) {
    result.emplace_back(signature_text_string(signature));
  }
  return result;
}

}  // namespace

TEST(UfuncSignatureParser, MapsDtypeCharsToTypeCodes)
{
  auto code = ufunc::type_code_from_dtype_char('?');
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, Code::BOOL);

  code = ufunc::type_code_from_dtype_char('i');
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, Code::INT32);

  code = ufunc::type_code_from_dtype_char('l');
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, Code::INT64);

  code = ufunc::type_code_from_dtype_char('Q');
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, Code::UINT64);

  code = ufunc::type_code_from_dtype_char('e');
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, Code::FLOAT16);

  code = ufunc::type_code_from_dtype_char('F');
  ASSERT_TRUE(code.has_value());
  EXPECT_EQ(*code, Code::COMPLEX64);

  EXPECT_FALSE(ufunc::type_code_from_dtype_char('x').has_value());
}

TEST(UfuncSignatureParser, ParsesUnarySignatures)
{
  auto signature = ufunc::parse_unary_signature("d");
  ASSERT_TRUE(signature.valid);
  EXPECT_EQ(signature_text_string(signature), "d");
  EXPECT_EQ(signature.nin, 1);
  EXPECT_EQ(signature.nout, 1);
  EXPECT_EQ(signature.input_dtypes[0], 'd');
  EXPECT_EQ(signature.output_dtypes[0], 'd');
  EXPECT_EQ(signature.input_type_codes[0], Code::FLOAT64);
  EXPECT_EQ(signature.output_type_codes[0], Code::FLOAT64);

  signature = ufunc::parse_unary_signature("d?");
  ASSERT_TRUE(signature.valid);
  EXPECT_EQ(signature.nin, 1);
  EXPECT_EQ(signature.nout, 1);
  EXPECT_EQ(signature.input_type_codes[0], Code::FLOAT64);
  EXPECT_EQ(signature.output_type_codes[0], Code::BOOL);

  signature = ufunc::parse_unary_signature("ffi");
  ASSERT_TRUE(signature.valid);
  EXPECT_EQ(signature.nin, 1);
  EXPECT_EQ(signature.nout, 2);
  EXPECT_EQ(signature.input_type_codes[0], Code::FLOAT32);
  EXPECT_EQ(signature.output_type_codes[0], Code::FLOAT32);
  EXPECT_EQ(signature.output_type_codes[1], Code::INT32);
}

TEST(UfuncSignatureParser, ParsesBinarySignatures)
{
  auto signature = ufunc::parse_binary_signature("i");
  ASSERT_TRUE(signature.valid);
  EXPECT_EQ(signature_text_string(signature), "i");
  EXPECT_EQ(signature.nin, 2);
  EXPECT_EQ(signature.nout, 1);
  EXPECT_EQ(signature.input_type_codes[0], Code::INT32);
  EXPECT_EQ(signature.input_type_codes[1], Code::INT32);
  EXPECT_EQ(signature.output_type_codes[0], Code::INT32);

  signature = ufunc::parse_binary_signature("eie");
  ASSERT_TRUE(signature.valid);
  EXPECT_EQ(signature.nin, 2);
  EXPECT_EQ(signature.nout, 1);
  EXPECT_EQ(signature.input_type_codes[0], Code::FLOAT16);
  EXPECT_EQ(signature.input_type_codes[1], Code::INT32);
  EXPECT_EQ(signature.output_type_codes[0], Code::FLOAT16);

  signature = ufunc::parse_binary_signature("dd?");
  ASSERT_TRUE(signature.valid);
  EXPECT_EQ(signature.input_type_codes[0], Code::FLOAT64);
  EXPECT_EQ(signature.input_type_codes[1], Code::FLOAT64);
  EXPECT_EQ(signature.output_type_codes[0], Code::BOOL);
}

TEST(UfuncSignatureParser, RejectsInvalidSignatures)
{
  EXPECT_FALSE(ufunc::parse_unary_signature("").valid);
  EXPECT_FALSE(ufunc::parse_unary_signature("dddd").valid);
  EXPECT_FALSE(ufunc::parse_unary_signature("x").valid);
  EXPECT_FALSE(ufunc::parse_binary_signature("").valid);
  EXPECT_FALSE(ufunc::parse_binary_signature("dd").valid);
  EXPECT_FALSE(ufunc::parse_binary_signature("dddd").valid);
  EXPECT_FALSE(ufunc::parse_binary_signature("x").valid);
}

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
  EXPECT_EQ(signature_texts(negative->signatures),
            (std::vector<std::string>{
              "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "e", "f", "d", "F", "D"}));
  EXPECT_EQ(negative->signatures[0].input_type_codes[0], Code::INT8);
  EXPECT_EQ(negative->signatures[0].output_type_codes[0], Code::INT8);
  EXPECT_EQ(negative->signatures[12].input_type_codes[0], Code::FLOAT64);
  EXPECT_EQ(negative->signatures[12].output_type_codes[0], Code::FLOAT64);

  const auto* add = ufunc::find_binary_ufunc_descriptor("add");
  ASSERT_NE(add, nullptr);
  EXPECT_EQ(add->name, "add");
  EXPECT_EQ(add->nin(), 2);
  EXPECT_EQ(add->nout(), 1);
  EXPECT_EQ(add->op_code, cupynumeric::BinaryOpCode::ADD);
  ASSERT_TRUE(add->reduction_op_code.has_value());
  EXPECT_EQ(*add->reduction_op_code, cupynumeric::UnaryRedCode::SUM);
  EXPECT_EQ(add->dtype_resolver_kind, ufunc::DtypeResolverKind::COMMON_TYPE);
  EXPECT_EQ(signature_texts(add->signatures),
            (std::vector<std::string>{
              "?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "e", "f", "d", "F", "D"}));
  EXPECT_EQ(add->signatures[0].input_type_codes[0], Code::BOOL);
  EXPECT_EQ(add->signatures[0].input_type_codes[1], Code::BOOL);
  EXPECT_EQ(add->signatures[0].output_type_codes[0], Code::BOOL);

  const auto* frexp = ufunc::find_multiout_unary_ufunc_descriptor("frexp");
  ASSERT_NE(frexp, nullptr);
  EXPECT_EQ(frexp->name, "frexp");
  EXPECT_EQ(frexp->nin(), 1);
  EXPECT_EQ(frexp->nout, 2);
  EXPECT_EQ(frexp->op_code, cupynumeric::UnaryOpCode::FREXP);
  EXPECT_EQ(signature_texts(frexp->signatures), (std::vector<std::string>{"eei", "ffi", "ddi"}));
  EXPECT_EQ(frexp->signatures[1].input_type_codes[0], Code::FLOAT32);
  EXPECT_EQ(frexp->signatures[1].output_type_codes[0], Code::FLOAT32);
  EXPECT_EQ(frexp->signatures[1].output_type_codes[1], Code::INT32);

  EXPECT_EQ(ufunc::find_unary_ufunc_descriptor("missing"), nullptr);
  EXPECT_EQ(ufunc::find_binary_ufunc_descriptor("missing"), nullptr);
  EXPECT_EQ(ufunc::find_multiout_unary_ufunc_descriptor("missing"), nullptr);
}

TEST(UfuncDescriptorRegistry, StoresSpecializedSignatureMetadata)
{
  const auto* invert = ufunc::find_unary_ufunc_descriptor("invert");
  ASSERT_NE(invert, nullptr);
  EXPECT_EQ(signature_texts(invert->signatures),
            (std::vector<std::string>{"?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"}));
  ASSERT_EQ(invert->dtype_op_code_overrides.size(), 1);
  EXPECT_EQ(invert->dtype_op_code_overrides[0].dtype, '?');
  EXPECT_EQ(invert->dtype_op_code_overrides[0].op_code, cupynumeric::UnaryOpCode::LOGICAL_NOT);

  const auto* ldexp = ufunc::find_binary_ufunc_descriptor("ldexp");
  ASSERT_NE(ldexp, nullptr);
  EXPECT_FALSE(ldexp->reduction_op_code.has_value());
  EXPECT_EQ(ldexp->dtype_resolver_kind, ufunc::DtypeResolverKind::MATCH_SIGNATURE);
  EXPECT_EQ(signature_texts(ldexp->signatures), (std::vector<std::string>{"eie", "fif", "did"}));
  EXPECT_EQ(ldexp->signatures[0].input_type_codes[0], Code::FLOAT16);
  EXPECT_EQ(ldexp->signatures[0].input_type_codes[1], Code::INT32);
  EXPECT_EQ(ldexp->signatures[0].output_type_codes[0], Code::FLOAT16);

  const auto* modf = ufunc::find_multiout_unary_ufunc_descriptor("modf");
  ASSERT_NE(modf, nullptr);
  EXPECT_EQ(signature_texts(modf->signatures), (std::vector<std::string>{"eee", "fff", "ddd"}));
}

TEST(UfuncDescriptorRegistry, BuildsComparisonSignaturesFromAllTypes)
{
  const auto* less = ufunc::find_binary_ufunc_descriptor("less");
  ASSERT_NE(less, nullptr);
  EXPECT_EQ(less->op_code, cupynumeric::BinaryOpCode::LESS);
  EXPECT_FALSE(less->reduction_op_code.has_value());
  EXPECT_EQ(less->dtype_resolver_kind, ufunc::DtypeResolverKind::COMMON_TYPE);
  EXPECT_EQ(less->post_resolution_policy, ufunc::PostResolutionPolicy::COMPARISON);
  EXPECT_EQ(signature_texts(less->signatures),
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
  EXPECT_EQ(less->signatures[13].input_type_codes[0], Code::FLOAT64);
  EXPECT_EQ(less->signatures[13].input_type_codes[1], Code::FLOAT64);
  EXPECT_EQ(less->signatures[13].output_type_codes[0], Code::BOOL);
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
