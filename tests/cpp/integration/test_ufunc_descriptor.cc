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

#include <cstddef>
#include <cstdint>
#include <initializer_list>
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
using Code      = legate::Type::Code;

void expect_type_code(char dtype, Code actual)
{
  const auto expected = ufunc::type_code_from_dtype_char(dtype);
  ASSERT_TRUE(expected.has_value());
  EXPECT_EQ(actual, *expected);
}

void expect_unary_signature(const ufunc::UfuncSignature& signature,
                            char input_dtype,
                            std::initializer_list<char> output_dtypes)
{
  ASSERT_TRUE(signature.valid);
  EXPECT_EQ(signature.nin, 1);
  EXPECT_EQ(signature.nout, static_cast<std::int32_t>(output_dtypes.size()));
  EXPECT_EQ(signature.input_dtypes[0], input_dtype);
  expect_type_code(input_dtype, signature.input_type_codes[0]);

  std::size_t idx = 0;
  for (auto output_dtype : output_dtypes) {
    EXPECT_EQ(signature.output_dtypes[idx], output_dtype);
    expect_type_code(output_dtype, signature.output_type_codes[idx]);
    ++idx;
  }
}

void expect_binary_signature(const ufunc::UfuncSignature& signature,
                             char lhs_dtype,
                             char rhs_dtype,
                             char output_dtype)
{
  ASSERT_TRUE(signature.valid);
  EXPECT_EQ(signature.nin, 2);
  EXPECT_EQ(signature.nout, 1);
  EXPECT_EQ(signature.input_dtypes[0], lhs_dtype);
  EXPECT_EQ(signature.input_dtypes[1], rhs_dtype);
  EXPECT_EQ(signature.output_dtypes[0], output_dtype);
  expect_type_code(lhs_dtype, signature.input_type_codes[0]);
  expect_type_code(rhs_dtype, signature.input_type_codes[1]);
  expect_type_code(output_dtype, signature.output_type_codes[0]);
}

void expect_unary_signatures(legate::Span<const ufunc::UfuncSignature> signatures,
                             std::string_view dtypes)
{
  ASSERT_EQ(signatures.size(), dtypes.size());
  for (std::size_t idx = 0; idx < dtypes.size(); ++idx) {
    expect_unary_signature(signatures[idx], dtypes[idx], {dtypes[idx]});
  }
}

void expect_binary_signatures(legate::Span<const ufunc::UfuncSignature> signatures,
                              std::string_view dtypes)
{
  ASSERT_EQ(signatures.size(), dtypes.size());
  for (std::size_t idx = 0; idx < dtypes.size(); ++idx) {
    expect_binary_signature(signatures[idx], dtypes[idx], dtypes[idx], dtypes[idx]);
  }
}

void expect_relation_signatures(legate::Span<const ufunc::UfuncSignature> signatures,
                                std::string_view dtypes)
{
  ASSERT_EQ(signatures.size(), dtypes.size());
  for (std::size_t idx = 0; idx < dtypes.size(); ++idx) {
    expect_binary_signature(signatures[idx], dtypes[idx], dtypes[idx], '?');
  }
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
  expect_unary_signature(signature, 'd', {'d'});

  signature = ufunc::parse_unary_signature("d?");
  expect_unary_signature(signature, 'd', {'?'});

  signature = ufunc::parse_unary_signature("ffi");
  expect_unary_signature(signature, 'f', {'f', 'i'});
}

TEST(UfuncSignatureParser, ParsesBinarySignatures)
{
  auto signature = ufunc::parse_binary_signature("i");
  expect_binary_signature(signature, 'i', 'i', 'i');

  signature = ufunc::parse_binary_signature("eie");
  expect_binary_signature(signature, 'e', 'i', 'e');

  signature = ufunc::parse_binary_signature("dd?");
  expect_binary_signature(signature, 'd', 'd', '?');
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
  EXPECT_NE(ufunc::find_unary_ufunc_descriptor("absolute"), nullptr);
  EXPECT_NE(ufunc::find_unary_ufunc_descriptor("negative"), nullptr);
  EXPECT_NE(ufunc::find_unary_ufunc_descriptor("sqrt"), nullptr);
  EXPECT_NE(ufunc::find_unary_ufunc_descriptor("exp"), nullptr);
  EXPECT_NE(ufunc::find_unary_ufunc_descriptor("log"), nullptr);
  EXPECT_NE(ufunc::find_unary_ufunc_descriptor("invert"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("add"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("subtract"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("multiply"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("true_divide"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("greater"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("ldexp"), nullptr);
  EXPECT_NE(ufunc::find_binary_ufunc_descriptor("less"), nullptr);
  EXPECT_NE(ufunc::find_multiout_unary_ufunc_descriptor("modf"), nullptr);
  EXPECT_NE(ufunc::find_multiout_unary_ufunc_descriptor("frexp"), nullptr);
}

TEST(UfuncDescriptorRegistry, FindsDescriptorsByName)
{
  const auto* negative = ufunc::find_unary_ufunc_descriptor("negative");
  ASSERT_NE(negative, nullptr);
  EXPECT_EQ(negative->name(), "negative");
  EXPECT_EQ(negative->nin(), 1);
  EXPECT_EQ(negative->nout(), 1);
  EXPECT_EQ(negative->op_code(), cupynumeric::UnaryOpCode::NEGATIVE);
  EXPECT_EQ(negative->post_resolution_policy(), ufunc::PostResolutionPolicy::NONE);
  expect_unary_signatures(negative->signatures(), "bBhHiIlLqQefdFD");
  EXPECT_EQ(negative->signatures()[0].input_type_codes[0], Code::INT8);
  EXPECT_EQ(negative->signatures()[0].output_type_codes[0], Code::INT8);
  EXPECT_EQ(negative->signatures()[12].input_type_codes[0], Code::FLOAT64);
  EXPECT_EQ(negative->signatures()[12].output_type_codes[0], Code::FLOAT64);

  const auto* add = ufunc::find_binary_ufunc_descriptor("add");
  ASSERT_NE(add, nullptr);
  EXPECT_EQ(add->name(), "add");
  EXPECT_EQ(add->nin(), 2);
  EXPECT_EQ(add->nout(), 1);
  EXPECT_EQ(add->op_code(), cupynumeric::BinaryOpCode::ADD);
  ASSERT_TRUE(add->reduction_op_code().has_value());
  EXPECT_EQ(*add->reduction_op_code(), cupynumeric::UnaryRedCode::SUM);
  EXPECT_EQ(add->dtype_resolver_kind(), ufunc::DtypeResolverKind::COMMON_TYPE);
  expect_binary_signatures(add->signatures(), "?bBhHiIlLqQefdFD");
  EXPECT_EQ(add->signatures()[0].input_type_codes[0], Code::BOOL);
  EXPECT_EQ(add->signatures()[0].input_type_codes[1], Code::BOOL);
  EXPECT_EQ(add->signatures()[0].output_type_codes[0], Code::BOOL);

  const auto* frexp = ufunc::find_multiout_unary_ufunc_descriptor("frexp");
  ASSERT_NE(frexp, nullptr);
  EXPECT_EQ(frexp->name(), "frexp");
  EXPECT_EQ(frexp->nin(), 1);
  EXPECT_EQ(frexp->nout(), 2);
  EXPECT_EQ(frexp->op_code(), cupynumeric::UnaryOpCode::FREXP);
  ASSERT_EQ(frexp->signatures().size(), 3);
  expect_unary_signature(frexp->signatures()[0], 'e', {'e', 'i'});
  expect_unary_signature(frexp->signatures()[1], 'f', {'f', 'i'});
  expect_unary_signature(frexp->signatures()[2], 'd', {'d', 'i'});
  EXPECT_EQ(frexp->signatures()[1].input_type_codes[0], Code::FLOAT32);
  EXPECT_EQ(frexp->signatures()[1].output_type_codes[0], Code::FLOAT32);
  EXPECT_EQ(frexp->signatures()[1].output_type_codes[1], Code::INT32);

  EXPECT_EQ(ufunc::find_unary_ufunc_descriptor("missing"), nullptr);
  EXPECT_EQ(ufunc::find_binary_ufunc_descriptor("missing"), nullptr);
  EXPECT_EQ(ufunc::find_multiout_unary_ufunc_descriptor("missing"), nullptr);
}

TEST(UfuncDescriptorRegistry, StoresSpecializedSignatureMetadata)
{
  const auto* sqrt = ufunc::find_unary_ufunc_descriptor("sqrt");
  ASSERT_NE(sqrt, nullptr);
  EXPECT_EQ(sqrt->op_code(), cupynumeric::UnaryOpCode::SQRT);
  expect_unary_signatures(sqrt->signatures(), "efd");

  const auto* true_divide = ufunc::find_binary_ufunc_descriptor("true_divide");
  ASSERT_NE(true_divide, nullptr);
  EXPECT_EQ(true_divide->op_code(), cupynumeric::BinaryOpCode::DIVIDE);
  EXPECT_FALSE(true_divide->reduction_op_code().has_value());
  expect_binary_signatures(true_divide->signatures(), "efd");

  const auto* invert = ufunc::find_unary_ufunc_descriptor("invert");
  ASSERT_NE(invert, nullptr);
  expect_unary_signatures(invert->signatures(), "?bBhHiIlLqQ");
  ASSERT_EQ(invert->dtype_op_code_overrides().size(), 1);
  EXPECT_EQ(invert->dtype_op_code_overrides()[0].dtype(), '?');
  EXPECT_EQ(invert->dtype_op_code_overrides()[0].op_code(), cupynumeric::UnaryOpCode::LOGICAL_NOT);

  const auto* ldexp = ufunc::find_binary_ufunc_descriptor("ldexp");
  ASSERT_NE(ldexp, nullptr);
  EXPECT_FALSE(ldexp->reduction_op_code().has_value());
  EXPECT_EQ(ldexp->dtype_resolver_kind(), ufunc::DtypeResolverKind::MATCH_SIGNATURE);
  ASSERT_EQ(ldexp->signatures().size(), 3);
  expect_binary_signature(ldexp->signatures()[0], 'e', 'i', 'e');
  expect_binary_signature(ldexp->signatures()[1], 'f', 'i', 'f');
  expect_binary_signature(ldexp->signatures()[2], 'd', 'i', 'd');
  EXPECT_EQ(ldexp->signatures()[0].input_type_codes[0], Code::FLOAT16);
  EXPECT_EQ(ldexp->signatures()[0].input_type_codes[1], Code::INT32);
  EXPECT_EQ(ldexp->signatures()[0].output_type_codes[0], Code::FLOAT16);

  const auto* modf = ufunc::find_multiout_unary_ufunc_descriptor("modf");
  ASSERT_NE(modf, nullptr);
  ASSERT_EQ(modf->signatures().size(), 3);
  expect_unary_signature(modf->signatures()[0], 'e', {'e', 'e'});
  expect_unary_signature(modf->signatures()[1], 'f', {'f', 'f'});
  expect_unary_signature(modf->signatures()[2], 'd', {'d', 'd'});
}

TEST(UfuncDescriptorRegistry, BuildsComparisonSignaturesFromAllTypes)
{
  const auto* greater = ufunc::find_binary_ufunc_descriptor("greater");
  ASSERT_NE(greater, nullptr);
  EXPECT_EQ(greater->op_code(), cupynumeric::BinaryOpCode::GREATER);
  EXPECT_FALSE(greater->reduction_op_code().has_value());
  EXPECT_EQ(greater->dtype_resolver_kind(), ufunc::DtypeResolverKind::COMMON_TYPE);
  EXPECT_EQ(greater->post_resolution_policy(), ufunc::PostResolutionPolicy::COMPARISON);
  expect_relation_signatures(greater->signatures(), "efd");
  EXPECT_EQ(greater->signatures()[2].input_type_codes[0], Code::FLOAT64);
  EXPECT_EQ(greater->signatures()[2].input_type_codes[1], Code::FLOAT64);
  EXPECT_EQ(greater->signatures()[2].output_type_codes[0], Code::BOOL);

  const auto* less = ufunc::find_binary_ufunc_descriptor("less");
  ASSERT_NE(less, nullptr);
  EXPECT_EQ(less->op_code(), cupynumeric::BinaryOpCode::LESS);
  EXPECT_FALSE(less->reduction_op_code().has_value());
  EXPECT_EQ(less->dtype_resolver_kind(), ufunc::DtypeResolverKind::COMMON_TYPE);
  EXPECT_EQ(less->post_resolution_policy(), ufunc::PostResolutionPolicy::COMPARISON);
  expect_relation_signatures(less->signatures(), "?bBhHiIlLqQefdFD");
  EXPECT_EQ(less->signatures()[13].input_type_codes[0], Code::FLOAT64);
  EXPECT_EQ(less->signatures()[13].input_type_codes[1], Code::FLOAT64);
  EXPECT_EQ(less->signatures()[13].output_type_codes[0], Code::BOOL);
}

TEST(UfuncPrepare, BuildsDtypePlans)
{
  auto unary =
    ufunc::UnaryDtypePlan{legate::int32(), legate::int64(), cupynumeric::UnaryOpCode::NEGATIVE};
  EXPECT_EQ(unary.input_type.code(), legate::Type::Code::INT32);
  EXPECT_EQ(unary.result_type.code(), legate::Type::Code::INT64);
  EXPECT_EQ(unary.op_code, cupynumeric::UnaryOpCode::NEGATIVE);

  auto binary = ufunc::BinaryDtypePlan{
    legate::float32(), legate::float32(), legate::float64(), cupynumeric::BinaryOpCode::ADD};
  EXPECT_EQ(binary.lhs_type.code(), legate::Type::Code::FLOAT32);
  EXPECT_EQ(binary.rhs_type.code(), legate::Type::Code::FLOAT32);
  EXPECT_EQ(binary.result_type.code(), legate::Type::Code::FLOAT64);
  EXPECT_EQ(binary.op_code, cupynumeric::BinaryOpCode::ADD);

  auto multiout =
    ufunc::MultioutUnaryDtypePlan{legate::float64(),
                                  std::vector<legate::Type>{legate::float64(), legate::int32()},
                                  cupynumeric::UnaryOpCode::FREXP};
  ASSERT_EQ(multiout.result_types.size(), 2);
  EXPECT_EQ(multiout.input_type.code(), legate::Type::Code::FLOAT64);
  EXPECT_EQ(multiout.result_types[0].code(), legate::Type::Code::FLOAT64);
  EXPECT_EQ(multiout.result_types[1].code(), legate::Type::Code::INT32);
  EXPECT_EQ(multiout.op_code, cupynumeric::UnaryOpCode::FREXP);

  auto reduction = ufunc::ReductionDtypePlan{
    legate::int32(), legate::int64(), legate::int64(), cupynumeric::UnaryRedCode::SUM};
  EXPECT_EQ(reduction.numpy_accumulator_type.code(), legate::Type::Code::INT32);
  EXPECT_EQ(reduction.task_accumulator_type.code(), legate::Type::Code::INT64);
  EXPECT_EQ(reduction.output_type.code(), legate::Type::Code::INT64);
  EXPECT_EQ(reduction.reduction_op_code, cupynumeric::UnaryRedCode::SUM);
}
