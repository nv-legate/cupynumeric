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

#include "cupynumeric/ufunc/descriptor.h"
#include "cupynumeric/ufunc/native_array_handle.h"
#include "cupynumeric/ufunc/prepare.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstdint>
#include <string>

namespace nb = nanobind;

namespace {

using cupynumeric::BinaryOpCode;
using cupynumeric::UnaryOpCode;
using cupynumeric::UnaryRedCode;
using cupynumeric::ufunc::BinaryDtypePlan;
using cupynumeric::ufunc::BinaryUfuncDescriptor;
using cupynumeric::ufunc::DtypeOpCodeOverride;
using cupynumeric::ufunc::DtypeResolverKind;
using cupynumeric::ufunc::MultioutUnaryDtypePlan;
using cupynumeric::ufunc::MultioutUnaryUfuncDescriptor;
using cupynumeric::ufunc::PostResolutionPolicy;
using cupynumeric::ufunc::ReductionDtypePlan;
using cupynumeric::ufunc::UnaryDtypePlan;
using cupynumeric::ufunc::UnaryUfuncDescriptor;

nb::list signatures_to_list(legate::Span<const std::string_view> signatures)
{
  nb::list result;
  for (auto signature : signatures) {
    result.append(std::string{signature});
  }
  return result;
}

nb::list overrides_to_list(legate::Span<const DtypeOpCodeOverride> overrides)
{
  nb::list result;
  for (const auto& override : overrides) {
    result.append(
      nb::make_tuple(std::string(1, override.dtype), static_cast<std::int32_t>(override.op_code)));
  }
  return result;
}

std::int32_t type_code_to_int(const legate::Type& type)
{
  return static_cast<std::int32_t>(type.code());
}

nb::list type_codes_to_list(const std::vector<legate::Type>& types)
{
  nb::list result;
  for (const auto& type : types) {
    result.append(type_code_to_int(type));
  }
  return result;
}

const char* dtype_resolver_kind_name(DtypeResolverKind kind)
{
  switch (kind) {
    case DtypeResolverKind::COMMON_TYPE: return "common_type";
    case DtypeResolverKind::MATCH_SIGNATURE: return "match_signature";
  }
  return "unknown";
}

const char* post_resolution_policy_name(PostResolutionPolicy policy)
{
  switch (policy) {
    case PostResolutionPolicy::NONE: return "none";
    case PostResolutionPolicy::COMPARISON: return "comparison";
  }
  return "unknown";
}

UnaryUfuncDescriptor make_unary_descriptor_probe()
{
  static constexpr std::array<std::string_view, 2> signatures{"b", "?"};
  static constexpr std::array<DtypeOpCodeOverride, 1> overrides{
    DtypeOpCodeOverride{'?', UnaryOpCode::LOGICAL_NOT}};

  return UnaryUfuncDescriptor{
    "invert",
    UnaryOpCode::INVERT,
    legate::Span<const std::string_view>{signatures.data(), signatures.size()},
    legate::Span<const DtypeOpCodeOverride>{overrides.data(), overrides.size()},
    PostResolutionPolicy::NONE};
}

BinaryUfuncDescriptor make_binary_descriptor_probe()
{
  static constexpr std::array<std::string_view, 1> signatures{"i"};

  return BinaryUfuncDescriptor{
    "add",
    BinaryOpCode::ADD,
    UnaryRedCode::SUM,
    legate::Span<const std::string_view>{signatures.data(), signatures.size()},
    DtypeResolverKind::COMMON_TYPE,
    PostResolutionPolicy::NONE};
}

MultioutUnaryUfuncDescriptor make_multiout_unary_descriptor_probe()
{
  static constexpr std::array<std::string_view, 1> signatures{"fff"};

  return MultioutUnaryUfuncDescriptor{
    "modf",
    UnaryOpCode::MODF,
    2,
    legate::Span<const std::string_view>{signatures.data(), signatures.size()},
    PostResolutionPolicy::NONE};
}

UnaryDtypePlan make_unary_dtype_plan_probe()
{
  return cupynumeric::ufunc::make_unary_dtype_plan(
    legate::int32(), legate::int32(), UnaryOpCode::NEGATIVE);
}

BinaryDtypePlan make_binary_dtype_plan_probe()
{
  return cupynumeric::ufunc::make_binary_dtype_plan(
    legate::float32(), legate::float32(), legate::float32(), BinaryOpCode::ADD);
}

MultioutUnaryDtypePlan make_multiout_unary_dtype_plan_probe()
{
  return cupynumeric::ufunc::make_multiout_unary_dtype_plan(
    legate::float64(), {legate::float64(), legate::float64()}, UnaryOpCode::MODF);
}

ReductionDtypePlan make_reduction_dtype_plan_probe()
{
  return cupynumeric::ufunc::make_reduction_dtype_plan(
    legate::int32(), legate::int64(), legate::int64(), UnaryRedCode::SUM);
}

}  // namespace

NB_MODULE(ufunc, module)
{
  module.doc() = "Private cuPyNumeric native ufunc extension.";
  nb::class_<cupynumeric::ufunc::NativeArrayHandle>(module, "_NativeArrayHandle")
    .def("dim", &cupynumeric::ufunc::NativeArrayHandle::dim)
    .def("shape", &cupynumeric::ufunc::NativeArrayHandle::shape)
    .def("writeable", &cupynumeric::ufunc::NativeArrayHandle::writeable)
    .def("copy_store_to_raw_handle",
         &cupynumeric::ufunc::NativeArrayHandle::copy_store_to_raw_handle);
  nb::class_<UnaryUfuncDescriptor>(module, "_UnaryUfuncDescriptor")
    .def_prop_ro("name", [](const UnaryUfuncDescriptor& desc) { return std::string{desc.name}; })
    .def_prop_ro("nin", &UnaryUfuncDescriptor::nin)
    .def_prop_ro("nout", &UnaryUfuncDescriptor::nout)
    .def_prop_ro(
      "op_code",
      [](const UnaryUfuncDescriptor& desc) { return static_cast<std::int32_t>(desc.op_code); })
    .def_prop_ro(
      "types", [](const UnaryUfuncDescriptor& desc) { return signatures_to_list(desc.signatures); })
    .def_prop_ro("dtype_op_code_overrides",
                 [](const UnaryUfuncDescriptor& desc) {
                   return overrides_to_list(desc.dtype_op_code_overrides);
                 })
    .def_prop_ro("post_resolution_policy", [](const UnaryUfuncDescriptor& desc) {
      return post_resolution_policy_name(desc.post_resolution_policy);
    });
  nb::class_<BinaryUfuncDescriptor>(module, "_BinaryUfuncDescriptor")
    .def_prop_ro("name", [](const BinaryUfuncDescriptor& desc) { return std::string{desc.name}; })
    .def_prop_ro("nin", &BinaryUfuncDescriptor::nin)
    .def_prop_ro("nout", &BinaryUfuncDescriptor::nout)
    .def_prop_ro(
      "op_code",
      [](const BinaryUfuncDescriptor& desc) { return static_cast<std::int32_t>(desc.op_code); })
    .def_prop_ro("reduction_op_code",
                 [](const BinaryUfuncDescriptor& desc) -> nb::object {
                   if (!desc.reduction_op_code.has_value()) {
                     return nb::none();
                   }
                   return nb::int_(static_cast<std::int32_t>(*desc.reduction_op_code));
                 })
    .def_prop_ro(
      "types",
      [](const BinaryUfuncDescriptor& desc) { return signatures_to_list(desc.signatures); })
    .def_prop_ro("dtype_resolver_kind",
                 [](const BinaryUfuncDescriptor& desc) {
                   return dtype_resolver_kind_name(desc.dtype_resolver_kind);
                 })
    .def_prop_ro("post_resolution_policy", [](const BinaryUfuncDescriptor& desc) {
      return post_resolution_policy_name(desc.post_resolution_policy);
    });
  nb::class_<MultioutUnaryUfuncDescriptor>(module, "_MultioutUnaryUfuncDescriptor")
    .def_prop_ro("name",
                 [](const MultioutUnaryUfuncDescriptor& desc) { return std::string{desc.name}; })
    .def_prop_ro("nin", &MultioutUnaryUfuncDescriptor::nin)
    .def_prop_ro("nout", [](const MultioutUnaryUfuncDescriptor& desc) { return desc.nout; })
    .def_prop_ro("op_code",
                 [](const MultioutUnaryUfuncDescriptor& desc) {
                   return static_cast<std::int32_t>(desc.op_code);
                 })
    .def_prop_ro(
      "types",
      [](const MultioutUnaryUfuncDescriptor& desc) { return signatures_to_list(desc.signatures); })
    .def_prop_ro("post_resolution_policy", [](const MultioutUnaryUfuncDescriptor& desc) {
      return post_resolution_policy_name(desc.post_resolution_policy);
    });
  nb::class_<UnaryDtypePlan>(module, "_UnaryDtypePlan")
    .def_prop_ro("input_type_code",
                 [](const UnaryDtypePlan& plan) { return type_code_to_int(plan.input_type); })
    .def_prop_ro("result_type_code",
                 [](const UnaryDtypePlan& plan) { return type_code_to_int(plan.result_type); })
    .def_prop_ro("op_code", [](const UnaryDtypePlan& plan) {
      return static_cast<std::int32_t>(plan.op_code);
    });
  nb::class_<BinaryDtypePlan>(module, "_BinaryDtypePlan")
    .def_prop_ro("lhs_type_code",
                 [](const BinaryDtypePlan& plan) { return type_code_to_int(plan.lhs_type); })
    .def_prop_ro("rhs_type_code",
                 [](const BinaryDtypePlan& plan) { return type_code_to_int(plan.rhs_type); })
    .def_prop_ro("result_type_code",
                 [](const BinaryDtypePlan& plan) { return type_code_to_int(plan.result_type); })
    .def_prop_ro("op_code", [](const BinaryDtypePlan& plan) {
      return static_cast<std::int32_t>(plan.op_code);
    });
  nb::class_<MultioutUnaryDtypePlan>(module, "_MultioutUnaryDtypePlan")
    .def_prop_ro(
      "input_type_code",
      [](const MultioutUnaryDtypePlan& plan) { return type_code_to_int(plan.input_type); })
    .def_prop_ro(
      "result_type_codes",
      [](const MultioutUnaryDtypePlan& plan) { return type_codes_to_list(plan.result_types); })
    .def_prop_ro("op_code", [](const MultioutUnaryDtypePlan& plan) {
      return static_cast<std::int32_t>(plan.op_code);
    });
  nb::class_<ReductionDtypePlan>(module, "_ReductionDtypePlan")
    .def_prop_ro(
      "numpy_accumulator_type_code",
      [](const ReductionDtypePlan& plan) { return type_code_to_int(plan.numpy_accumulator_type); })
    .def_prop_ro(
      "task_accumulator_type_code",
      [](const ReductionDtypePlan& plan) { return type_code_to_int(plan.task_accumulator_type); })
    .def_prop_ro("output_type_code",
                 [](const ReductionDtypePlan& plan) { return type_code_to_int(plan.output_type); })
    .def_prop_ro("reduction_op_code", [](const ReductionDtypePlan& plan) {
      return static_cast<std::int32_t>(plan.reduction_op_code);
    });
  module.def("_is_available", []() { return true; });
  module.def("_native_array_handle_kind", []() { return "NativeArrayHandle"; });
  module.def("_descriptor_type_names", []() {
    return nb::make_tuple(
      "_UnaryUfuncDescriptor", "_BinaryUfuncDescriptor", "_MultioutUnaryUfuncDescriptor");
  });
  module.def("_descriptor_probes", []() {
    return nb::make_tuple(make_unary_descriptor_probe(),
                          make_binary_descriptor_probe(),
                          make_multiout_unary_descriptor_probe());
  });
  module.def("_dtype_plan_type_names", []() {
    return nb::make_tuple(
      "_UnaryDtypePlan", "_BinaryDtypePlan", "_MultioutUnaryDtypePlan", "_ReductionDtypePlan");
  });
  module.def("_dtype_plan_probes", []() {
    return nb::make_tuple(make_unary_dtype_plan_probe(),
                          make_binary_dtype_plan_probe(),
                          make_multiout_unary_dtype_plan_probe(),
                          make_reduction_dtype_plan_probe());
  });
  module.def("_native_array_handle_capabilities", []() {
    return nb::make_tuple("shape",
                          "dtype",
                          "writeability",
                          "store",
                          "result_allocation",
                          "conversion",
                          "task_launch",
                          "ndarray_extraction",
                          "ndarray_wrapping");
  });
  module.def("_from_store_raw_handle",
             &cupynumeric::ufunc::NativeArrayHandle::from_store_raw_handle,
             nb::arg("raw_handle"),
             nb::arg("writeable"));
}
