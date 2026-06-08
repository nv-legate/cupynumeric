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
#include "cupynumeric/ufunc/descriptor_registry.h"
#include "cupynumeric/ufunc/native_array_handle.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <string>

namespace nb = nanobind;

namespace {

using cupynumeric::ufunc::BinaryUfuncDescriptor;
using cupynumeric::ufunc::DtypeOpCodeOverride;
using cupynumeric::ufunc::DtypeResolverKind;
using cupynumeric::ufunc::MultioutUnaryUfuncDescriptor;
using cupynumeric::ufunc::PostResolutionPolicy;
using cupynumeric::ufunc::UfuncSignature;
using cupynumeric::ufunc::UnaryUfuncDescriptor;

nb::list signatures_to_list(legate::Span<const UfuncSignature> signatures)
{
  nb::list result;
  for (auto signature : signatures) {
    const auto text = cupynumeric::ufunc::signature_text(signature);
    result.append(std::string(text.chars.data(), static_cast<std::size_t>(text.size)));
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

template <typename Descriptor>
nb::object descriptor_or_none(const Descriptor* descriptor)
{
  if (descriptor == nullptr) {
    return nb::none();
  }
  return nb::cast(*descriptor);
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
  module.def("_is_available", []() { return true; });
  module.def("_find_unary_descriptor", [](const std::string& name) {
    return descriptor_or_none(cupynumeric::ufunc::find_unary_ufunc_descriptor(name));
  });
  module.def("_has_unary_descriptor", [](const std::string& name) {
    return cupynumeric::ufunc::find_unary_ufunc_descriptor(name) != nullptr;
  });
  module.def("_find_binary_descriptor", [](const std::string& name) {
    return descriptor_or_none(cupynumeric::ufunc::find_binary_ufunc_descriptor(name));
  });
  module.def("_has_binary_descriptor", [](const std::string& name) {
    return cupynumeric::ufunc::find_binary_ufunc_descriptor(name) != nullptr;
  });
  module.def("_find_multiout_unary_descriptor", [](const std::string& name) {
    return descriptor_or_none(cupynumeric::ufunc::find_multiout_unary_ufunc_descriptor(name));
  });
  module.def("_has_multiout_unary_descriptor", [](const std::string& name) {
    return cupynumeric::ufunc::find_multiout_unary_ufunc_descriptor(name) != nullptr;
  });
  module.def("_from_store_raw_handle",
             &cupynumeric::ufunc::NativeArrayHandle::from_store_raw_handle,
             nb::arg("raw_handle"),
             nb::arg("writeable"));
}
