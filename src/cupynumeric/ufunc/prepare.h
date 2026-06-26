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

#include <utility>
#include <vector>

#include "legate.h"

#include "cupynumeric/ufunc/descriptor.h"

namespace cupynumeric::ufunc {

struct UnaryDtypePlan {
  UnaryDtypePlan(legate::Type input_type, legate::Type result_type, UnaryOpCode op_code)
    : input_type{std::move(input_type)}, result_type{std::move(result_type)}, op_code{op_code}
  {
  }

  legate::Type input_type;
  legate::Type result_type;
  UnaryOpCode op_code;
};

struct BinaryDtypePlan {
  BinaryDtypePlan(legate::Type lhs_type,
                  legate::Type rhs_type,
                  legate::Type result_type,
                  BinaryOpCode op_code)
    : lhs_type{std::move(lhs_type)},
      rhs_type{std::move(rhs_type)},
      result_type{std::move(result_type)},
      op_code{op_code}
  {
  }

  legate::Type lhs_type;
  legate::Type rhs_type;
  legate::Type result_type;
  BinaryOpCode op_code;
};

struct MultioutUnaryDtypePlan {
  MultioutUnaryDtypePlan(legate::Type input_type,
                         std::vector<legate::Type> result_types,
                         UnaryOpCode op_code)
    : input_type{std::move(input_type)}, result_types{std::move(result_types)}, op_code{op_code}
  {
  }

  legate::Type input_type;
  std::vector<legate::Type> result_types;
  UnaryOpCode op_code;
};

struct ReductionDtypePlan {
  ReductionDtypePlan(legate::Type numpy_accumulator_type,
                     legate::Type task_accumulator_type,
                     legate::Type output_type,
                     UnaryRedCode reduction_op_code)
    : numpy_accumulator_type{std::move(numpy_accumulator_type)},
      task_accumulator_type{std::move(task_accumulator_type)},
      output_type{std::move(output_type)},
      reduction_op_code{reduction_op_code}
  {
  }

  legate::Type numpy_accumulator_type;
  legate::Type task_accumulator_type;
  legate::Type output_type;
  UnaryRedCode reduction_op_code;
};

}  // namespace cupynumeric::ufunc
