/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2025 NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <legate.h>
#include <cstddef>
#include <string_view>
#include <thrust/transform.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/execution_policy.h>
#include <type_traits>
#include <exception>
#include <string>

namespace {

constexpr auto LIBRARY_NAME = std::string_view{"black_scholes_cpp"};

enum class TaskIDs : std::underlying_type_t<legate::LocalTaskID> {
  GENERATE_RANDOM,
  SQRT,
  LOG,
  ABSOLUTE,
  EXP,
  DIVIDE,
  MULTIPLIES,
  PLUS,
  MINUS
};

class GenerateRandom : public legate::LegateTask<GenerateRandom> {
 public:
  static inline const auto TASK_CONFIG =
    legate::TaskConfig{static_cast<legate::LocalTaskID>(TaskIDs::GENERATE_RANDOM)}
      .with_variant_options(legate::VariantOptions{}.with_elide_device_ctx_sync(true))
      .with_signature(legate::TaskSignature{}.inputs(0).outputs(1).scalars(2));

  static void gpu_variant(legate::TaskContext ctx)
  {
    auto ret         = ctx.output(0).data();
    auto* const data = ret.span_write_accessor<double, 1>().data_handle();
    const auto diff  = ctx.scalar(0).value<double>();
    const auto min   = ctx.scalar(1).value<double>();

    thrust::transform(thrust::cuda::par.on(ctx.get_task_stream()),
                      data,
                      data + ret.domain().get_volume(),
                      data,
                      [=] __device__(double x) { return x * diff + min; });
  }

  [[nodiscard]] static legate::LogicalArray launch(std::size_t N, double min, double max)
  {
    const auto diff = max - min;
    auto&& runtime  = legate::Runtime::get_runtime();

    const auto rands = runtime->create_array(legate::Shape{N}, legate::float64());

    runtime->issue_fill(rands, legate::Scalar{rand()});

    auto task = runtime->create_task(runtime->find_library(LIBRARY_NAME), TASK_CONFIG.task_id());

    task.add_output(rands);
    task.add_scalar_arg(legate::Scalar{diff});
    task.add_scalar_arg(legate::Scalar{min});
    runtime->submit(std::move(task));
    return rands;
  }
};

template <TaskIDs ID, typename F>
class UnaryOp : public legate::LegateTask<UnaryOp<ID, F>> {
 public:
  static inline const auto TASK_CONFIG =
    legate::TaskConfig{static_cast<legate::LocalTaskID>(ID)}
      .with_variant_options(legate::VariantOptions{}.with_elide_device_ctx_sync(true))
      .with_signature(legate::TaskSignature{}.inputs(1).outputs(1));

  static void gpu_variant(legate::TaskContext ctx)
  {
    const auto input = ctx.input(0).data();
    auto output      = ctx.output(0).data();

    const auto* const in_ptr  = input.span_read_accessor<double, 1>().data_handle();
    const auto* const out_ptr = output.span_write_accessor<double, 1>().data_handle();

    thrust::transform(thrust::cuda::par.on(ctx.get_task_stream()),
                      in_ptr,
                      in_ptr + input.domain().get_volume(),
                      out_ptr,
                      F{});
  }

  [[nodiscard]] static legate::LogicalArray launch(const legate::LogicalArray& input)
  {
    auto* const runtime = legate::Runtime::get_runtime();
    auto ret            = runtime->create_array_like(input);
    auto task = runtime->create_task(runtime->find_library(LIBRARY_NAME), TASK_CONFIG.task_id());

    task.add_input(input);
    task.add_output(ret);

    runtime->submit(std::move(task));
    return ret;
  }
};

template <TaskIDs ID, typename F>
class Binop : public legate::LegateTask<Binop<ID, F>> {
 public:
  static inline const auto TASK_CONFIG =
    legate::TaskConfig{static_cast<legate::LocalTaskID>(ID)}
      .with_variant_options(legate::VariantOptions{}.with_elide_device_ctx_sync(true))
      .with_signature(legate::TaskSignature{}.inputs(1, 2).outputs(1).scalars(0, 1));

  static void gpu_variant(legate::TaskContext ctx)
  {
    if (ctx.num_inputs() == 2) {
      const auto input_1 = ctx.input(0).data();
      const auto input_2 = ctx.input(1).data();
      auto output        = ctx.output(0).data();

      const auto* const in_ptr_1 = input_1.span_read_accessor<double, 1>().data_handle();
      const auto* const in_ptr_2 = input_2.span_read_accessor<double, 1>().data_handle();
      const auto* const out_ptr  = output.span_write_accessor<double, 1>().data_handle();

      thrust::transform(thrust::cuda::par.on(ctx.get_task_stream()),
                        in_ptr_1,
                        in_ptr_1 + input_1.domain().get_volume(),
                        in_ptr_2,
                        out_ptr,
                        F{});
    } else {
      const auto input_1 = ctx.scalar(0).value<double>();
      const auto input_2 = ctx.input(0).data();
      auto output        = ctx.output(0).data();

      const auto in_ptr_1        = thrust::make_constant_iterator(input_1);
      const auto* const in_ptr_2 = input_2.span_read_accessor<double, 1>().data_handle();
      const auto* const out_ptr  = output.span_write_accessor<double, 1>().data_handle();

      thrust::transform(thrust::cuda::par.on(ctx.get_task_stream()),
                        in_ptr_1,
                        in_ptr_1, input_2.domain().get_volume()),
                        in_ptr_2,
                        out_ptr,
                        F{});
    }
  }

  [[nodiscard]] static legate::LogicalArray launch(const legate::LogicalArray& input_1,
                                                   const legate::LogicalArray& input_2)
  {
    auto* const runtime = legate::Runtime::get_runtime();
    auto ret            = runtime->create_array_like(input_1);
    auto task = runtime->create_task(runtime->find_library(LIBRARY_NAME), TASK_CONFIG.task_id());

    task.add_input(input_1);
    task.add_input(input_2);
    task.add_output(ret);

    runtime->submit(std::move(task));
    return ret;
  }

  [[nodiscard]] static legate::LogicalArray launch(double input_1,
                                                   const legate::LogicalArray& input_2)
  {
    auto* const runtime = legate::Runtime::get_runtime();
    auto ret            = runtime->create_array_like(input_2);
    auto task = runtime->create_task(runtime->find_library(LIBRARY_NAME), TASK_CONFIG.task_id());

    task.add_scalar_arg(legate::Scalar{input_1});
    task.add_input(input_2);
    task.add_output(ret);

    runtime->submit(std::move(task));
    return ret;
  }
};

template <typename T>
class SqrtFunctor {
 public:
  [[nodiscard]] __host__ __device__ T operator()(const T& v) const noexcept
  {
    using thrust::sqrt;

    return sqrt(v);
  }
};

template <typename T>
class LogFunctor {
 public:
  [[nodiscard]] __host__ __device__ T operator()(const T& v) const noexcept
  {
    using thrust::log;

    return log(v);
  }
};

template <typename T>
class AbsoluteFunctor {
 public:
  [[nodiscard]] __host__ __device__ T operator()(const T& v) const noexcept
  {
    using thrust::abs;

    return abs(v);
  }
};

template <typename T>
class ExpFunctor {
 public:
  [[nodiscard]] __host__ __device__ T operator()(const T& v) const noexcept
  {
    using thrust::exp;

    return exp(v);
  }
};

class Sqrt : public UnaryOp<TaskIDs::SQRT, SqrtFunctor<double>> {};

class Log : public UnaryOp<TaskIDs::LOG, LogFunctor<double>> {};

class Absolute : public UnaryOp<TaskIDs::ABSOLUTE, AbsoluteFunctor<double>> {};

class Exp : public UnaryOp<TaskIDs::EXP, ExpFunctor<double>> {};

class Divides : public Binop<TaskIDs::DIVIDE, thrust::divides<double>> {};

class Multiplies : public Binop<TaskIDs::MULTIPLIES, thrust::multiplies<double>> {};

class Plus : public Binop<TaskIDs::PLUS, thrust::plus<double>> {};

class Minus : public Binop<TaskIDs::MINUS, thrust::minus<double>> {};

[[nodiscard]] legate::LogicalArray operator/(const legate::LogicalArray& lhs,
                                             const legate::LogicalArray& rhs)
{
  return Divides::launch(lhs, rhs);
}

[[nodiscard]] legate::LogicalArray operator/(double lhs, const legate::LogicalArray& rhs)
{
  return Divides::launch(lhs, rhs);
}

[[nodiscard]] legate::LogicalArray operator*(const legate::LogicalArray& lhs,
                                             const legate::LogicalArray& rhs)
{
  return Multiplies::launch(lhs, rhs);
}

[[nodiscard]] legate::LogicalArray operator*(double lhs, const legate::LogicalArray& rhs)
{
  return Multiplies::launch(lhs, rhs);
}

[[nodiscard]] legate::LogicalArray operator*(const legate::LogicalArray& lhs, double rhs)
{
  return Multiplies::launch(rhs, lhs);
}

[[nodiscard]] legate::LogicalArray operator+(const legate::LogicalArray& lhs,
                                             const legate::LogicalArray& rhs)
{
  return Plus::launch(lhs, rhs);
}

[[nodiscard]] legate::LogicalArray operator+(double lhs, const legate::LogicalArray& rhs)
{
  return Plus::launch(lhs, rhs);
}

[[nodiscard]] legate::LogicalArray operator-(const legate::LogicalArray& lhs,
                                             const legate::LogicalArray& rhs)
{
  return Minus::launch(lhs, rhs);
}

[[nodiscard]] legate::LogicalArray operator-(double lhs, const legate::LogicalArray& rhs)
{
  return Minus::launch(lhs, rhs);
}

[[nodiscard]] legate::LogicalArray cnd(const legate::LogicalArray& d)
{
  constexpr auto A1       = 0.31938153;
  constexpr auto A2       = -0.356563782;
  constexpr auto A3       = 1.781477937;
  constexpr auto A4       = -1.821255978;
  constexpr auto A5       = 1.330274429;
  constexpr auto RSQRT2PI = 0.39894228040143267793994605993438;

  const auto K = 1.0 / (1.0 + 0.2316419 * Absolute::launch(d));

  const auto cnd =
    (RSQRT2PI * Exp::launch(-0.5 * d * d) * (K * (A1 + K * (A2 + K * (A3 + K * (A4 + K * A5))))));

  return cnd;
}

void black_scholes(const legate::LogicalArray& S,
                   const legate::LogicalArray& X,
                   const legate::LogicalArray& T,
                   double R,
                   double V)
{
  constexpr auto sqrt = Sqrt::launch;
  constexpr auto log  = Log::launch;
  constexpr auto exp  = Exp::launch;

  const auto sqrt_t      = sqrt(T);
  const auto d1          = log(S / X) + (R + 0.5 * V * V) * T / (V * sqrt_t);
  const auto d2          = d1 - V * sqrt_t;
  const auto cnd_d1      = cnd(d1);
  const auto cnd_d2      = cnd(d2);
  const auto exp_rt      = exp(-R * T);
  const auto call_result = S * cnd_d1 - X * exp_rt * cnd_d2;
  const auto put_result  = X * exp_rt * (1.0 - cnd_d2) - S * (1.0 - cnd_d1);
}

void run(std::size_t N)
{
  auto* runtime = legate::Runtime::get_runtime();
  auto lib      = runtime->create_library(LIBRARY_NAME);

  GenerateRandom::register_variants(lib);
  Sqrt::register_variants(lib);
  Log::register_variants(lib);
  Absolute::register_variants(lib);
  Exp::register_variants(lib);
  Divides::register_variants(lib);
  Multiplies::register_variants(lib);
  Plus::register_variants(lib);
  Minus::register_variants(lib);

  const auto S       = GenerateRandom::launch(N, 5, 30);
  const auto X       = GenerateRandom::launch(N, 1, 100);
  const auto T       = GenerateRandom::launch(N, 0.25, 10);
  constexpr double R = 0.02;
  constexpr double V = 0.3;

  black_scholes(S, X, T, R, V);
}

}  // namespace

int main(int argc, char* argv[])
{
  legate::start();

  if (argc < 2) {
    throw std::runtime_error{std::string{"Usage: "}.append(argv[0]).append(" array_size")};
  }
  char* end           = nullptr;
  const std::size_t N = std::strtoull(argv[1], &end, 10);

  run(N);

  return legate::finish();
}
