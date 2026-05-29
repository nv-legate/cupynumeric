/* Copyright 2024 NVIDIA Corporation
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

#include <legate.h>
#include <legate/timing/timing.h>
#include <cupynumeric.h>
#include <realm/cmdline.h>

#include <cstdint>
#include <cstdio>
#include <tuple>
#include <chrono>
#include <iostream>

#define CUPYNUMERIC_UOP_EXP 17
#define CUPYNUMERIC_UOP_SQRT 45
#define CUPYNUMERIC_UOP_LOG 28
#define CUPYNUMERIC_BINOP_SUBTRACT 35
#define CUPYNUMERIC_BINOP_GT 13

namespace cupynumeric {

[[nodiscard]] NDArray unary_op(std::int32_t op_code,
                               NDArray input,
                               const std::vector<legate::Scalar>& extra_args = {})
{
  auto runtime = CuPyNumericRuntime::get_runtime();
  auto out     = runtime->create_array(input.shape(), input.type());
  out.unary_op(static_cast<int32_t>(op_code), std::move(input), extra_args);
  return out;
}

[[nodiscard]] NDArray exp(const NDArray& x) { return unary_op(CUPYNUMERIC_UOP_EXP, std::move(x)); }

[[nodiscard]] NDArray sqrt(const NDArray& x)
{
  return unary_op(CUPYNUMERIC_UOP_SQRT, std::move(x));
}

[[nodiscard]] NDArray log(const NDArray& x) { return unary_op(CUPYNUMERIC_UOP_LOG, x); }

[[nodiscard]] NDArray binary_op(std::int32_t op_code, NDArray rhs1, NDArray rhs2)
{
  auto out_shape = [&]() {
    if (rhs1.size() > rhs2.size()) {
      return rhs1.shape();
    } else {
      return rhs2.shape();
    }
  }();
  auto runtime = CuPyNumericRuntime::get_runtime();
  auto out     = runtime->create_array(out_shape, rhs1.type());
  out.binary_op(static_cast<int32_t>(op_code), std::move(rhs1), std::move(rhs2));
  return out;
}

[[nodiscard]] NDArray subtract(const NDArray& x, const NDArray& y)
{
  return binary_op(CUPYNUMERIC_BINOP_SUBTRACT, x, y);
}

[[nodiscard]] NDArray gt(const NDArray& x, const NDArray& y)
{
  return binary_op(CUPYNUMERIC_BINOP_GT, x, y);
}

}  // namespace cupynumeric

namespace bs {

[[nodiscard]] cupynumeric::NDArray inverse(const cupynumeric::NDArray& x, const legate::Type& ft)
{
  // Note: not optimizing with scalar storage, but it doesn't matter for fast-path
  return cupynumeric::full({1}, legate::Scalar((float)1.0, ft)) / x;
}

[[nodiscard]] cupynumeric::NDArray oneminusarray(const cupynumeric::NDArray& x,
                                                 const legate::Type& ft)
{
  return cupynumeric::subtract(cupynumeric::full({1}, legate::Scalar((float)1.0, ft)), x);
}

[[nodiscard]] cupynumeric::NDArray gtzero(const cupynumeric::NDArray& x, const legate::Type& ft)
{
  return cupynumeric::gt(x, cupynumeric::full({1}, legate::Scalar((float)0.0, ft)));
}

[[nodiscard]] legate::Scalar negate(const legate::Scalar& x, const legate::Type& ft)
{
  if (ft == legate::float32()) {
    return legate::Scalar(-x.value<float>(), ft);
  } else if (ft == legate::float64()) {
    return legate::Scalar(-x.value<double>(), ft);
  } else {
    throw std::runtime_error("Unsupported type");
  }
}

[[nodiscard]] legate::Scalar square_half_add(const legate::Scalar& V,
                                             const legate::Scalar& R,
                                             const legate::Type& ft)
{
  if (ft == legate::float32()) {
    float v = V.value<float>();
    float r = R.value<float>();
    return legate::Scalar((float)(v * v * 0.5 + r), ft);
  } else if (ft == legate::float64()) {
    double v = V.value<double>();
    double r = R.value<double>();
    return legate::Scalar((double)(v * v * 0.5 + r), ft);
  } else {
    throw std::runtime_error("Unsupported type");
  }
}

struct Config {
  std::uint64_t N{100};
};

[[nodiscard]] cupynumeric::NDArray generate_random(std::uint64_t N,
                                                   float min,
                                                   float max,
                                                   const legate::Type& ft)
{
  auto diff  = max - min;
  auto rands = cupynumeric::random({N}).as_type(ft);
  rands      = rands * legate::Scalar(diff, ft);
  rands      = rands + legate::Scalar(min, ft);
  return rands;
}

[[nodiscard]] std::tuple<cupynumeric::NDArray,
                         cupynumeric::NDArray,
                         cupynumeric::NDArray,
                         legate::Scalar,
                         legate::Scalar>
initialize(std::uint64_t N, const legate::Type& ft)
{
  auto S = generate_random(N, 5, 30, ft);
  auto X = generate_random(N, 1, 100, ft);
  auto T = generate_random(N, (float)0.25, (float)10, ft);
  auto R = legate::Scalar((float)0.02, ft);
  auto V = legate::Scalar((float)0.3, ft);
  return {S, X, T, R, V};
}

[[nodiscard]] cupynumeric::NDArray cnd(const cupynumeric::NDArray& d, const legate::Type& ft)
{
  auto A1       = legate::Scalar((float)0.31938153, ft);
  auto A2       = legate::Scalar((float)-0.356563782, ft);
  auto A3       = legate::Scalar((float)1.781477937, ft);
  auto A4       = legate::Scalar((float)-1.821255978, ft);
  auto A5       = legate::Scalar((float)1.330274429, ft);
  auto RSQRT2PI = legate::Scalar((float)0.39894228040143267793994605993438, ft);

  auto K = inverse(
    cupynumeric::abs(d) * legate::Scalar((float)0.2316419, ft) + legate::Scalar((float)1.0, ft),
    ft);

  // Note: had to perform different ordering of operations to satisfy operator method arguments
  auto cnd = cupynumeric::exp(d * d * legate::Scalar((float)-0.5, ft)) *
             (K * (K * (K * (K * (K * A5 + A4) + A3) + A2) + A1)) * RSQRT2PI;

  return cupynumeric::where(gtzero(d, ft), oneminusarray(cnd, ft), cnd);
}

[[nodiscard]] std::tuple<cupynumeric::NDArray, cupynumeric::NDArray> black_scholes(
  const cupynumeric::NDArray& S,
  const cupynumeric::NDArray& X,
  const cupynumeric::NDArray& T,
  const legate::Scalar& R,
  const legate::Scalar& V,
  const legate::Type& ft)
{
  auto sqrt_t      = cupynumeric::sqrt(T);
  auto d1          = cupynumeric::log(S / X) + (T * square_half_add(V, R, ft)) / (sqrt_t * V);
  auto d2          = subtract(d1, sqrt_t * V);
  auto cnd_d1      = cnd(d1, ft);
  auto cnd_d2      = cnd(d2, ft);
  auto exp_rt      = cupynumeric::exp(T * (negate(R, ft)));
  auto call_result = subtract(S * cnd_d1, X * exp_rt * cnd_d2);
  auto put_result =
    subtract(X * exp_rt * (oneminusarray(cnd_d2, ft)), S * (oneminusarray(cnd_d1, ft)));
  return {exp_rt, exp_rt};
}

void run_black_scholes(const Config& config)
{
  const auto ft        = legate::float32();
  const auto N         = config.N;
  auto start_total     = std::chrono::high_resolution_clock::now();
  auto start_init      = std::chrono::high_resolution_clock::now();
  auto [S, X, T, R, V] = initialize(config.N * 1000, ft);
  auto stop_init       = std::chrono::high_resolution_clock::now();
  auto duration_init =
    std::chrono::duration_cast<std::chrono::microseconds>(stop_init - start_init).count();
  std::cout << "\tInit time: " << duration_init << " microseconds" << std::endl;
  auto start_bs = std::chrono::high_resolution_clock::now();
  auto _        = black_scholes(S, X, T, R, V, ft);
  auto stop_bs  = std::chrono::high_resolution_clock::now();
  auto duration_bs =
    std::chrono::duration_cast<std::chrono::microseconds>(stop_bs - start_bs).count();
  std::cout << "\tBlack-scholes time: " << duration_bs << " microseconds" << std::endl;
  auto stop_total = std::chrono::high_resolution_clock::now();
  auto duration_total =
    std::chrono::duration_cast<std::chrono::microseconds>(stop_total - start_total).count();
  std::cout << "Total time: " << duration_total << " microseconds" << std::endl;
  return;
}

}  // namespace bs

int main(int argc, char** argv)
{
  legate::start();

  cupynumeric::initialize(argc, argv);

  bs::Config config{};

  Realm::CommandLineParser cp;
  cp.add_option_int("--num", config.N).parse_command_line(argc, argv);

  auto total_time = 0;
  int num_runs    = 10;

  for (int i = 0; i < num_runs; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    bs::run_black_scholes(config);
    auto stop     = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
    if (i > 0) {
      total_time += duration;
    }
  }

  std::cout << "Average time: " << total_time / (num_runs - 1) << " microseconds" << std::endl;

  return legate::finish();
}
