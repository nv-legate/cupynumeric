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

#include <legate.h>
#include <legate/timing/timing.h>
#include <cupynumeric.h>
#include <realm/cmdline.h>

#include <cstdint>
#include <cstdio>
#include <tuple>
#include <chrono>
#include <iostream>

namespace black_scholes {

[[nodiscard]] cupynumeric::NDArray zero(const legate::Type& ft)
{
  return cupynumeric::full({1}, legate::Scalar((float)0.0, ft));
}

[[nodiscard]] cupynumeric::NDArray one(const legate::Type& ft)
{
  return cupynumeric::full({1}, legate::Scalar((float)1.0, ft));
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
  std::uint64_t benchmark{10};
  std::uint64_t N{100};
  std::uint64_t precision{32};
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

  auto K = one(ft) / (cupynumeric::abs(d) * legate::Scalar((float)0.2316419, ft) +
                      legate::Scalar((float)1.0, ft));

  // Note: had to perform different ordering of operations to satisfy operator method arguments
  auto cnd = cupynumeric::exp(d * d * legate::Scalar((float)-0.5, ft)) *
             (K * (K * (K * (K * (K * A5 + A4) + A3) + A2) + A1)) * RSQRT2PI;

  return cupynumeric::where(d > zero(ft), one(ft) - cnd, cnd);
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
  auto d2          = d1 - sqrt_t * V;
  auto cnd_d1      = cnd(d1, ft);
  auto cnd_d2      = cnd(d2, ft);
  auto exp_rt      = cupynumeric::exp(T * (negate(R, ft)));
  auto call_result = S * cnd_d1 - X * exp_rt * cnd_d2;
  auto put_result  = X * exp_rt * (one(ft) - cnd_d2) - S * (one(ft) - cnd_d1);
  return {exp_rt, exp_rt};
}

void run_black_scholes(const Config& config)
{
  const auto ft = [&config]() {
    if (config.precision == 16) {
      return legate::float16();
    } else if (config.precision == 32) {
      return legate::float32();
    } else if (config.precision == 64) {
      return legate::float64();
    } else {
      throw std::runtime_error("Unsupported precision");
    }
  }();

  const auto N         = config.N;
  auto start_total     = std::chrono::high_resolution_clock::now();
  auto start_init      = std::chrono::high_resolution_clock::now();
  auto [S, X, T, R, V] = initialize(config.N * 1000, ft);
  auto stop_init       = std::chrono::high_resolution_clock::now();
  auto duration_init =
    std::chrono::duration_cast<std::chrono::microseconds>(stop_init - start_init).count();
  auto start_bs = std::chrono::high_resolution_clock::now();
  auto _        = black_scholes(S, X, T, R, V, ft);
  auto stop_bs  = std::chrono::high_resolution_clock::now();
  auto duration_bs =
    std::chrono::duration_cast<std::chrono::microseconds>(stop_bs - start_bs).count();
  auto stop_total = std::chrono::high_resolution_clock::now();
  auto duration_total =
    std::chrono::duration_cast<std::chrono::microseconds>(stop_total - start_total).count();
  return;
}

}  // namespace black_scholes

int main(int argc, char** argv)
{
  legate::start();

  cupynumeric::initialize(argc, argv);

  black_scholes::Config config{};

  Realm::CommandLineParser cp;
  cp.add_option_int("--benchmark", config.benchmark)
    .add_option_int("--num", config.N)
    .add_option_int("--precision", config.precision)
    .parse_command_line(argc, argv);

  auto total_time = 0;
  int num_runs    = config.benchmark;

  for (int i = 0; i < num_runs; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    black_scholes::run_black_scholes(config);
    auto stop     = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
    if (i > 0) {
      total_time += duration;
    }
  }

  std::cout << "Average time: " << total_time / (num_runs - 1) << " microseconds" << std::endl;

  return legate::finish();
}
