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
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <chrono>
#include <cstdlib>
#include <string_view>

namespace vadv {

using cupynumeric::open;
using cupynumeric::slice;

// Sample constants (from vadv_legate.py)
constexpr double BET_M = 0.5;
constexpr double BET_P = 0.5;

// DIM_K is used here with --dim so that increasing dim increases problem size without increasing
// tasks as well.
constexpr std::uint64_t DIM_K = 250;

struct Config {
  std::uint64_t benchmark{10};
  std::string size{"S"};
  // When non-zero, use a cubic grid (dim, dim, DIM_K) and ignore --size.
  std::uint64_t dim{0};
  std::uint64_t precision{64};
};

struct Size {
  std::uint64_t I;
  std::uint64_t J;
  std::uint64_t K;
};

class CuPyNumericTimer {
 public:
  void start()
  {
    if (use_chrono_) {
      chrono_start_ = std::chrono::steady_clock::now();
    } else {
      start_time_ = legate::timing::measure_microseconds();
    }
  }

  [[nodiscard]] double stop()
  {
    if (use_chrono_) {
      const auto end_time = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(end_time - chrono_start_).count();
    }
    auto end_time = legate::timing::measure_microseconds();
    return static_cast<double>(end_time.value() - start_time_->value()) / 1000.0;
  }

 private:
  // In eager mode (--inline-task-launch), tasks run synchronously without Legion, so the
  // future-based legate timer cannot be used (it aborts trying to set a future on inline
  // storage). Fall back to a wall-clock timer, which is accurate because execution is synchronous.
  [[nodiscard]] static bool inline_task_launch_enabled()
  {
    const char* config = std::getenv("LEGATE_CONFIG");
    return config != nullptr &&
           std::string_view{config}.find("--inline-task-launch") != std::string_view::npos;
  }

  bool use_chrono_{inline_task_launch_enabled()};
  std::optional<legate::timing::Time> start_time_{};
  std::chrono::steady_clock::time_point chrono_start_{};
};

[[nodiscard]] legate::Type get_type(const Config& config)
{
  if (config.precision == 32) {
    return legate::float32();
  } else if (config.precision == 64) {
    return legate::float64();
  } else {
    throw std::runtime_error("Unsupported precision");
  }
}

// Preset sizes taken from npbench/bench_info/vadv.json.
[[nodiscard]] Size resolve_preset_size(const std::string& name)
{
  if (name == "S") {
    return {60, 60, 40};
  } else if (name == "M") {
    return {112, 112, 80};
  } else if (name == "L") {
    return {180, 180, 160};
  } else if (name == "XL") {
    return {500, 500, 500};
  } else if (name == "paper") {
    return {256, 256, 160};
  } else {
    throw std::runtime_error("Unknown size '" + name + "' (expected S, M, L, XL, or paper)");
  }
}

[[nodiscard]] Size resolve_size(const Config& config)
{
  if (config.dim != 0) {
    return {config.dim, config.dim, DIM_K};
  }
  return resolve_preset_size(config.size);
}

// Build a Scalar whose C++ value type matches the legate Type. legate::Scalar(value, type)
// reinterprets the raw bytes of `value`, so sizeof(value) must equal type.size().
[[nodiscard]] legate::Scalar sc(double value, const legate::Type& ft)
{
  if (ft == legate::float32()) {
    return legate::Scalar(static_cast<float>(value), ft);
  } else if (ft == legate::float64()) {
    return legate::Scalar(static_cast<double>(value), ft);
  } else {
    throw std::runtime_error("Unsupported type");
  }
}

// Mirrors the data generation in npbench/.../vadv/vadv.py initialize(). Note that cupynumeric's
// RNG cannot reproduce numpy's default_rng(42), so values differ but shapes/structure match.
[[nodiscard]] std::tuple<cupynumeric::NDArray,
                         cupynumeric::NDArray,
                         cupynumeric::NDArray,
                         cupynumeric::NDArray,
                         cupynumeric::NDArray>
initialize(std::uint64_t I, std::uint64_t J, std::uint64_t K, const legate::Type& ft)
{
  auto utens_stage = cupynumeric::random({I, J, K}).as_type(ft);
  auto u_stage     = cupynumeric::random({I, J, K}).as_type(ft);
  auto wcon        = cupynumeric::random({I + 1, J, K}).as_type(ft);
  auto u_pos       = cupynumeric::random({I, J, K}).as_type(ft);
  auto utens       = cupynumeric::random({I, J, K}).as_type(ft);
  return {utens_stage, u_stage, wcon, u_pos, utens};
}

// Port of the vadv() kernel in npbench/.../vadv/vadv_legate.py. utens_stage is updated in place.
void vadv(cupynumeric::NDArray utens_stage,
          cupynumeric::NDArray u_stage,
          cupynumeric::NDArray wcon,
          cupynumeric::NDArray u_pos,
          cupynumeric::NDArray utens,
          const legate::Scalar& dtr_stage,
          const legate::Type& ft)
{
  const auto shape     = utens_stage.shape();
  const auto I         = shape[0];
  const auto J         = shape[1];
  const std::int64_t K = static_cast<std::int64_t>(shape[2]);

  const auto bet_m = sc(BET_M, ft);
  const auto bet_p = sc(BET_P, ft);

  // Note: we are avoiding using cupynumeric::zeros here because if we do so, then
  // the array will utilize Legate Fill ops which are then called on each slice.
  // This results in poor performance as each fill on a slice about 10 ms while the vadv computation
  // is on the order of O(10 us).
  auto ccol     = cupynumeric::array({I, J, static_cast<std::uint64_t>(K)}, ft);
  auto dcol     = cupynumeric::array({I, J, static_cast<std::uint64_t>(K)}, ft);
  auto data_col = cupynumeric::array({I, J}, ft);

  const auto zero = sc(0.0, ft);
  ccol.assign(zero);
  dcol.assign(zero);
  data_col.assign(zero);

  // Reciprocal helper: the C++ API only offers NDArray / Scalar, so 1.0 / x is expressed as a
  // single-element ones array divided by x, relying on broadcasting to x's shape.
  const auto one = cupynumeric::full({1}, sc(1.0, ft));
  auto recip     = [&](cupynumeric::NDArray x) { return one / x; };

  // k == 0
  {
    const std::int64_t k = 0;
    auto gcv = (wcon[{slice(1, open), slice(), k + 1}] + wcon[{slice(open, -1), slice(), k + 1}]) *
               sc(0.25, ft);
    auto cs = gcv * bet_m;

    ccol[{slice(), slice(), k}].assign(gcv * bet_p);
    auto bcol = cupynumeric::negative(ccol[{slice(), slice(), k}]) + dtr_stage;

    auto correction_term = cupynumeric::negative(cs) *
                           (u_stage[{slice(), slice(), k + 1}] - u_stage[{slice(), slice(), k}]);
    auto dcol_k = u_pos[{slice(), slice(), k}] * dtr_stage + utens[{slice(), slice(), k}] +
                  utens_stage[{slice(), slice(), k}] + correction_term;
    dcol[{slice(), slice(), k}].assign(dcol_k);

    // Thomas forward
    auto divided = recip(bcol);
    ccol[{slice(), slice(), k}].assign(ccol[{slice(), slice(), k}] * divided);
    dcol[{slice(), slice(), k}].assign(dcol[{slice(), slice(), k}] * divided);
  }

  // k == 1 .. K-2
  for (std::int64_t k = 1; k < K - 1; ++k) {
    auto gav =
      (wcon[{slice(1, open), slice(), k}] + wcon[{slice(open, -1), slice(), k}]) * sc(-0.25, ft);
    auto gcv = (wcon[{slice(1, open), slice(), k + 1}] + wcon[{slice(open, -1), slice(), k + 1}]) *
               sc(0.25, ft);

    auto as_ = gav * bet_m;
    auto cs  = gcv * bet_m;

    auto acol = gav * bet_p;
    ccol[{slice(), slice(), k}].assign(gcv * bet_p);
    auto bcol = cupynumeric::full({1}, dtr_stage) - acol - ccol[{slice(), slice(), k}];

    // update the d column
    auto correction_term =
      cupynumeric::negative(as_) *
        (u_stage[{slice(), slice(), k - 1}] - u_stage[{slice(), slice(), k}]) -
      cs * (u_stage[{slice(), slice(), k + 1}] - u_stage[{slice(), slice(), k}]);
    auto dcol_k = u_pos[{slice(), slice(), k}] * dtr_stage + utens[{slice(), slice(), k}] +
                  utens_stage[{slice(), slice(), k}] + correction_term;
    dcol[{slice(), slice(), k}].assign(dcol_k);

    // Thomas forward
    auto divided = recip(bcol - ccol[{slice(), slice(), k - 1}] * acol);
    ccol[{slice(), slice(), k}].assign(ccol[{slice(), slice(), k}] * divided);
    dcol[{slice(), slice(), k}].assign(
      (dcol[{slice(), slice(), k}] - dcol[{slice(), slice(), k - 1}] * acol) * divided);
  }

  // k == K-1
  {
    const std::int64_t k = K - 1;
    auto gav =
      (wcon[{slice(1, open), slice(), k}] + wcon[{slice(open, -1), slice(), k}]) * sc(-0.25, ft);
    auto as_  = gav * bet_m;
    auto acol = gav * bet_p;
    auto bcol = cupynumeric::full({1}, dtr_stage) - acol;

    // update the d column
    auto correction_term = cupynumeric::negative(as_) *
                           (u_stage[{slice(), slice(), k - 1}] - u_stage[{slice(), slice(), k}]);
    auto dcol_k = u_pos[{slice(), slice(), k}] * dtr_stage + utens[{slice(), slice(), k}] +
                  utens_stage[{slice(), slice(), k}] + correction_term;
    dcol[{slice(), slice(), k}].assign(dcol_k);

    // Thomas forward
    auto divided = recip(bcol - ccol[{slice(), slice(), k - 1}] * acol);
    dcol[{slice(), slice(), k}].assign(
      (dcol[{slice(), slice(), k}] - dcol[{slice(), slice(), k - 1}] * acol) * divided);
  }

  // Thomas backward substitution, k == K-1
  {
    const std::int64_t k = K - 1;
    auto datacol         = dcol[{slice(), slice(), k}];
    data_col.assign(datacol);
    utens_stage[{slice(), slice(), k}].assign((datacol - u_pos[{slice(), slice(), k}]) * dtr_stage);
  }

  // Thomas backward substitution, k == K-2 .. 0
  for (std::int64_t k = K - 2; k >= 0; --k) {
    auto datacol = dcol[{slice(), slice(), k}] - ccol[{slice(), slice(), k}] * data_col;
    data_col.assign(datacol);
    utens_stage[{slice(), slice(), k}].assign((datacol - u_pos[{slice(), slice(), k}]) * dtr_stage);
  }
}

// Runs a single vadv iteration and returns the elapsed time in milliseconds. Data generation is
// performed outside the timed region; only the vadv computation is measured.
[[nodiscard]] double run_vadv(const Config& config)
{
  const auto ft        = get_type(config);
  const auto size      = resolve_size(config);
  const auto dtr_stage = sc(3.0 / 20.0, ft);

  auto [utens_stage, u_stage, wcon, u_pos, utens] = initialize(size.I, size.J, size.K, ft);

  CuPyNumericTimer timer{};
  timer.start();
  vadv(utens_stage, u_stage, wcon, u_pos, utens, dtr_stage, ft);
  return timer.stop();
}

}  // namespace vadv

int main(int argc, char** argv)
{
  legate::start();

  cupynumeric::initialize(argc, argv);

  vadv::Config config{};

  Realm::CommandLineParser cp;
  cp.add_option_int("--benchmark", config.benchmark)
    .add_option_string("--size", config.size)
    .add_option_int("--dim", config.dim)
    .add_option_int("--precision", config.precision)
    .parse_command_line(argc, argv);

  double total_time = 0.0;
  int num_runs      = config.benchmark;

  auto warmup = vadv::run_vadv(config);
  std::cout << "Warmup time: " << warmup << " ms" << std::endl;

  for (int i = 0; i < num_runs; ++i) {
    auto duration = vadv::run_vadv(config);
    total_time += duration;

    std::cout << "Run " << i + 1 << " time: " << duration << " ms" << std::endl;
  }

  if (num_runs > 1) {
    std::cout << "Average time: " << total_time / num_runs << " ms" << std::endl;
  }

  return legate::finish();
}
