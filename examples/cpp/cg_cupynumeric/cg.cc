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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

namespace cg {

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

struct Config {
  std::uint64_t benchmark{10};
  std::uint64_t N{10};
  bool corners{false};
  std::int64_t conv_iters{25};
  // When non-positive, default the iteration bound to the system size n.
  std::int64_t max_iters{0};
  // Realm's command-line parser has no double option, so this is parsed as a string and
  // converted with std::stod.
  std::string threshold{"1e-10"};
  std::uint64_t precision{64};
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

// Read a single value to the host. cupynumeric::dot of two vectors produces a 0-dim array, so it is
// reshaped to a 1-element array before mapping a read accessor. This is a blocking inline mapping.
[[nodiscard]] double to_host_scalar(cupynumeric::NDArray a, const legate::Type& ft)
{
  auto r = cupynumeric::reshape(a, {1});
  if (ft == legate::float64()) {
    return static_cast<double>(r.get_read_accessor<double, 1>()[0]);
  } else if (ft == legate::float32()) {
    return static_cast<double>(r.get_read_accessor<float, 1>()[0]);
  } else {
    throw std::runtime_error("Unsupported type");
  }
}

// Port of generate_2D() in cg.py: builds the dense (N^2 x N^2) 2-D adjacency system matrix A and a
// random right-hand side b. Note that cupynumeric's RNG cannot reproduce numpy's default_rng, so
// values differ but the structure matches.
[[nodiscard]] std::tuple<cupynumeric::NDArray, cupynumeric::NDArray> generate_2D(
  std::uint64_t N, bool corners, const legate::Type& ft)
{
  const std::uint64_t n = N * N;

  auto A = cupynumeric::zeros({n, n}, ft);
  A      = A + cupynumeric::eye(static_cast<std::int32_t>(n), std::nullopt, 0, ft) *
            sc(corners ? 8.0 : 4.0, ft);

  // These are the same for both cases.
  auto off_one = cupynumeric::full({n - 1}, sc(-1.0, ft));
  A            = A + cupynumeric::diag(off_one, 1);
  A            = A + cupynumeric::diag(off_one, -1);

  auto off_N = cupynumeric::full({N * (N - 1)}, sc(-1.0, ft));
  A          = A + cupynumeric::diag(off_N, static_cast<std::int32_t>(N));
  A          = A + cupynumeric::diag(off_N, -static_cast<std::int32_t>(N));

  // If we have corners then we have four more cases.
  if (corners) {
    auto off_N_plus  = cupynumeric::full({N * (N - 1) - 1}, sc(-1.0, ft));
    A                = A + cupynumeric::diag(off_N_plus, static_cast<std::int32_t>(N + 1));
    A                = A + cupynumeric::diag(off_N_plus, -static_cast<std::int32_t>(N + 1));
    auto off_N_minus = cupynumeric::full({N * (N - 1) + 1}, sc(-1.0, ft));
    A                = A + cupynumeric::diag(off_N_minus, static_cast<std::int32_t>(N - 1));
    A                = A + cupynumeric::diag(off_N_minus, -static_cast<std::int32_t>(N - 1));
  }

  auto b = cupynumeric::random({n}).as_type(ft);
  return {A, b};
}

// Port of run_cg() in cg.py for the unpreconditioned case. Data generation and the initial CG setup
// are performed outside the timed region (cg.py restarts its timer at i == 0); only the iteration
// loop is measured. Returns the elapsed time in milliseconds and writes the iteration count into
// `num_iters_out`.
[[nodiscard]] double run_cg(const Config& config, std::int64_t& num_iters_out)
{
  const auto ft = get_type(config);

  auto [A, b] = generate_2D(config.N, config.corners, ft);

  const std::uint64_t n = A.shape()[1];

  auto x     = cupynumeric::zeros({n}, ft);
  auto r     = b - cupynumeric::dot(A, x);
  auto p     = r;
  auto rsold = cupynumeric::dot(r, r);

  // Should always converge in fewer iterations than this.
  const std::int64_t max_iters =
    config.max_iters > 0 ? std::min<std::int64_t>(config.max_iters, static_cast<std::int64_t>(n))
                         : static_cast<std::int64_t>(n);
  const std::int64_t check_every = std::max<std::int64_t>(1, config.conv_iters);
  const double threshold         = std::stod(config.threshold);

  CuPyNumericTimer timer{};
  timer.start();
  std::int64_t converged = -1;
  for (std::int64_t i = 0; i < max_iters; ++i) {
    auto Ap    = cupynumeric::dot(A, p);
    auto alpha = rsold / cupynumeric::dot(p, Ap);
    x          = x + alpha * p;
    r          = r - alpha * Ap;
    auto rsnew = cupynumeric::dot(r, r);

    // We only do the convergence test every conv_iters or on the last iteration.
    if (i % check_every == 0 || i == max_iters - 1) {
      if (to_host_scalar(cupynumeric::sqrt(rsnew), ft) < threshold) {
        converged = i;
        break;
      }
    }

    auto beta = rsnew / rsold;
    p         = r + beta * p;
    rsold     = rsnew;
  }
  const double elapsed = timer.stop();

  num_iters_out = converged < 0 ? max_iters : converged + 1;
  if (converged < 0) {
    std::cout << "Convergence FAILURE!" << std::endl;
  } else {
    std::cout << "Converged in " << num_iters_out << " iterations" << std::endl;
  }
  return elapsed;
}

}  // namespace cg

int main(int argc, char** argv)
{
  legate::start();

  cupynumeric::initialize(argc, argv);

  cg::Config config{};

  Realm::CommandLineParser cp;
  cp.add_option_int("--benchmark", config.benchmark)
    .add_option_int("--num", config.N)
    .add_option_bool("--corners", config.corners)
    .add_option_int("--iters", config.conv_iters)
    .add_option_int("--max", config.max_iters)
    .add_option_string("--threshold", config.threshold)
    .add_option_int("--precision", config.precision)
    .parse_command_line(argc, argv);

  if (config.N <= 0) {
    throw std::invalid_argument("--num must be strictly positive");
  }

  double total_time      = 0.0;
  int num_runs           = config.benchmark;
  std::int64_t num_iters = 0;

  auto warmup = cg::run_cg(config, num_iters);
  std::cout << "Warmup time: " << warmup << " ms" << std::endl;

  for (int i = 0; i < num_runs; ++i) {
    auto duration = cg::run_cg(config, num_iters);
    total_time += duration;

    std::cout << "Run " << i + 1 << " time: " << duration << " ms (" << num_iters << " iters)"
              << std::endl;
  }

  if (num_runs > 1) {
    std::cout << "Average time: " << total_time / num_runs << " ms" << std::endl;
  }

  return legate::finish();
}
