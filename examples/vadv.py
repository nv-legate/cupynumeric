# Copyright 2026 NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# CuPyNumeric port of npbench/.../vadv/vadv_legate.py. Mirrors the C++ example in
# examples/cpp/vadv_cupynumeric/vadv.cc and accepts the same CLI flags (--size, --dim,
# --precision) plus the standard _benchmark harness options (--benchmark, --package, etc.).

import argparse

from _benchmark import benchmark_info, format_dtype, parse_with_harness

# Sample constants (from npbench vadv_legate.py).
BET_M = 0.5
BET_P = 0.5

# DIM_K is used with --dim so that increasing dim increases problem size without
# increasing tasks as well.
DIM_K = 250

# Preset sizes taken from npbench/bench_info/vadv.json.
SIZES = {
    "S": (60, 60, 40),
    "M": (112, 112, 80),
    "L": (180, 180, 160),
    "XL": (500, 500, 500),
    "paper": (256, 256, 160),
}


def resolve_preset_size(name):
    if name not in SIZES:
        raise ValueError(
            f"Unknown size '{name}' (expected S, M, L, XL, or paper)"
        )
    return SIZES[name]


def resolve_size(size, dim):
    if dim != 0:
        return (dim, dim, DIM_K)
    return resolve_preset_size(size)


# Mirrors the data generation in npbench/.../vadv/vadv.py initialize(). Note that cupynumeric's RNG
# is not seeded to reproduce numpy's default_rng(42), so values differ but shapes/structure match.
def initialize(np, I, J, K, D):  # noqa: E741
    utens_stage = np.random.random((I, J, K)).astype(D)
    u_stage = np.random.random((I, J, K)).astype(D)
    wcon = np.random.random((I + 1, J, K)).astype(D)
    u_pos = np.random.random((I, J, K)).astype(D)
    utens = np.random.random((I, J, K)).astype(D)
    return utens_stage, u_stage, wcon, u_pos, utens


# Port of the vadv() kernel in npbench/.../vadv/vadv_legate.py. utens_stage is updated in place.
def vadv(np, utens_stage, u_stage, wcon, u_pos, utens, dtr_stage):
    I, J, K = utens_stage.shape[0], utens_stage.shape[1], utens_stage.shape[2]  # noqa: E741
    ccol = np.ndarray((I, J, K), dtype=utens_stage.dtype)
    dcol = np.ndarray((I, J, K), dtype=utens_stage.dtype)
    data_col = np.ndarray((I, J), dtype=utens_stage.dtype)

    for k in range(1):
        gcv = 0.25 * (wcon[1:, :, k + 1] + wcon[:-1, :, k + 1])
        cs = gcv * BET_M

        ccol[:, :, k] = gcv * BET_P
        bcol = dtr_stage - ccol[:, :, k]

        # update the d column
        correction_term = -cs * (u_stage[:, :, k + 1] - u_stage[:, :, k])
        dcol[:, :, k] = (
            dtr_stage * u_pos[:, :, k]
            + utens[:, :, k]
            + utens_stage[:, :, k]
            + correction_term
        )

        # Thomas forward
        divided = 1.0 / bcol
        ccol[:, :, k] = ccol[:, :, k] * divided
        dcol[:, :, k] = dcol[:, :, k] * divided

    for k in range(1, K - 1):
        gav = -0.25 * (wcon[1:, :, k] + wcon[:-1, :, k])
        gcv = 0.25 * (wcon[1:, :, k + 1] + wcon[:-1, :, k + 1])

        as_ = gav * BET_M
        cs = gcv * BET_M

        acol = gav * BET_P
        ccol[:, :, k] = gcv * BET_P
        bcol = dtr_stage - acol - ccol[:, :, k]

        # update the d column
        correction_term = -as_ * (
            u_stage[:, :, k - 1] - u_stage[:, :, k]
        ) - cs * (u_stage[:, :, k + 1] - u_stage[:, :, k])
        dcol[:, :, k] = (
            dtr_stage * u_pos[:, :, k]
            + utens[:, :, k]
            + utens_stage[:, :, k]
            + correction_term
        )

        # Thomas forward
        divided = 1.0 / (bcol - ccol[:, :, k - 1] * acol)
        ccol[:, :, k] = ccol[:, :, k] * divided
        dcol[:, :, k] = (dcol[:, :, k] - (dcol[:, :, k - 1]) * acol) * divided

    for k in range(K - 1, K):
        gav = -0.25 * (wcon[1:, :, k] + wcon[:-1, :, k])
        as_ = gav * BET_M
        acol = gav * BET_P
        bcol = dtr_stage - acol

        # update the d column
        correction_term = -as_ * (u_stage[:, :, k - 1] - u_stage[:, :, k])
        dcol[:, :, k] = (
            dtr_stage * u_pos[:, :, k]
            + utens[:, :, k]
            + utens_stage[:, :, k]
            + correction_term
        )

        # Thomas forward
        divided = 1.0 / (bcol - ccol[:, :, k - 1] * acol)
        dcol[:, :, k] = (dcol[:, :, k] - (dcol[:, :, k - 1]) * acol) * divided

    for k in range(K - 1, K - 2, -1):
        datacol = dcol[:, :, k]
        data_col[:] = datacol
        utens_stage[:, :, k] = dtr_stage * (datacol - u_pos[:, :, k])

    for k in range(K - 2, -1, -1):
        datacol = dcol[:, :, k] - ccol[:, :, k] * data_col[:, :]
        data_col[:] = datacol
        utens_stage[:, :, k] = dtr_stage * (datacol - u_pos[:, :, k])


# Runs a single vadv iteration and returns the elapsed time in milliseconds. Data generation is
# performed outside the timed region; only the vadv computation is measured.
@benchmark_info(
    name="VADV",
    formats={"D": format_dtype},
    input_names={"size": "problem size preset", "dim": "grid dimension"},
)
def run_vadv(np, size, dim, D, *, timer):
    I, J, K = resolve_size(size, dim)  # noqa: E741
    dtr_stage = 3.0 / 20.0

    utens_stage, u_stage, wcon, u_pos, utens = initialize(np, I, J, K, D)

    print(f"Running vadv on grid ({I}, {J}, {K})...")
    timer.start()
    vadv(np, utens_stage, u_stage, wcon, u_pos, utens, dtr_stage)
    total = timer.stop()
    print("Elapsed Time: " + str(total) + " ms")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--size",
        type=str,
        nargs="+",
        default=["S"],
        choices=list(SIZES),
        help="problem size preset (from vadv.json); ignored when --dim is set",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=0,
        help="when non-zero, use a cubic grid (dim, dim, DIM_K) and ignore --size",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=64,
        dest="P",
        help="precision of the computation in bits (32 or 64)",
    )

    args, harness = parse_with_harness(parser)
    np = harness.np

    if args.P == 32:
        dtype = np.float32
    elif args.P == 64:
        dtype = np.float64
    else:
        raise TypeError("Precision must be one of 32 or 64")

    sizes = args.size if args.dim == 0 else ["S"]

    harness.run_timed(
        run_vadv, np, sizes, args.dim, dtype, timer=harness.timer
    )
