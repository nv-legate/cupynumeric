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

#include "cupynumeric/index/zip.h"
#include "cupynumeric/index/zip_template.inl"

namespace cupynumeric {

using namespace legate;

template <int DIM, int N>
struct ZipImplBody<VariantKind::OMP, DIM, N> {
  TaskContext context;
  explicit ZipImplBody(TaskContext context) : context(context) {}

  using VAL = int64_t;

  template <size_t... Is>
  void operator()(const AccessorWO<NDPoint<N>, DIM>& out,
                  const std::vector<AccessorRO<VAL, DIM>>& index_arrays,
                  const NDRect<DIM>& rect,
                  const Pitches<DIM - 1>& pitches,
                  bool dense,
                  bool check_bounds,
                  const int64_t key_dim,
                  const int64_t start_index,
                  const Point& shape,
                  std::index_sequence<Is...>) const
  {
    const size_t volume                = rect.volume();
    std::atomic<bool> is_out_of_bounds = false;
    if (index_arrays.size() == N) {
      if (dense) {
        std::vector<const VAL*> indx_ptrs = {index_arrays[Is].ptr(rect)...};
        auto outptr                       = out.ptr(rect);
#pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < volume; ++idx) {
          NDPoint<N> new_point;
          for (size_t i = 0; i < N; i++) {
            if (check_bounds) {
              auto pair    = compute_idx_omp(indx_ptrs[i][idx], shape[i]);
              new_point[i] = pair.first;
              if (pair.second) {
                is_out_of_bounds = true;
              }
            } else {
              new_point[i] = compute_idx_unchecked(indx_ptrs[i][idx], shape[i]);
            }
          }
          outptr[idx] = new_point;
        }
      } else {
#pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < volume; ++idx) {
          auto p = pitches.unflatten(idx, rect.lo);
          NDPoint<N> new_point;
          for (size_t i = 0; i < N; i++) {
            if (check_bounds) {
              auto pair    = compute_idx_omp(index_arrays[i][p], shape[i]);
              new_point[i] = pair.first;
              if (pair.second) {
                is_out_of_bounds = true;
              }
            } else {
              new_point[i] = compute_idx_unchecked(index_arrays[i][p], shape[i]);
            }
          }
          out[p] = new_point;
        }
      }  // else
    } else {
#ifdef DEBUG_CUPYNUMERIC
      assert(index_arrays.size() < N);
#endif
#pragma omp parallel for schedule(static)
      for (size_t idx = 0; idx < volume; ++idx) {
        auto p = pitches.unflatten(idx, rect.lo);
        NDPoint<N> new_point;
        for (int64_t i = 0; i < start_index; i++) {
          new_point[i] = p[i];
        }
        for (size_t i = 0; i < index_arrays.size(); i++) {
          if (check_bounds) {
            auto pair = compute_idx_omp(index_arrays[i][p], shape[start_index + i]);
            new_point[start_index + i] = pair.first;
            if (pair.second) {
              is_out_of_bounds = true;
            }
          } else {
            new_point[start_index + i] =
              compute_idx_unchecked(index_arrays[i][p], shape[start_index + i]);
          }
        }
        for (size_t i = (start_index + index_arrays.size()); i < N; i++) {
          int64_t j    = key_dim + i - index_arrays.size();
          new_point[i] = p[j];
        }
        out[p] = new_point;
      }
    }
    if (check_bounds and is_out_of_bounds) {
      throw legate::TaskException("index is out of bounds in index array");
    }
  }
};

/*static*/ void ZipTask::omp_variant(TaskContext context)
{
  zip_template<VariantKind::OMP>(context);
}

}  // namespace cupynumeric
