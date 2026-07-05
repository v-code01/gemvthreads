// Multi-threaded quantized matrix-vector product: split the M output rows across worker threads,
// each running the fused Q4_0 dot on its slice. This is how a CPU serves a decode matmul across
// cores. Whether it scales with cores depends on whether the kernel is compute-bound (dequant + FMA
// per core) or memory-bandwidth-bound (streaming the weights) - the point of the study.
#pragma once
#include <algorithm>
#include <thread>
#include <vector>

#include "kernels.hpp"

namespace gt {

// Run the full GEMV y = W x once, across nthreads worker threads (row-partitioned).
inline void gemv_threaded(const fg::BlockQ40* w, int m, int n_blocks, const float* x, float* y,
                          int nthreads) {
    if (nthreads <= 1) {
        for (int r = 0; r < m; ++r) {
            y[r] = fg::gemv_row_fused(w + static_cast<std::int64_t>(r) * n_blocks, n_blocks, x);
        }
        return;
    }
    const int chunk = (m + nthreads - 1) / nthreads;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        const int lo = t * chunk;
        const int hi = std::min(m, lo + chunk);
        pool.emplace_back([=]() {
            for (int r = lo; r < hi; ++r) {
                y[r] = fg::gemv_row_fused(w + static_cast<std::int64_t>(r) * n_blocks, n_blocks, x);
            }
        });
    }
    for (std::thread& th : pool) {
        th.join();
    }
}

}  // namespace gt
