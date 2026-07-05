// Unit tests for the multi-threaded GEMV: the threaded result must equal the single-threaded result
// bit-for-bit (row-partitioning does not change any row's computation), across thread counts and a
// matrix size that does not divide evenly by the thread count (tail rows).
#include "gemv_mt.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

void fill(std::vector<fg::BlockQ40>& w, int seed) {
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i].d = 0x3400;
        for (int j = 0; j < 16; ++j) {
            w[i].qs[j] = static_cast<std::uint8_t>((i * 7 + j * 13 + seed) & 0xff);
        }
    }
}

void test_threaded_equals_single() {
    const int m = 1000;  // not a multiple of the thread counts below
    const int k = 1536;
    const int nb = k / fg::QK;
    std::vector<fg::BlockQ40> w(static_cast<std::size_t>(m) * nb);
    fill(w, 1);
    std::vector<float> x(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
        x[static_cast<std::size_t>(i)] = std::sin(static_cast<float>(i) * 0.01f);
    }
    std::vector<float> y1(static_cast<std::size_t>(m));
    gt::gemv_threaded(w.data(), m, nb, x.data(), y1.data(), 1);
    for (int t : {2, 3, 8}) {
        std::vector<float> yt(static_cast<std::size_t>(m));
        gt::gemv_threaded(w.data(), m, nb, x.data(), yt.data(), t);
        for (int r = 0; r < m; ++r) {
            assert(yt[static_cast<std::size_t>(r)] == y1[static_cast<std::size_t>(r)]);
        }
    }
}

}  // namespace

int main() {
    test_threaded_equals_single();
    std::printf("all threaded-gemv tests passed\n");
    return 0;
}
