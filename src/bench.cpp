// Benchmark how the multi-threaded quantized GEMV scales with thread count, for a cache-resident
// matrix and a memory-resident one. Each timed run spawns T worker threads once, each doing many
// repetitions of its row slice (so thread-creation overhead is amortized), and reports aggregate
// GFLOP/s. From that and the weight bytes it also reports the implied memory bandwidth, to place the
// operation against the machine's bandwidth ceiling. Output is JSONL on stdout.
#include "gemv_mt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

namespace {

std::int64_t now_ns() {
    struct timespec t;
#if defined(CLOCK_MONOTONIC_RAW)
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);
#endif
    return static_cast<std::int64_t>(t.tv_sec) * 1000000000LL + t.tv_nsec;
}

std::string arg_value(int argc, char** argv, const char* key, const std::string& dflt) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) {
            return std::string(argv[i + 1]);
        }
    }
    return dflt;
}

struct Case {
    int m;
    const char* label;
    int rep;
};

// K fixed; a small M fits in cache, a large M does not (weights ~ M*K*0.5625 bytes)
constexpr int K = 1536;
const Case kCases[] = {{8960, "cache-resident", 800}, {90000, "memory-resident", 60}};

}  // namespace

int main(int argc, char** argv) {
    const int runs = std::atoi(arg_value(argc, argv, "--runs", "8").c_str());
    const int warmup = std::atoi(arg_value(argc, argv, "--warmup", "2").c_str());
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int threads_list[] = {1, 2, 4, 6, 8, hw};
    volatile float sink = 0.0f;

    for (const Case& c : kCases) {
        const int m = c.m;
        const int nb = K / fg::QK;
        std::vector<fg::BlockQ40> w(static_cast<std::size_t>(m) * nb);
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i].d = 0x3400;
            for (int j = 0; j < 16; ++j) {
                w[i].qs[j] = static_cast<std::uint8_t>((i * 7 + j * 13) & 0xff);
            }
        }
        std::vector<float> x(static_cast<std::size_t>(K)), y(static_cast<std::size_t>(m));
        for (int i = 0; i < K; ++i) {
            x[static_cast<std::size_t>(i)] = std::sin(static_cast<float>(i) * 0.01f);
        }
        const double flop = 2.0 * m * K;
        const double wbytes = static_cast<double>(m) * K * 0.5625;  // Q4_0 stored bytes

        for (int nt : threads_list) {
            for (int run = 0; run < runs + warmup; ++run) {
                const bool warm = run < warmup;
                // spawn nt threads once; each does c.rep reps of its row slice
                const int chunk = (m + nt - 1) / nt;
                const std::int64_t t0 = now_ns();
                std::vector<std::thread> pool;
                pool.reserve(static_cast<std::size_t>(nt));
                for (int t = 0; t < nt; ++t) {
                    const int lo = t * chunk;
                    const int hi = std::min(m, lo + chunk);
                    pool.emplace_back([=, &w, &x, &y]() {
                        for (int it = 0; it < c.rep; ++it) {
                            for (int r = lo; r < hi; ++r) {
                                y[static_cast<std::size_t>(r)] = fg::gemv_row_fused(
                                    w.data() + static_cast<std::int64_t>(r) * nb, nb, x.data());
                            }
                        }
                    });
                }
                for (std::thread& th : pool) {
                    th.join();
                }
                const std::int64_t dt = now_ns() - t0;
                sink += y[0];
                if (!warm) {
                    const double gflops = flop * c.rep / (static_cast<double>(dt) / 1e9) / 1e9;
                    const double gbps = wbytes * c.rep / (static_cast<double>(dt) / 1e9) / 1e9;
                    std::printf("{\"case\":\"%s\",\"m\":%d,\"threads\":%d,\"run\":%d,\"gflops\":%.2f,"
                                "\"gbps\":%.2f}\n",
                                c.label, m, nt, run - warmup, gflops, gbps);
                }
            }
        }
    }
    return static_cast<int>(sink) & 0;
}
