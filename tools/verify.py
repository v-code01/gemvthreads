#!/usr/bin/env python3
"""Independent verification of the gemvthreads headline, sharing no code with analyze.py. Re-reads the
raw benchmark, recomputes median GFLOP/s and bandwidth per (case, threads), and asserts: (1) the GEMV
scales near-linearly - at least 4x on 8 threads for both cases; (2) it is compute-bound, not
memory-bound - the implied bandwidth at full threads is well under half the machine's ceiling; (3) the
cache-resident and memory-resident cases scale the same (within tolerance), the decisive evidence that
memory is not the bottleneck. Exit non-zero on mismatch. Run in the gate.
"""
from __future__ import annotations

import json
import sys

PEAK_BW_GBPS = 216.0
CASES = ["cache-resident", "memory-resident"]


def med(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def main() -> int:
    rows = [json.loads(x) for x in open("results/bench.jsonl") if x.strip()]
    threads = sorted({int(r["threads"]) for r in rows})
    tmax = threads[-1]

    def g(case: str, t: int, key: str) -> float:
        return med([float(r[key]) for r in rows if r["case"] == case and r["threads"] == t])

    speedups: dict[str, float] = {}
    ok = True
    for c in CASES:
        sp8 = g(c, 8, "gflops") / g(c, 1, "gflops")
        top_bw = g(c, tmax, "gbps")
        speedups[c] = g(c, tmax, "gflops") / g(c, 1, "gflops")
        scales = sp8 > 4.0
        compute_bound = top_bw < PEAK_BW_GBPS * 0.4
        print(f"  {c}: 8-thread speedup {sp8:.1f}x (scales={scales}) | full-thread implied bw "
              f"{top_bw:.0f} GB/s = {top_bw / PEAK_BW_GBPS:.0%} of peak (compute-bound={compute_bound})")
        ok = ok and scales and compute_bound
    # decisive: the two cases scale within 15% of each other
    same = abs(speedups["cache-resident"] - speedups["memory-resident"]) / \
        max(speedups.values()) < 0.15
    print(f"  cache vs memory scale identically ({speedups['cache-resident']:.1f}x vs "
          f"{speedups['memory-resident']:.1f}x): {same}")
    ok = ok and same
    if ok:
        print("VERIFY OK: the CPU quantized GEMV scales near-linearly and is compute-bound - implied "
              "bandwidth far below the ceiling, and cache vs memory scale the same (not memory-bound)")
        return 0
    print("VERIFY FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
