# Adversarial review: gemvthreads

A skeptic's pass over the claims, and why each survives.

## "You benchmark the same weights reused, so of course they stay in cache - the memory-resident case is fake."
The memory-resident matrix is 130 MB, far larger than the machine's caches, and each of its ~2900
rows is touched once per repetition, so a repetition streams the whole 130 MB from RAM. It is genuinely
memory-resident. The point is that it STILL scales identically to the 7.7 MB cached case - which is
precisely the evidence that memory is not the bottleneck. If reuse were hiding a memory wall, the big
matrix would show it; it does not.

## "Near-linear scaling could just be Turbo/frequency effects, not compute-boundedness."
Frequency scaling would affect both cases equally and would not produce the flat implied bandwidth
(~33 GB/s) that sits a seventh of the ceiling. The decisive datum is the ratio of implied bandwidth to
the measured ceiling and the cache/memory equivalence, neither of which a frequency story explains.

## "The 216 GB/s ceiling is from another study - maybe this machine is slower."
The conclusion is that the implied bandwidth is a small fraction of the ceiling, which is robust to the
exact value: even if the true ceiling were half of 216, 33 GB/s would still be under a third of it. And
the cache-vs-memory equivalence needs no ceiling number at all - it is a direct, self-contained proof
that memory is not the bottleneck.

## "This contradicts the roofline study that said decode is memory-bound."
It refines it, and says so: the roofline study measured GPU decode, where compute is fast enough to
saturate memory; this measures the CPU kernel, where the NEON dequant-plus-FMA is slow enough to be the
bottleneck. Same operation, different processor, different bound - which is the finding, not a
contradiction.

## "Threaded == single-threaded is trivial."
It is the correctness guard for the parallelization: row-partitioning must not change any row's result,
and the test checks bit-equality across thread counts including a row count that does not divide evenly
(tail rows). Without it, a scaling number could be measuring a broken kernel.

## "verify.py reuses analyze.py."
verify.py recomputes the thread scaling, the implied-bandwidth-vs-ceiling ratio, and the cache-vs-memory
comparison with its own median, sharing no code with analyze.py or the kernels.

## Pre-registration honesty
All three predictions held; they were committed before the benchmark and PREREG.md is unedited,
including its up-front note that this refines rather than contradicts the roofline study.
