# Pre-registered predictions (committed before the authoritative benchmark)

Study: how the multi-threaded fused Q4_0 matrix-vector product scales with thread count, for a
cache-resident weight matrix and one too large for cache, and whether it is compute- or memory-bound.
Aggregate GFLOP/s and implied memory bandwidth versus thread count, on a machine whose measured
STREAM-triad bandwidth ceiling is ~216 GB/s (sibling roofline study). A pilot informed these
predictions.

Predictions:

1. **The CPU quantized GEMV scales near-linearly with cores** - at least 4x on 8 threads - because the
   per-core dequant-and-multiply work is the bottleneck and adding cores adds that work.

2. **It is compute-bound, not memory-bandwidth-bound**: even at full thread count the implied memory
   bandwidth stays well under half the machine's ~216 GB/s ceiling, because the NEON dequant-plus-FMA
   throughput per core is far below what would saturate memory.

3. **The cache-resident and memory-resident matrices scale the same.** A memory-bound kernel would
   scale worse once the weights no longer fit in cache and must stream from RAM; a compute-bound one
   does not care. This is the decisive test.

Note: this contrasts with the roofline study, where token decode on the GPU is memory-bound - because
the GPU's compute is fast enough to saturate memory, while the CPU's is not. Same operation, different
bound, set by the processor's compute-to-bandwidth ratio.

Falsifiers:
- If the GEMV did not scale with threads, prediction 1 is wrong.
- If the implied bandwidth approached the ceiling, prediction 2 is wrong (memory-bound after all).
- If the memory-resident case scaled worse than the cache-resident one, prediction 3 is wrong.

If the data contradicts a prediction, the finding as measured is what ships; this file is not edited
after the results are in.
