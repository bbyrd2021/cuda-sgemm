# cuda-sgemm — an SGEMM optimization ladder

How close can hand-written CUDA get to cuBLAS? Four kernels, each one
optimization step up from the last, benchmarked on an RTX A6000 (Ampere,
sm_86) at M = N = K = 4096, FP32. Every kernel is verified elementwise
against cuBLAS before it's timed.

## Results

| kernel | time (ms) | GFLOP/s | % of cuBLAS | the one idea |
|---|---:|---:|---:|---|
| naive | 445.4 | 309 | 1.3% | one thread per output cell |
| coalesced | 80.9 | 1,699 | 7.2% | warps read contiguous addresses |
| smem_tiled | 46.5 | 2,953 | 12.5% | on-chip tiles, 32x data reuse |
| 2D_blocktile | 8.8 | 15,574 | 66.0% | register blocking, 8x8 per thread |
| cuBLAS | 5.8 | 23,587 | 100% | the target |

50x from first rung to last. The interesting part is *why* each step wins.

## Build & run

```bash
nvcc -O3 -arch=sm_86 sgemm.cu -o sgemm -lcublas
./sgemm
```

Prints a correctness check per kernel (max abs diff vs cuBLAS), then the
benchmark table (20 timed iterations per kernel after warmup, CUDA events).

## The ladder

**1. naive.** One thread computes one cell of C: walk a row of A and a column
of B, accumulate, write. The kernel does 1 FLOP per value read from memory,
and memory access costs orders of magnitude more than arithmetic, so it is
completely memory-bound. Worse, the thread mapping puts adjacent threads of a
warp on adjacent *rows*: at each step the warp issues 32 loads that are each
16 KB apart, so instead of a few coalesced transactions the hardware makes 32
separate ones and throws away 7/8 of every 32-byte sector it fetches.

**2. coalesced.** Identical math, identical FLOPs — only the thread-to-cell
mapping rotates, so adjacent threads sit on adjacent *columns*. B reads and C
writes become 32 consecutive floats per warp (4 fully-used sectors), and the
A read becomes a same-address broadcast (1 sector serves all 32 threads).
Every access is now optimal *per access*. 5.5x from swapping two index
expressions.

**3. smem_tiled.** Coalescing fixed the access pattern but not the request
count: every float of A was still being requested by all 4096 threads of its
C-row. Here each block cooperatively loads 32x32 tiles of A and B into shared
memory once, then every thread reads them from on-chip storage — each float
is fetched from DRAM once per block instead of once per thread, 32x less DRAM
traffic. Two `__syncthreads()` fences per tile: loaders-before-readers and
readers-before-overwrite (which is also why there's no bounds guard — a
barrier inside a divergent branch would deadlock the block; dims must divide
by 32 instead).

**4. 2D_blocktile.** Removing one bottleneck promotes the next: DRAM traffic
fell 32x but the inner loop still issued two shared-memory reads per FMA, so
the FLOP-to-read ratio never moved off 1:1. This kernel finally moves the
ratio: 256 threads per block, each owning an 8x8 patch of a 128x128 block
tile. Per dot-step a thread copies 8 A-values and 8 B-values from shared
memory into registers and does all 64 FMAs as an outer product — 8 FLOPs per
shared-memory read. The cost is ~100+ registers per thread, which lowers
occupancy; the bet is that each warp now has enough instruction-level
parallelism and register-speed data to hide its own latency. The bet pays:
occupancy drops, throughput jumps 5.3x.

## What's left to reach cuBLAS

Known techniques, in the order they'd land: vectorized `float4` loads,
warp-level tiling, double-buffered shared memory (prefetch chunk t+1 while
computing chunk t), and ultimately tensor cores — cuBLAS's remaining edge is
hand-tuned SASS on top of all of the above. Next planned rung: a tensor-core
kernel via WMMA (FP16 inputs, FP32 accumulate).

## Notes

- Kernels assume M, N divisible by the block tile and K by the chunk depth
  (all true at 4096); the naive and coalesced kernels handle arbitrary sizes.
- cuBLAS is column-major; the harness computes row-major C = A·B as
  C^T = B^T·A^T by swapping operands.
- Verification threshold is loose (1e-1) because FP32 summation order
  legitimately differs between implementations; in practice all four kernels
  match cuBLAS exactly on this hardware.
- The kernels were written by hand as a learning exercise; the benchmark
  harness was scaffolded with AI assistance.
