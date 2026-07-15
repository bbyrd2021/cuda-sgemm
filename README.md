# CUDA SGEMM Ladder — Project Guide

*Your C++/HPC talking piece: "I wrote a GEMM kernel and optimized it toward cuBLAS on an A6000, profiling each step."* This guide gets you from clone to confident-in-the-room fast.

---

## Build & run

```bash
# A6000 is Ampere -> sm_86
nvcc -O3 -arch=sm_86 sgemm.cu -o sgemm -lcublas
./sgemm
```

You'll see a correctness check (each kernel's max abs diff vs cuBLAS) followed by a table of GFLOP/s and % of cuBLAS per rung. **The climbing numbers are yours to explain** — that's the whole project.

Rough shape of results you should expect (order matters more than exact values; A6000 FP32 peak is ~38 TFLOP/s):
- naive: ~1–3% of cuBLAS
- coalesced: big jump (often 5–10× over naive)
- shared-mem tiled: another solid jump
- 2D block tiling: the large climb — a good hand-written FP32 kernel lands in the ballpark of **~50–70% of cuBLAS** here

> Getting to cuBLAS *parity* on FP32 needs warp-tiling, vectorized (`float4`) loads, and double-buffering — that's the stretch. Landing 50–70% with a clean 4-rung story is already a strong interview artifact.

---

## Day-by-day (sized for a quick July turnaround)

**Day 1 — Get it running, own the naive baseline.** Build, run, confirm correctness. Read the naive kernel until you can explain, unprompted, *why* its global-memory accesses are uncoalesced. Draw the warp→address mapping on paper.

**Day 2 — Coalescing + shared memory.** Diff the coalesced kernel against naive; the only change is the thread→col mapping. Then walk the shared-memory kernel and be able to say exactly how much HBM traffic tiling removes (each A/B element is loaded once per tile instead of once per output).

**Day 3 — 2D block tiling + the roofline.** This is the money rung. Understand that each thread now computes an 8×8 output tile from values held in *registers*, raising arithmetic intensity (FLOPs/byte) so the kernel flips from memory-bound to compute-bound. Sketch a roofline and mark where each rung sits.

**Day 4 — Profile.** Run Nsight Compute on two rungs and read the numbers (below). This is what separates "I followed a tutorial" from "I understand my kernel." Capture 2–3 screenshots/metrics to reference.

**Day 5 — Rehearse the narrative.** Practice telling the story as a *performance investigation*: bottleneck → change → measured result → new bottleneck. If you have extra runway, attempt the tensor-core stretch (below).

---

## Profiling (do this — it's the credibility multiplier)

```bash
# whole-run timeline (which kernels dominate)
nsys profile -o sgemm_timeline ./sgemm

# deep single-kernel counters (memory-bound vs compute-bound, occupancy)
ncu --set full -k sgemm_naive         ./sgemm
ncu --set full -k sgemm2DBlocktiling  ./sgemm
```

What to look at in Nsight Compute and what it *means*:
- **Memory Throughput vs Compute Throughput (SOL %)** — naive pegs memory %, low compute %; 2D-tiling shifts toward compute. This is your memory-bound→compute-bound proof.
- **Achieved Occupancy** — expect it to *drop* on the 2D kernel (more registers per thread → fewer resident warps). Being able to say "I traded occupancy for instruction-level parallelism and reuse, and it was still faster" is a senior-level point.
- **DRAM (HBM) bytes / requests** — should fall sharply from naive → tiled. Quantify it.
- **L2 hit rate / shared-memory bank conflicts** — mention you checked for conflicts.

---

## Per-rung talking points (map straight to the crash course)

| Rung | The one idea | If they push deeper |
|---|---|---|
| **naive** | Uncoalesced global access; no reuse; memory-bound | Warp = 32 threads in lockstep; adjacent threads hit addresses N apart, so 32 separate transactions |
| **coalesced** | Remap so a warp reads contiguous addresses → 1 transaction | Only the index math changed; the FLOPs are identical — pure memory-access win |
| **shared-mem tiled** | Cache A/B tiles on-chip; reuse across the block | Cuts HBM reads by ~tile-size×; `__syncthreads()` guards the shared tile; watch bank conflicts |
| **2D block tiling** | Register blocking raises arithmetic intensity → compute-bound | Each thread does 8×8 outputs from registers; occupancy drops but ILP/reuse win; this is the roofline climb |
| **cuBLAS** | The target; uses tensor cores + hand-tuned assembly | Mention **CUTLASS** (NVIDIA's open template library) as how you'd study cuBLAS-class techniques |

**Vocabulary to use naturally:** coalescing, arithmetic intensity, roofline, occupancy, ILP, register/shared/L2/HBM hierarchy, bank conflicts, memory-bound vs compute-bound. These are the exact terms from Section 1 of your crash course, which is what makes this project and that guide reinforce each other.

---

## The stretch: tensor cores (only if you have time)

cuBLAS's real advantage is **Tensor Cores**. On your A6000 (Ampere) you can reach them from CUDA C++ via the WMMA API (`#include <mma.h>`, `nvcuda::wmma`) doing FP16 inputs with FP32 accumulate — the same precision story as the Transformer Engine (FP16/BF16 here; FP8 arrived with Hopper, FP4 with Blackwell). Even a *working* WMMA tile-matmul, not fully optimized, lets you say: "I took it to tensor cores with FP16×FP16→FP32 accumulate, which is the hardware path cuBLAS uses for the AI-relevant precisions." That single sentence ties your project to the H100/Blackwell precision narrative.

If you'd rather not hand-write WMMA under time pressure, benchmarking your kernel against a **CUTLASS** GEMM (and reading one of its tiled kernels) is a lower-risk way to speak to tensor-core GEMM.

---

## How to open the story in the room (30-second version)

> "I wanted to actually feel how GPU performance is won, so I wrote SGEMM from scratch and optimized it toward cuBLAS on an A6000. The naive kernel was ~2% of cuBLAS — pure memory-bound, uncoalesced. Fixing coalescing, then shared-memory tiling, then register blocking to raise arithmetic intensity, moved it from memory-bound to compute-bound and up to ~[your number]% of cuBLAS. I profiled each step in Nsight Compute — the interesting part was watching occupancy drop on the register-blocked kernel while throughput went *up*, because the win was reuse and ILP, not more warps."

That answer demonstrates: C++/CUDA fluency, the memory hierarchy, the roofline mindset, profiler literacy, and honest reasoning about tradeoffs. That's the HPC signal your referral reacted to.

---

## Things to be ready to defend
- **Why is naive memory-bound?** Re-reads A and B from HBM for every output; arithmetic intensity ≈ 2 FLOPs / 2 loads → far left of the roofline.
- **Why does register blocking help more than shared-mem alone?** Registers are faster than shared memory, and one loaded value feeds TM×TN MACs → intensity jumps.
- **Why does occupancy fall on the fast kernel?** More registers per thread → fewer resident warps per SM. It's a deliberate tradeoff, not a bug.
- **The cuBLAS transpose trick?** cuBLAS is column-major; a row-major C=A·B is computed as Cᵀ=Bᵀ·Aᵀ by swapping operands (it's in the harness comment).
- **What's left to reach parity?** Warp tiling, `float4` vectorized loads, double-buffered/prefetched shared memory, and tensor cores.