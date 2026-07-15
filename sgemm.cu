// =============================================================================
//  sgemm.cu — SGEMM optimization ladder: how close can hand-written CUDA
//  get to cuBLAS?  C = alpha*A*B + beta*C, row-major, FP32.
//
//  Four kernels, each one optimization step up from the last:
//    1. naive          — one thread per output cell, uncoalesced
//    2. coalesced      — warp reads contiguous addresses
//    3. smem_tiled     — 32x32 shared-memory tiles, 32x data reuse
//    4. 2D_blocktile   — register blocking, 8x8 outputs per thread
//
//  Build:  nvcc -O3 -arch=sm_86 sgemm.cu -o sgemm -lcublas   (sm_86 = Ampere)
//  Run:    ./sgemm
//
//  Measured on an RTX A6000: 309 -> 1699 -> 2953 -> 15574 GFLOP/s
//  (1.3% -> 7.2% -> 12.5% -> 66.0% of cuBLAS). Details in README.md.
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// ceil(a/b) for integers: how many blocks of size b it takes to cover a
#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

// ---- error checking ---------------------------------------------------------
#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err = (call);                                                   \
    if (err != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
              cudaGetErrorString(err));                                         \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

#define CUBLAS_CHECK(call)                                                      \
  do {                                                                          \
    cublasStatus_t st = (call);                                                 \
    if (st != CUBLAS_STATUS_SUCCESS) {                                          \
      fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, st);      \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

// =============================================================================
//  RUNG 1: NAIVE — one thread per output cell.
//  row comes from threadIdx.x, so adjacent threads in a warp sit on adjacent
//  ROWS: their A/C addresses are 16 KB apart and every warp load costs 32
//  separate 32-byte sectors. 1 FLOP per value read from memory -> memory-bound.
// =============================================================================
__global__ void sgemm_naive(int M, int N, int K, float alpha, const float *A, const float *B, float beta, float *C)
{
    uint row = blockIdx.x * blockDim.x + threadIdx.x;
    uint col = blockIdx.y * blockDim.y + threadIdx.y;

    float total = 0;

    if (row < M && col < N)
    {
        for (uint i=0; i < K; i++)
        {
            total += A[row * K + i] * B[i * N + col];
        }

        C[row * N + col] = alpha*total + beta * C[row * N + col];
    }
}

// =============================================================================
//  RUNG 2: COALESCED — identical math, thread mapping rotated.
//  col now comes from threadIdx.x, so adjacent threads read adjacent addresses:
//  B loads and C writes coalesce into 4 fully-used sectors, and the A read
//  becomes a same-address broadcast (1 sector serves the warp). ~5.5x.
// =============================================================================
__global__ void sgemm_coalesced(int M, int N, int K, float alpha, const float *A, const float *B, float beta, float *C)
{
    uint row = blockIdx.y * blockDim.y + threadIdx.y;
    uint col = blockIdx.x * blockDim.x + threadIdx.x;

    float total = 0;

    if (row < M && col < N)
    {
        for (uint i=0; i < K; i++)
        {
            total += A[row * K + i] * B[i * N + col];
        }

        C[row * N + col] = alpha*total + beta * C[row * N + col];
    }
}

// =============================================================================
//  RUNG 3: SHARED-MEMORY TILING — attack the request COUNT, not the pattern.
//  Each block caches 32x32 tiles of A and B on-chip and slides the window
//  along K: each float is fetched from DRAM once per block instead of once
//  per thread (32x less DRAM traffic). Two __syncthreads() fences per chunk:
//  loaders-before-readers, readers-before-overwrite. No edge guard, so the
//  barriers stay uniform: requires M, N, K divisible by 32.
// =============================================================================
__global__ void sgemm_smem(int M, int N, int K, float alpha, const float *A, const float *B, float beta, float *C)
{
    uint const TS = 32;
    __shared__ float As[TS][TS];
    __shared__ float Bs[TS][TS];

    uint tx = threadIdx.x;
    uint ty = threadIdx.y;

    uint row = blockIdx.y * blockDim.y + ty;
    uint col = blockIdx.x * blockDim.x + tx;

    float total = 0;

    for (uint t=0; t < K/TS; t++)
    {
        As[ty][tx] = A[row * K + (t * TS + tx)];
        Bs[ty][tx] = B[(t * TS + ty) * N + col];

        __syncthreads();

        for (uint d = 0; d < TS; d++)
        {
            total += As[ty][d] * Bs[d][tx];
            
        }
        __syncthreads();
    }

    C[row * N + col] = alpha*total + beta * C[row * N + col];

}

// =============================================================================
//  RUNG 4: 2D BLOCK TILING (register blocking) — raise arithmetic intensity.
//  256 threads per block, each owning an 8x8 patch of a 128x128 block tile.
//  Per dot-step a thread copies 8 A-values + 8 B-values from shared memory
//  into registers and does all 64 FMAs (an outer product): 8 FLOPs per
//  shared-memory read instead of 1. Registers per thread go up, occupancy
//  goes down — deliberately traded for ILP and reuse. Requires M, N divisible
//  by 128 and K by 8.
// =============================================================================
__global__ void sgemm_blocktile(int M, int N, int K, float alpha, const float *A, const float *B, float beta, float *C)
{
    uint const BM = 128;
    uint const BN = 128;
    uint const BK = 8;
    uint const TM = 8;
    uint const TN = 8;

    uint tid = threadIdx.x;

    uint patchRow = tid / 16;
    uint patchCol = tid % 16;

    uint loadRowA = tid / 8;
    uint loadColA = tid % 8;

    uint loadRowB = tid / 128;
    uint loadColB = tid % 128;

    uint rowBase = blockIdx.y * BM;
    uint colBase = blockIdx.x * BN;

    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    float results[TM][TN] = {0.0f};
    float regA[TM];
    float regB[TN];

    for (uint t=0; t < K/BK; t++)
    {
        for (uint o=0; o<=96; o += 32)
        {
            As[loadRowA + o][loadColA] = A[(rowBase + loadRowA + o) * K + (t * BK + loadColA)];

        }

        for (uint o=0; o <= 6; o+=2)
        {
            Bs[loadRowB + o][loadColB] = B[(t*BK + loadRowB + o) * N + (colBase + loadColB)];
        }

        __syncthreads();

        for (uint d=0; d < BK; d++)
        {
            for (uint i=0; i < TM; i++)
            {
                regA[i] = As[patchRow*TM + i][d];
            }

            for (uint j=0; j < TN; j++)
            {
                regB[j] = Bs[d][patchCol*TN + j];
            }

            for (uint i=0; i<TM; i++)
            {
                for (uint j=0; j < TN; j++)
                {
                    results[i][j] += regA[i] * regB[j];
                }
            }
        }
        __syncthreads();
    }

    

    for (uint i=0; i < TM; i++)
    {
        for (uint j=0; j<TN; j++)
        {
            uint row = rowBase + patchRow * TM + i;
            uint col = colBase + patchCol * TN + j;

            C[row * N + col] = alpha*results[i][j] + beta * C[row * N + col];
        }
    }

}



// =============================================================================
//  HOST HARNESS — allocation, cuBLAS reference, verification, timing.
// =============================================================================
static float gflops(int M, int N, int K, float ms) {
  double flop = 2.0 * (double)M * N * K;   // one MAC = 2 FLOPs
  return (float)(flop / (ms * 1e-3) / 1e9);
}

// time a launch (averaged over `iters`, with one warmup)
static float time_kernel(std::function<void()> launch, int iters = 20) {
  launch();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t s, e;
  CUDA_CHECK(cudaEventCreate(&s));
  CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(s));
  for (int i = 0; i < iters; ++i) launch();
  CUDA_CHECK(cudaEventRecord(e));
  CUDA_CHECK(cudaEventSynchronize(e));
  float ms;
  CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
  CUDA_CHECK(cudaEventDestroy(s));
  CUDA_CHECK(cudaEventDestroy(e));
  return ms / iters;
}

int main() {
  const int M = 4096, N = 4096, K = 4096;
  const float alpha = 1.0f, beta = 0.0f;
  const size_t bytesA = (size_t)M * K * sizeof(float);
  const size_t bytesB = (size_t)K * N * sizeof(float);
  const size_t bytesC = (size_t)M * N * sizeof(float);

  // host buffers
  float *hA = (float *)malloc(bytesA);
  float *hB = (float *)malloc(bytesB);
  float *hRef = (float *)malloc(bytesC);
  float *hOut = (float *)malloc(bytesC);
  for (size_t i = 0; i < (size_t)M * K; ++i) hA[i] = (float)rand() / RAND_MAX - 0.5f;
  for (size_t i = 0; i < (size_t)K * N; ++i) hB[i] = (float)rand() / RAND_MAX - 0.5f;

  // device buffers
  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, bytesA));
  CUDA_CHECK(cudaMalloc(&dB, bytesB));
  CUDA_CHECK(cudaMalloc(&dC, bytesC));
  CUDA_CHECK(cudaMemcpy(dA, hA, bytesA, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB, bytesB, cudaMemcpyHostToDevice));

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  // ---- launch configurations ------------------------------------------------
  // naive maps rows to the x axis; the later kernels map cols to x (that swap
  // IS the coalescing fix), so their grids cover N along x and M along y.
  dim3 block(32,32);
  dim3 grid(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
  dim3 gridCoal(CEIL_DIV(N, 32), CEIL_DIV(M, 32));

  // cuBLAS is column-major; to get row-major C = A*B we compute C^T = B^T*A^T
  // by swapping the operands. This is the standard row-major incantation.
  auto run_cublas = [&]() {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                             dB, N, dA, K, &beta, dC, N));
  };

  auto run_naive = [&]() {
    sgemm_naive<<<grid, block>>>(M, N, K, alpha, dA, dB, beta, dC);
  };

  auto run_coalesced = [&]() {
    sgemm_coalesced<<<gridCoal, block>>>(M, N, K, alpha, dA, dB, beta, dC);
  };

  // same geometry as coalesced: 32x32 block computes a 32x32 patch of C
  auto run_smem = [&]() {
    sgemm_smem<<<gridCoal, block>>>(M, N, K, alpha, dA, dB, beta, dC);
  };

  // rung 4: 1D block of 256 threads; each block owns a 128x128 patch of C
  dim3 blockTile(256);
  dim3 gridTile(CEIL_DIV(N, 128), CEIL_DIV(M, 128));
  auto run_blocktile = [&]() {
    sgemm_blocktile<<<gridTile, blockTile>>>(M, N, K, alpha, dA, dB, beta, dC);
  };

  // ---- reference from cuBLAS ------------------------------------------------
  CUDA_CHECK(cudaMemset(dC, 0, bytesC));
  run_cublas();
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(hRef, dC, bytesC, cudaMemcpyDeviceToHost));

  // correctness check vs cuBLAS
  auto verify = [&](const char *name, std::function<void()> launch) {
    CUDA_CHECK(cudaMemset(dC, 0, bytesC));
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hOut, dC, bytesC, cudaMemcpyDeviceToHost));
    double maxdiff = 0.0;
    for (size_t i = 0; i < (size_t)M * N; ++i)
      maxdiff = fmax(maxdiff, fabs((double)hOut[i] - hRef[i]));
    printf("  [verify] %-16s max abs diff vs cuBLAS = %.3e %s\n", name, maxdiff,
           maxdiff < 1e-1 ? "OK" : "*** CHECK ***");
  };

  printf("SGEMM  M=N=K=%d  (FP32)\n\n", M);
  verify("naive", run_naive);
  verify("coalesced", run_coalesced);
  verify("smem_tiled", run_smem);
  verify("2D_blocktile", run_blocktile);
  printf("\n");

  // ---- benchmark ------------------------------------------------------------
  struct Row { const char *name; float ms; };
  float ms_cublas = time_kernel(run_cublas);
  float g_cublas = gflops(M, N, K, ms_cublas);

  Row rows[] = {
      {"naive", time_kernel(run_naive)},
      {"coalesced", time_kernel(run_coalesced)},
      {"smem_tiled", time_kernel(run_smem)},
      {"2D_blocktile", time_kernel(run_blocktile)},
  };

  printf("%-16s %12s %14s %10s\n", "kernel", "time(ms)", "GFLOP/s", "%cuBLAS");
  printf("--------------------------------------------------------------\n");
  for (auto &r : rows) {
    float g = gflops(M, N, K, r.ms);
    printf("%-16s %12.3f %14.1f %9.1f%%\n", r.name, r.ms, g, 100.0f * g / g_cublas);
  }
  printf("%-16s %12.3f %14.1f %9.1f%%\n", "cuBLAS", ms_cublas, g_cublas, 100.0f);

  // cleanup
  cublasDestroy(handle);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  free(hA); free(hB); free(hRef); free(hOut);
  return 0;
}
