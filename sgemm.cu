// =============================================================================
//  sgemm.cu — Brandon's SGEMM ladder, written by hand, rung by rung.
//  C = alpha*A*B + beta*C, row-major, benchmarked against cuBLAS.
//
//  Build:  nvcc -O3 -arch=sm_86 sgemm.cu -o sgemm -lcublas
//  Run:    CUDA_VISIBLE_DEVICES=0 ./sgemm     (GPU 0 is the idle one)
//
//  Everything below the "HOST HARNESS" banner is plumbing (alloc, copy,
//  cuBLAS reference, verify, timing). The kernels and their launch configs
//  are YOURS — look for TODO(brandon).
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
//  RUNG 1: NAIVE — TODO(brandon): write sgemm_naive here.
//
//  You already derived every piece on paper:
//    - one thread owns one cell of C
//    - row/col from blockIdx, blockDim, threadIdx (your two formulas)
//    - bounds check against M and N
//    - the k loop, shelf-formula indexing into A and B
//    - final line applies alpha and beta
// =============================================================================

// TODO(brandon): __global__ void sgemm_naive(...) goes here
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
//  HOST HARNESS — plumbing, not interview material. Don't memorize this.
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

  // ===========================================================================
  //  LAUNCH CONFIGURATION — TODO(brandon)
  //
  //  A "launch config" answers exactly two questions:
  //    1. How big is one block of threads?          -> dim3 block(x, y);
  //    2. How many blocks does the grid need so     -> dim3 grid(x, y);
  //       that (blocks * threads-per-block) covers
  //       every cell of the 4096 x 4096 C?
  //
  //  Facts you get for free:
  //    - Hardware cap: a block can hold AT MOST 1024 threads total.
  //    - Threads are issued in warps of 32; threadIdx.x varies fastest.
  //    - CEIL_DIV(total, per_block) tells you how many blocks cover a dim.
  //
  //  Then a launch looks like:  kernel<<<grid, block>>>(args...);
  // ===========================================================================

  // TODO(brandon): dim3 block, grid for the naive kernel go here
  dim3 block(32,32);
  dim3 grid(CEIL_DIV(M, 32), CEIL_DIV(N, 32));

  // Coalesced rung: your kernel now takes col from blockIdx.x and row from
  // blockIdx.y, so which matrix edge does grid.x have to cover now?
  // (Same numbers today since M == N, but get the letters right.)
  // TODO(brandon): dim3 gridCoal(CEIL_DIV(?, 32), CEIL_DIV(?, 32));
  dim3 gridCoal(CEIL_DIV(N, 32), CEIL_DIV(M, 32));

  // cuBLAS is column-major; to get row-major C = A*B we compute C^T = B^T*A^T
  // by swapping the operands. This is the standard row-major incantation.
  auto run_cublas = [&]() {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                             dB, N, dA, K, &beta, dC, N));
  };

  auto run_naive = [&]() {
    // TODO(brandon): launch your kernel:  sgemm_naive<<<grid, block>>>(M, N, K, alpha, dA, dB, beta, dC);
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
