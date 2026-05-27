#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/barrier>
#include <cudaTypedefs.h>

#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using bf16 = __nv_bfloat16;
#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

static void cudaCheckImpl(cudaError_t error, const char *file, int line) {
  if (error != cudaSuccess) {
    std::printf("[CUDA ERROR] at file %s:%d:\n%s\n", file, line,
                cudaGetErrorString(error));
    std::exit(1);
  }
}
#define cudaCheck(err) (cudaCheckImpl((err), __FILE__, __LINE__))

static void cublasCheckImpl(cublasStatus_t status, const char* file, int line) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "[CUBLAS ERROR] at file %s:%d: code=%d\n", file, line, int(status));
    std::exit(1);
  }
}
#define cublasCheck(st) (cublasCheckImpl((st), __FILE__, __LINE__))

#include "../kernels/matmul_v14.cuh"

static cublasHandle_t g_cublas = nullptr;
static std::default_random_engine g_rng(69);

#ifndef MATMUL14_EPILOGUE_STAGE
#define MATMUL14_EPILOGUE_STAGE 0
#endif

static_assert(MATMUL14_EPILOGUE_STAGE >= 0 && MATMUL14_EPILOGUE_STAGE <= 3,
              "MATMUL14_EPILOGUE_STAGE must be in [0, 3]");

static void runCublasGemmBF16(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C) {
  float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t status = cublasGemmEx(
      g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, A, CUDA_R_16BF, N,
      B, CUDA_R_16BF, K, &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "CUBLAS error: " << status << std::endl;
    std::exit(1);
  }
}

static void runCublasGemmBF16ToFP32(int M, int N, int K, bf16 *A, bf16 *B, float *C) {
  float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t status = cublasGemmEx(
      g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, A, CUDA_R_16BF, N,
      B, CUDA_R_16BF, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "CUBLAS error: " << status << std::endl;
    std::exit(1);
  }
}

static void randomize_matrix(bf16 *mat, long n) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (long i = 0; i < n; ++i) {
    mat[i] = dist(g_rng);
  }
}

static bool verify_matrix(const bf16 *ref, const bf16 *out, long n) {
  for (long i = 0; i < n; ++i) {
    float diff = std::fabs(__bfloat162float(ref[i] - out[i]));
    if (diff > 0.1f) {
      std::printf("Divergence! Golden %5.2f, our %5.2f (Diff %5.2f) at %ld\n",
                  __bfloat162float(ref[i]), __bfloat162float(out[i]), diff, i);
      return false;
    }
  }
  return true;
}

static int getEnvInt(const char *name, int fallback) {
  const char *v = std::getenv(name);
  if (!v || !*v) return fallback;
  return std::max(1, std::atoi(v));
}

static inline float gelu_approx_tanh_host(float x) {
  constexpr float kAlpha = 0.7978845608f; // sqrt(2/pi)
  constexpr float kBeta = 0.044715f;
  float x3 = x * x * x;
  return 0.5f * x * (1.0f + std::tanh(kAlpha * (x + kBeta * x3)));
}

static void apply_reference_epilogue(
    bf16* C, const bf16* bias, const bf16* residual, int M, int N) {
#if MATMUL14_EPILOGUE_STAGE == 0
  (void)C; (void)bias; (void)residual; (void)M; (void)N;
  return;
#else
  for (int col = 0; col < N; ++col) {
    float b = __bfloat162float(bias[col]);
    for (int row = 0; row < M; ++row) {
      long idx = static_cast<long>(col) * M + row;
      float x = __bfloat162float(C[idx]);
#if MATMUL14_EPILOGUE_STAGE >= 1
      x += b;
      x = std::max(x, 0.0f);
#endif
#if MATMUL14_EPILOGUE_STAGE >= 2
      x += __bfloat162float(residual[idx]);
#endif
#if MATMUL14_EPILOGUE_STAGE >= 3
      x = gelu_approx_tanh_host(x);
#endif
      C[idx] = x;
    }
  }
#endif
}

enum DbStatIndex : int {
  DB_LOAD_CYCLES = 0,
  DB_LOAD_COUNT = 1,
  DB_COMPUTE_CYCLES = 2,
  DB_COMPUTE_COUNT = 3,
  DB_STORE_CYCLES = 4,
  DB_STORE_COUNT = 5,
  DB_EPILOGUE_CYCLES = 6,
  DB_EPILOGUE_COUNT = 7,
  DB_NUM_STATS = 8
};

static void printDbStats(const unsigned long long* stats, int clock_khz, const char* tag) {
  auto avg_cycles = [&](int cyc_idx, int cnt_idx) -> double {
    if (stats[cnt_idx] == 0) return 0.0;
    return static_cast<double>(stats[cyc_idx]) / static_cast<double>(stats[cnt_idx]);
  };
  const double ns_per_cycle = (clock_khz > 0) ? (1e6 / static_cast<double>(clock_khz)) : 0.0;
  const double load_avg = avg_cycles(DB_LOAD_CYCLES, DB_LOAD_COUNT);
  const double compute_avg = avg_cycles(DB_COMPUTE_CYCLES, DB_COMPUTE_COUNT);
  const double store_avg = avg_cycles(DB_STORE_CYCLES, DB_STORE_COUNT);
  const double epilogue_avg = avg_cycles(DB_EPILOGUE_CYCLES, DB_EPILOGUE_COUNT);

  std::printf("[%s] load: %.1f cyc (%.1f ns), compute: %.1f cyc (%.1f ns), "
              "store: %.1f cyc (%.1f ns), epilogue(cuda core): %.1f cyc (%.1f ns)\n",
              tag, load_avg, load_avg * ns_per_cycle, compute_avg, compute_avg * ns_per_cycle,
              store_avg, store_avg * ns_per_cycle, epilogue_avg, epilogue_avg * ns_per_cycle);
  std::printf("[%s] counts -> load: %llu, compute: %llu, store: %llu, epilogue: %llu\n",
              tag,
              static_cast<unsigned long long>(stats[DB_LOAD_COUNT]),
              static_cast<unsigned long long>(stats[DB_COMPUTE_COUNT]),
              static_cast<unsigned long long>(stats[DB_STORE_COUNT]),
              static_cast<unsigned long long>(stats[DB_EPILOGUE_COUNT]));
}

static void make_reference_from_fp32(
    const float* C_fp32, bf16* C_ref, const bf16* bias, const bf16* residual, int M, int N) {
  for (int col = 0; col < N; ++col) {
    float b = __bfloat162float(bias[col]);
    for (int row = 0; row < M; ++row) {
      long idx = static_cast<long>(col) * M + row;
      float x = C_fp32[idx];
#if MATMUL14_EPILOGUE_STAGE >= 1
      x += b;
      x = std::max(x, 0.0f);
#endif
#if MATMUL14_EPILOGUE_STAGE >= 2
      x += __bfloat162float(residual[idx]);
#endif
#if MATMUL14_EPILOGUE_STAGE >= 3
      x = gelu_approx_tanh_host(x);
#endif
      C_ref[idx] = x;
    }
  }
}

int main() {
  constexpr int kV14BM = 128;
  constexpr int kV14BN = 128;
  int size = getEnvInt("MATMUL_SIZE", 8192);
  int repeat_times = getEnvInt("MATMUL_REPEAT", 8);
  bool run_verif = getEnvInt("MATMUL_VERIFY", 1) != 0;
  bool bench_cublas = getEnvInt("MATMUL_BENCH_CUBLAS", 1) != 0;
  if (size % kV14BM != 0 || size % kV14BN != 0) {
    std::cerr << "MATMUL_SIZE must be divisible by " << kV14BM
              << " and " << kV14BN
              << " when v14 runs in TMA-only store mode. Current size="
              << size << std::endl;
    return 1;
  }

  const long elems = static_cast<long>(size) * size;
  const int M = size, N = size, K = size;

  cublasCheck(cublasCreate(&g_cublas));

  bf16 *A = (bf16 *)std::malloc(sizeof(bf16) * elems);
  bf16 *B = (bf16 *)std::malloc(sizeof(bf16) * elems);
  bf16 *C = (bf16 *)std::malloc(sizeof(bf16) * elems);
  bf16 *C_ref = (bf16 *)std::malloc(sizeof(bf16) * elems);
  float *C_ref_fp32 = (float *)std::malloc(sizeof(float) * elems);
  bf16 *Bias = (bf16 *)std::malloc(sizeof(bf16) * size);
  bf16 *Residual = (bf16 *)std::malloc(sizeof(bf16) * elems);
  unsigned long long *DB = (unsigned long long *)std::malloc(sizeof(unsigned long long) * DB_NUM_STATS);

  bf16 *dA = nullptr, *dB = nullptr, *dC = nullptr, *dC_ref = nullptr;
  float *dC_ref_fp32 = nullptr;
  bf16 *dBias = nullptr, *dResidual = nullptr;
  unsigned long long *dDB = nullptr;
  cudaDeviceProp prop{};

  randomize_matrix(A, elems);
  randomize_matrix(B, elems);
  randomize_matrix(Bias, size);
  randomize_matrix(Residual, elems);
  std::memset(C, 0, sizeof(bf16) * elems);
  std::memset(C_ref, 0, sizeof(bf16) * elems);

  cudaCheck(cudaMalloc((void **)&dA, sizeof(bf16) * elems));
  cudaCheck(cudaMalloc((void **)&dB, sizeof(bf16) * elems));
  cudaCheck(cudaMalloc((void **)&dC, sizeof(bf16) * elems));
  cudaCheck(cudaMalloc((void **)&dC_ref, sizeof(bf16) * elems));
  cudaCheck(cudaMalloc((void **)&dC_ref_fp32, sizeof(float) * elems));
  cudaCheck(cudaMalloc((void **)&dBias, sizeof(bf16) * size));
  cudaCheck(cudaMalloc((void **)&dResidual, sizeof(bf16) * elems));
  cudaCheck(cudaMalloc((void **)&dDB, sizeof(unsigned long long) * DB_NUM_STATS));
  cudaCheck(cudaGetDeviceProperties(&prop, 0));
  printf("clock_khz=%d\n", prop.clockRate);

  cudaCheck(cudaMemcpy(dA, A, sizeof(bf16) * elems, cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(dB, B, sizeof(bf16) * elems, cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(dBias, Bias, sizeof(bf16) * size, cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(dResidual, Residual, sizeof(bf16) * elems, cudaMemcpyHostToDevice));

  std::cout << "KERNEL 14 (EPILOGUE_STAGE=" << MATMUL14_EPILOGUE_STAGE << ")" << std::endl;

  if (run_verif) {
    std::memset(C, 0, sizeof(bf16) * elems);
    std::memset(C_ref, 0, sizeof(bf16) * elems);
    std::memset(C_ref_fp32, 0, sizeof(float) * elems);
    std::memset(DB, 0, sizeof(unsigned long long) * DB_NUM_STATS);
    cudaCheck(cudaMemcpy(dC, C, sizeof(bf16) * elems, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dC_ref, C_ref, sizeof(bf16) * elems, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dC_ref_fp32, C_ref_fp32, sizeof(float) * elems, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dDB, DB, sizeof(unsigned long long) * DB_NUM_STATS, cudaMemcpyHostToDevice));

    runCublasGemmBF16ToFP32(M, N, K, dA, dB, dC_ref_fp32);
    runKernel14(M, N, K, dA, dB, dC, dBias, dResidual, dDB);

    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaGetLastError());

    cudaCheck(cudaMemcpy(C, dC, sizeof(bf16) * elems, cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(C_ref_fp32, dC_ref_fp32, sizeof(float) * elems, cudaMemcpyDeviceToHost));
    make_reference_from_fp32(C_ref_fp32, C_ref, Bias, Residual, M, N);

    if (!verify_matrix(C_ref, C, elems)) {
      std::cout << "~~~~~~~~~~~~~~~~ Failed to pass the correctness verification against cuBLAS. ~~~~~~~~~~~~~~~~"
                << std::endl;
      std::printf("%f\n", __bfloat162float(C_ref[M]));
    }
    cudaCheck(cudaMemcpy(DB, dDB, sizeof(unsigned long long) * DB_NUM_STATS, cudaMemcpyDeviceToHost));
    printDbStats(DB, prop.clockRate, "verify");
  }

  cudaEvent_t start, stop;
  cudaCheck(cudaEventCreate(&start));
  cudaCheck(cudaEventCreate(&stop));

  long long flops = (2LL * M) * (1LL * N * K);

  float cublas_elapsed_ms = 0.0f;
  if (bench_cublas) {
    runCublasGemmBF16(M, N, K, dA, dB, dC_ref);
    cudaCheck(cudaEventRecord(start));
    for (int j = 0; j < repeat_times; ++j) {
      runCublasGemmBF16(M, N, K, dA, dB, dC_ref);
    }
    cudaCheck(cudaEventRecord(stop));
    cudaCheck(cudaEventSynchronize(stop));
    cudaCheck(cudaEventElapsedTime(&cublas_elapsed_ms, start, stop));
  }

  std::memset(DB, 0, sizeof(unsigned long long) * DB_NUM_STATS);
  cudaCheck(cudaMemcpy(dDB, DB, sizeof(unsigned long long) * DB_NUM_STATS, cudaMemcpyHostToDevice));
  runKernel14(M, N, K, dA, dB, dC, dBias, dResidual, dDB);
  std::memset(DB, 0, sizeof(unsigned long long) * DB_NUM_STATS);
  cudaCheck(cudaMemcpy(dDB, DB, sizeof(unsigned long long) * DB_NUM_STATS, cudaMemcpyHostToDevice));
  cudaCheck(cudaEventRecord(start));
  for (int j = 0; j < repeat_times; ++j) {
    runKernel14(M, N, K, dA, dB, dC, dBias, dResidual, dDB);
  }
  cudaCheck(cudaEventRecord(stop));
  cudaCheck(cudaEventSynchronize(stop));

  float v14_elapsed_ms = 0.0f;
  cudaCheck(cudaEventElapsedTime(&v14_elapsed_ms, start, stop));
  cudaCheck(cudaMemcpy(DB, dDB, sizeof(unsigned long long) * DB_NUM_STATS, cudaMemcpyDeviceToHost));
  printDbStats(DB, prop.clockRate, "bench");

  float v14_tflops = (repeat_times * flops * 1e-9f) / v14_elapsed_ms;
  if (bench_cublas) {
    float cublas_tflops = (repeat_times * flops * 1e-9f) / cublas_elapsed_ms;
    std::printf(
        "cuBLAS  avg: (%7.6f) s, performance: (%7.1f) TFLOPS. size: (%d).\n",
        cublas_elapsed_ms / 1000.0f / repeat_times, cublas_tflops, M);
    std::printf(
        "v14     avg: (%7.6f) s, performance: (%7.1f) TFLOPS. size: (%d).\n",
        v14_elapsed_ms / 1000.0f / repeat_times, v14_tflops, M);
    std::printf("v14/cuBLAS performance ratio: %.4f\n",
                v14_tflops / std::max(cublas_tflops, 1e-6f));
  } else {
    std::printf(
        "v14     avg: (%7.6f) s, performance: (%7.1f) TFLOPS. size: (%d).\n",
        v14_elapsed_ms / 1000.0f / repeat_times, v14_tflops, M);
  }

  std::free(A);
  std::free(B);
  std::free(C);
  std::free(C_ref);
  std::free(C_ref_fp32);
  std::free(Bias);
  std::free(Residual);
  std::free(DB);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  cudaFree(dC_ref);
  cudaFree(dC_ref_fp32);
  cudaFree(dBias);
  cudaFree(dResidual);
  cudaFree(dDB);
  cublasDestroy(g_cublas);

  return 0;
}
