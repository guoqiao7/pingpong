#include "pingpong_attention.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

inline int64_t Offset4D(int b, int h, int s, int d, int num_heads, int seq, int dim) {
  return ((static_cast<int64_t>(b) * num_heads + h) * seq + s) * dim + d;
}

void ComputeReference(const pingpong::AttentionConfig& cfg,
                      const std::vector<half>& q,
                      const std::vector<half>& k,
                      const std::vector<half>& v,
                      std::vector<float>* out_ref) {
  out_ref->assign(static_cast<size_t>(cfg.batch) * cfg.num_heads * cfg.seqlen_q * cfg.head_dim, 0.0f);

  for (int b = 0; b < cfg.batch; ++b) {
    for (int h = 0; h < cfg.num_heads; ++h) {
      for (int q_row = 0; q_row < cfg.seqlen_q; ++q_row) {
        std::vector<float> logits(cfg.seqlen_kv, -INFINITY);
        float m = -INFINITY;

        for (int kv = 0; kv < cfg.seqlen_kv; ++kv) {
          if (cfg.use_causal_mask && kv > q_row) {
            logits[kv] = -INFINITY;
            continue;
          }
          float dot = 0.0f;
          for (int d = 0; d < cfg.head_dim; ++d) {
            const float qv = __half2float(q[Offset4D(b, h, q_row, d, cfg.num_heads, cfg.seqlen_q, cfg.head_dim)]);
            const float kvv = __half2float(k[Offset4D(b, h, kv, d, cfg.num_heads, cfg.seqlen_kv, cfg.head_dim)]);
            dot += qv * kvv;
          }
          logits[kv] = dot * cfg.scale;
          m = std::max(m, logits[kv]);
        }

        float denom = 0.0f;
        for (int kv = 0; kv < cfg.seqlen_kv; ++kv) {
          denom += std::exp(logits[kv] - m);
        }

        for (int d = 0; d < cfg.head_dim; ++d) {
          float out = 0.0f;
          for (int kv = 0; kv < cfg.seqlen_kv; ++kv) {
            const float p = std::exp(logits[kv] - m) / std::max(denom, 1e-8f);
            const float vv = __half2float(v[Offset4D(b, h, kv, d, cfg.num_heads, cfg.seqlen_kv, cfg.head_dim)]);
            out += p * vv;
          }
          (*out_ref)[Offset4D(b, h, q_row, d, cfg.num_heads, cfg.seqlen_q, cfg.head_dim)] = out;
        }
      }
    }
  }
}

}  // namespace

int main() {
  int device_count = 0;
  cudaError_t st = cudaGetDeviceCount(&device_count);
  if (st != cudaSuccess || device_count <= 0) {
    std::cout << "No visible CUDA device. Build succeeded; runtime test skipped.\n";
    return 0;
  }

  pingpong::AttentionConfig cfg;
  cfg.batch = 1;
  cfg.num_heads = 2;
  cfg.seqlen_q = 16;
  cfg.seqlen_kv = 16;
  cfg.head_dim = 64;
  cfg.scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  cfg.use_causal_mask = true;

  const size_t elems_q = static_cast<size_t>(cfg.batch) * cfg.num_heads * cfg.seqlen_q * cfg.head_dim;
  const size_t elems_kv = static_cast<size_t>(cfg.batch) * cfg.num_heads * cfg.seqlen_kv * cfg.head_dim;

  std::vector<half> h_q(elems_q);
  std::vector<half> h_k(elems_kv);
  std::vector<half> h_v(elems_kv);
  std::vector<half> h_o(elems_q, __float2half(0.0f));

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  for (size_t i = 0; i < elems_q; ++i) h_q[i] = __float2half(dist(rng));
  for (size_t i = 0; i < elems_kv; ++i) h_k[i] = __float2half(dist(rng));
  for (size_t i = 0; i < elems_kv; ++i) h_v[i] = __float2half(dist(rng));

  half* d_q = nullptr;
  half* d_k = nullptr;
  half* d_v = nullptr;
  half* d_o = nullptr;

  cudaMalloc(&d_q, elems_q * sizeof(half));
  cudaMalloc(&d_k, elems_kv * sizeof(half));
  cudaMalloc(&d_v, elems_kv * sizeof(half));
  cudaMalloc(&d_o, elems_q * sizeof(half));

  cudaMemcpy(d_q, h_q.data(), elems_q * sizeof(half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_k, h_k.data(), elems_kv * sizeof(half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_v, h_v.data(), elems_kv * sizeof(half), cudaMemcpyHostToDevice);

  pingpong::AttentionTensors tensors;
  tensors.q = d_q;
  tensors.k = d_k;
  tensors.v = d_v;
  tensors.o = d_o;

  int device = 0;
  cudaGetDevice(&device);
  const pingpong::KernelPath path = pingpong::SelectKernelPath(device);
  std::cout << "Kernel path: " << pingpong::KernelPathName(path) << "\n";

  st = pingpong::LaunchPingPongAttention(cfg, tensors);
  if (st != cudaSuccess) {
    std::cerr << "Launch failed: " << cudaGetErrorString(st) << "\n";
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_o);
    return 1;
  }

  st = cudaDeviceSynchronize();
  if (st != cudaSuccess) {
    std::cerr << "Kernel execution failed: " << cudaGetErrorString(st) << "\n";
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_o);
    return 1;
  }

  cudaMemcpy(h_o.data(), d_o, elems_q * sizeof(half), cudaMemcpyDeviceToHost);

  std::vector<float> ref;
  ComputeReference(cfg, h_q, h_k, h_v, &ref);

  float max_abs_err = 0.0f;
  float mean_abs_err = 0.0f;
  for (size_t i = 0; i < elems_q; ++i) {
    const float got = __half2float(h_o[i]);
    const float err = std::fabs(got - ref[i]);
    max_abs_err = std::max(max_abs_err, err);
    mean_abs_err += err;
  }
  mean_abs_err /= static_cast<float>(elems_q);

  std::cout << std::fixed << std::setprecision(6)
            << "max_abs_err=" << max_abs_err << ", mean_abs_err=" << mean_abs_err << "\n";

  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_o);
  return 0;
}
