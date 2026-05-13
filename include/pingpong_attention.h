#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace pingpong {

enum class KernelPath {
  kFallback = 0,
  kHopperWarpSpecialized = 1,
};

struct AttentionConfig {
  int batch = 1;
  int num_heads = 1;
  int seqlen_q = 1;
  int seqlen_kv = 1;
  int head_dim = 64;
  float scale = 1.0f;
  bool use_causal_mask = false;
};

struct AttentionTensors {
  const half* q = nullptr;  // [B, H, Sq, D]
  const half* k = nullptr;  // [B, H, Sk, D]
  const half* v = nullptr;  // [B, H, Sk, D]
  half* o = nullptr;        // [B, H, Sq, D]
};

// Runtime architecture selection for caller-side logging/debugging.
KernelPath SelectKernelPath(int device_ordinal);
const char* KernelPathName(KernelPath path);

// Unified launcher. Uses Hopper kernel only when toolchain + runtime arch support it.
cudaError_t LaunchPingPongAttention(const AttentionConfig& cfg,
                                    const AttentionTensors& tensors,
                                    cudaStream_t stream = nullptr);

}  // namespace pingpong
