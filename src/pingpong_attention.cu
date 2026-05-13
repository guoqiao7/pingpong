#include "pingpong_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace pingpong {
namespace {

constexpr int kWarpSize = 32;
constexpr int kFallbackThreads = 256;
#if CUDART_VERSION >= 12000
constexpr int kHopperThreads = 384;          // 3 warp groups
constexpr int kWarpGroupSize = 128;
constexpr int kHopperTileN = 32;             // KV tile along sequence
constexpr int kHopperMaxHeadDim = 128;       // Hopper fast path limit for this implementation
#endif

__host__ __device__ inline int64_t Offset4D(int b, int h, int s, int d,
                                             int num_heads, int seq, int dim) {
  return ((static_cast<int64_t>(b) * num_heads + h) * seq + s) * dim + d;
}

__device__ inline float WarpReduceSum(float val) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ inline float BlockReduceSum(float val, float* warp_sums) {
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  const int warps = blockDim.x / kWarpSize;

  val = WarpReduceSum(val);
  if (lane == 0) {
    warp_sums[warp] = val;
  }
  __syncthreads();

  float out = 0.0f;
  if (threadIdx.x < warps) {
    out = warp_sums[threadIdx.x];
  }
  if (warp == 0) {
    out = WarpReduceSum(out);
  }
  return out;
}

__global__ void FallbackOnlineAttentionKernel(AttentionConfig cfg, AttentionTensors tensors) {
  const int q_row = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  if (q_row >= cfg.seqlen_q) {
    return;
  }

  __shared__ float warp_sums[kFallbackThreads / kWarpSize];
  __shared__ float ctrl_m;
  __shared__ float ctrl_l;
  __shared__ float ctrl_alpha;
  __shared__ float ctrl_p;

  const int d = threadIdx.x;
  float acc = 0.0f;

  if (threadIdx.x == 0) {
    ctrl_m = -INFINITY;
    ctrl_l = 0.0f;
    ctrl_alpha = 1.0f;
    ctrl_p = 0.0f;
  }
  __syncthreads();

  for (int kv = 0; kv < cfg.seqlen_kv; ++kv) {
    float partial = 0.0f;
    if (d < cfg.head_dim) {
      const float qv = __half2float(tensors.q[Offset4D(b, h, q_row, d, cfg.num_heads, cfg.seqlen_q, cfg.head_dim)]);
      const float kvv = __half2float(tensors.k[Offset4D(b, h, kv, d, cfg.num_heads, cfg.seqlen_kv, cfg.head_dim)]);
      partial = qv * kvv;
    }

    const float dot = BlockReduceSum(partial, warp_sums);

    if (threadIdx.x == 0) {
      float score = dot * cfg.scale;
      if (cfg.use_causal_mask && kv > q_row) {
        score = -INFINITY;
      }

      const float m_old = ctrl_m;
      const float l_old = ctrl_l;
      const float m_new = fmaxf(m_old, score);
      float alpha = 0.0f;
      if (m_old != -INFINITY) {
        alpha = expf(m_old - m_new);
      }
      const float p = expf(score - m_new);

      ctrl_m = m_new;
      ctrl_l = l_old * alpha + p;
      ctrl_alpha = alpha;
      ctrl_p = p;
    }
    __syncthreads();

    if (d < cfg.head_dim) {
      const float vv = __half2float(tensors.v[Offset4D(b, h, kv, d, cfg.num_heads, cfg.seqlen_kv, cfg.head_dim)]);
      acc = acc * ctrl_alpha + ctrl_p * vv;
    }
    __syncthreads();
  }

  if (d < cfg.head_dim) {
    const float out = acc / fmaxf(ctrl_l, 1e-8f);
    tensors.o[Offset4D(b, h, q_row, d, cfg.num_heads, cfg.seqlen_q, cfg.head_dim)] = __float2half_rn(out);
  }
}

#if CUDART_VERSION >= 12000

struct HopperShared {
  half k_stage[2][kHopperTileN][kHopperMaxHeadDim];
  half v_stage[2][kHopperTileN][kHopperMaxHeadDim];
  float score_stage[2][2][kHopperTileN];  // [consumer_id][double_buffer][tile_slot]
  int score_ready[2][2];
  int stage_full[2];
  int stage_empty[2];
  int stage_consumed[2];
};

__device__ inline void ProducerLoadTile(const AttentionConfig& cfg,
                                        const AttentionTensors& tensors,
                                        HopperShared* smem,
                                        int b,
                                        int h,
                                        int tile_idx,
                                        int lane_in_wg) {
  const int stage = tile_idx & 1;

  while (atomicAdd(&smem->stage_empty[stage], 0) == 0) {
  }

  const int tile_base = tile_idx * kHopperTileN;
  const int elems = kHopperTileN * cfg.head_dim;
  for (int linear = lane_in_wg; linear < elems; linear += kWarpGroupSize) {
    const int t = linear / cfg.head_dim;
    const int d = linear % cfg.head_dim;
    const int kv = tile_base + t;

    half kval = __float2half(0.0f);
    half vval = __float2half(0.0f);
    if (kv < cfg.seqlen_kv) {
      kval = tensors.k[Offset4D(b, h, kv, d, cfg.num_heads, cfg.seqlen_kv, cfg.head_dim)];
      vval = tensors.v[Offset4D(b, h, kv, d, cfg.num_heads, cfg.seqlen_kv, cfg.head_dim)];
    }

    smem->k_stage[stage][t][d] = kval;
    smem->v_stage[stage][t][d] = vval;
  }

  __threadfence_block();
  if (lane_in_wg == 0) {
    atomicExch(&smem->stage_consumed[stage], 0);
    atomicExch(&smem->stage_full[stage], 1);
    atomicExch(&smem->stage_empty[stage], 0);
  }
}

__device__ inline void ConsumerComputeScoreTile(const AttentionConfig& cfg,
                                                const AttentionTensors& tensors,
                                                HopperShared* smem,
                                                int b,
                                                int h,
                                                int q_row,
                                                int consumer_id,
                                                int tile_idx,
                                                int score_buf,
                                                int lane_in_wg,
                                                int warp_in_wg) {
  if (q_row >= cfg.seqlen_q) {
    return;
  }

  const int stage = tile_idx & 1;
  while (atomicAdd(&smem->stage_full[stage], 0) == 0) {
  }

  if (lane_in_wg == 0) {
    atomicExch(&smem->score_ready[consumer_id][score_buf], 0);
  }

  // Warp0 writes score buffer; other warps are idle placeholders for future WGMMA split.
  if (warp_in_wg == 0) {
    const int lane = lane_in_wg & 31;
    for (int t = lane; t < kHopperTileN; t += 32) {
      const int kv = tile_idx * kHopperTileN + t;
      float dot = 0.0f;
      if (kv < cfg.seqlen_kv) {
        for (int d = 0; d < cfg.head_dim; ++d) {
          const float qv = __half2float(tensors.q[Offset4D(b, h, q_row, d, cfg.num_heads, cfg.seqlen_q, cfg.head_dim)]);
          const float kvv = __half2float(smem->k_stage[stage][t][d]);
          dot += qv * kvv;
        }
      }
      smem->score_stage[consumer_id][score_buf][t] = dot * cfg.scale;
    }
  }

  __threadfence_block();
  if (lane_in_wg == 0) {
    atomicExch(&smem->score_ready[consumer_id][score_buf], 1);
  }
  while (atomicAdd(&smem->score_ready[consumer_id][score_buf], 0) == 0) {
  }
}

__device__ inline void ConsumerApplySoftPipelineTile(const AttentionConfig& cfg,
                                                     const AttentionTensors& tensors,
                                                     HopperShared* smem,
                                                     int b,
                                                     int h,
                                                     int q_row,
                                                     int consumer_id,
                                                     int tile_idx,
                                                     int score_buf,
                                                     int lane_in_wg,
                                                     float* m,
                                                     float* l,
                                                     float* acc_scalar) {
  if (q_row >= cfg.seqlen_q) {
    return;
  }

  const int stage = tile_idx & 1;
  const int lane = lane_in_wg;

  for (int t = 0; t < kHopperTileN; ++t) {
    const int kv = tile_idx * kHopperTileN + t;
    if (kv >= cfg.seqlen_kv) {
      break;
    }

    float score = smem->score_stage[consumer_id][score_buf][t];
    if (cfg.use_causal_mask && kv > q_row) {
      score = -INFINITY;
    }

    const float m_new = fmaxf(*m, score);
    float alpha = 0.0f;
    if (*m != -INFINITY) {
      alpha = expf(*m - m_new);
    }
    const float p = expf(score - m_new);
    *l = (*l) * alpha + p;
    *m = m_new;

    if (lane < cfg.head_dim) {
      const float vv = __half2float(smem->v_stage[stage][t][lane]);
      *acc_scalar = (*acc_scalar) * alpha + p * vv;
    }
  }

  if (lane_in_wg == 0) {
    const int prev = atomicAdd(&smem->stage_consumed[stage], 1);
    if (prev == 1) {
      atomicExch(&smem->stage_empty[stage], 1);
      atomicExch(&smem->stage_full[stage], 0);
    }
  }
}

__device__ inline void ConsumerReleaseTileOnly(HopperShared* smem, int tile_idx, int lane_in_wg) {
  const int stage = tile_idx & 1;
  while (atomicAdd(&smem->stage_full[stage], 0) == 0) {
  }
  if (lane_in_wg == 0) {
    const int prev = atomicAdd(&smem->stage_consumed[stage], 1);
    if (prev == 1) {
      atomicExch(&smem->stage_empty[stage], 1);
      atomicExch(&smem->stage_full[stage], 0);
    }
  }
}

__global__ void HopperPingPongAttentionKernel(AttentionConfig cfg, AttentionTensors tensors) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  HopperShared* smem = reinterpret_cast<HopperShared*>(shared_raw);

  const int tid = threadIdx.x;
  const int wg_id = tid / kWarpGroupSize;        // 0 producer, 1 consumer0, 2 consumer1
  const int lane_in_wg = tid % kWarpGroupSize;
  const int warp_in_wg = lane_in_wg / kWarpSize;

  const int b = blockIdx.z;
  const int h = blockIdx.y;
  const int q_tile = blockIdx.x * 2;
  const int q_row = q_tile + (wg_id - 1);

  if (tid == 0) {
    smem->score_ready[0][0] = 0;
    smem->score_ready[0][1] = 0;
    smem->score_ready[1][0] = 0;
    smem->score_ready[1][1] = 0;
    smem->stage_full[0] = 0;
    smem->stage_full[1] = 0;
    smem->stage_empty[0] = 1;
    smem->stage_empty[1] = 1;
    smem->stage_consumed[0] = 0;
    smem->stage_consumed[1] = 0;
  }
  __syncthreads();

  const int num_tiles = (cfg.seqlen_kv + kHopperTileN - 1) / kHopperTileN;

  if (wg_id == 0) {
    for (int tile = 0; tile < num_tiles; ++tile) {
      ProducerLoadTile(cfg, tensors, smem, b, h, tile, lane_in_wg);
    }
    return;
  }

  // Consumer-local online softmax state.
  float m = -INFINITY;
  float l = 0.0f;
  float acc_scalar = 0.0f;

  const int consumer_id = wg_id - 1;
  if (q_row >= cfg.seqlen_q) {
    for (int tile = 0; tile < num_tiles; ++tile) {
      ConsumerReleaseTileOnly(smem, tile, lane_in_wg);
    }
    return;
  }

  if (num_tiles > 0) {
    ConsumerComputeScoreTile(cfg, tensors, smem, b, h, q_row, consumer_id, 0, 0, lane_in_wg, warp_in_wg);
  }

  // Steady-state soft pipeline with score double buffer inside each consumer.
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int curr_buf = tile & 1;
    const int next_tile = tile + 1;
    const int next_buf = next_tile & 1;

    if (next_tile < num_tiles) {
      ConsumerComputeScoreTile(cfg, tensors, smem, b, h, q_row, consumer_id, next_tile, next_buf,
                               lane_in_wg, warp_in_wg);
    }

    ConsumerApplySoftPipelineTile(cfg, tensors, smem, b, h, q_row, consumer_id, tile, curr_buf,
                                  lane_in_wg, &m, &l, &acc_scalar);
  }

  if (q_row < cfg.seqlen_q && lane_in_wg < cfg.head_dim) {
    const float out = acc_scalar / fmaxf(l, 1e-8f);
    tensors.o[Offset4D(b, h, q_row, lane_in_wg, cfg.num_heads, cfg.seqlen_q, cfg.head_dim)] =
        __float2half_rn(out);
  }
}

#endif  // CUDART_VERSION >= 12000

#if CUDART_VERSION >= 12000
bool HasHopperRuntime(int device_ordinal) {
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, device_ordinal) != cudaSuccess) {
    return false;
  }
  return prop.major >= 9;
}
#endif

}  // namespace

KernelPath SelectKernelPath(int device_ordinal) {
#if CUDART_VERSION >= 12000
  if (HasHopperRuntime(device_ordinal)) {
    return KernelPath::kHopperWarpSpecialized;
  }
#endif
  (void)device_ordinal;
  return KernelPath::kFallback;
}

const char* KernelPathName(KernelPath path) {
  switch (path) {
    case KernelPath::kHopperWarpSpecialized:
      return "hopper_warp_specialized";
    case KernelPath::kFallback:
    default:
      return "fallback_ampere_compatible";
  }
}

cudaError_t LaunchPingPongAttention(const AttentionConfig& cfg,
                                    const AttentionTensors& tensors,
                                    cudaStream_t stream) {
  if (!tensors.q || !tensors.k || !tensors.v || !tensors.o) {
    return cudaErrorInvalidDevicePointer;
  }
  if (cfg.batch <= 0 || cfg.num_heads <= 0 || cfg.seqlen_q <= 0 || cfg.seqlen_kv <= 0 || cfg.head_dim <= 0) {
    return cudaErrorInvalidValue;
  }

  int device = 0;
  cudaError_t st = cudaGetDevice(&device);
  if (st != cudaSuccess) {
    return st;
  }

  const KernelPath path = SelectKernelPath(device);

#if CUDART_VERSION >= 12000
  if (path == KernelPath::kHopperWarpSpecialized) {
    if (cfg.head_dim > kHopperMaxHeadDim) {
      return cudaErrorInvalidValue;
    }
    dim3 grid((cfg.seqlen_q + 1) / 2, cfg.num_heads, cfg.batch);
    dim3 block(kHopperThreads);
    const size_t smem_size = sizeof(HopperShared);
    HopperPingPongAttentionKernel<<<grid, block, smem_size, stream>>>(cfg, tensors);
    return cudaGetLastError();
  }
#endif

  if (cfg.head_dim > kFallbackThreads) {
    return cudaErrorNotSupported;
  }

  dim3 grid(cfg.seqlen_q, cfg.num_heads, cfg.batch);
  dim3 block(kFallbackThreads);
  FallbackOnlineAttentionKernel<<<grid, block, 0, stream>>>(cfg, tensors);
  return cudaGetLastError();
}

}  // namespace pingpong
