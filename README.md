# PingPong Attention Operator (Hopper-oriented)

This project implements a unified attention operator launcher with two execution paths:

- `hopper_warp_specialized` (target path):
  - Producer warp group + 2 consumer warp groups (pingpong between consumers)
  - Shared-memory stage pingpong across warp groups
  - Consumer-internal score double buffer
  - Online softmax state (`m/l/acc`) in consumer
- `fallback_ampere_compatible`:
  - Generic online-softmax attention kernel for functional validation on non-Hopper devices

## Files

- `include/pingpong_attention.h`: operator API and config
- `src/pingpong_attention.cu`: Hopper-oriented scheduler skeleton + fallback kernel + launcher
- `src/demo.cu`: runtime demo + CPU reference check

## Build

```bash
cmake -S . -B build
cmake --build build -j
```

## Run

```bash
./build/pingpong_demo
```

If no GPU is visible in your runtime environment, demo exits gracefully after printing a skip message.

## Notes on Hopper enablement

- Hopper fast path is compile-gated with `CUDART_VERSION >= 12000` and runtime-gated by `sm >= 90`.
- In this environment (CUDA 10.1), Hopper path is automatically disabled, and fallback path is used.
- To move toward real Hopper peak performance, replace score computation and producer loads with WGMMA/TMA implementations under the existing Hopper path scaffold.
