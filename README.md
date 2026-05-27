# pingpong-v14

Standalone project for validating PingPong scheduling performance and the performance impact of combining PingPong scheduling with consumer-internal soft pipeline.

The project only keeps the `v14` kernel path and provides:
- correctness check against cuBLAS
- TFLOPS benchmark output
- optional Nsight Compute profiling command

## Directory Layout

- `kernels/matmul_v14.cuh`: v14 kernel implementation (PingPong + consumer soft pipeline)
- `src/v14_benchmark.cu`: standalone launcher, correctness check, and TFLOPS benchmark
- `Makefile`: build/run/profile entry
- `out/`: generated binaries and profiling reports

## Build

```bash
cd /home/baopeihua/pingpong
make bench
```

If you need a specific CUDA toolkit path:

```bash
make bench CUDA_HOME=/usr/local/cuda
```
- `EPILOGUE_STAGE` (default `0`, set `1`: bias + ReLu, set `2`: bias + ReLU + residual, set `3`: bias + ReLU + residual + GELU)

example:
make bench EPILOGUE_STAGE=3

## Run

```bash
./out/pingpong_v14_bench
# or
make run
```

## Runtime Options

Environment variables for quick experiments:

- `MATMUL_SIZE` (default `8192`)
- `MATMUL_REPEAT` (default `8`)
- `MATMUL_VERIFY` (default `1`, set `0` to skip correctness check)
- `MATMUL_BENCH_CUBLAS` (default `1`, set `0` to skip cuBLAS performance benchmark)

Example:

```bash
MATMUL_SIZE=8192 MATMUL_REPEAT=10 MATMUL_VERIFY=1 ./out/pingpong_v14_bench
```

## Profile (NCU)

```bash
make profile NCU=/usr/local/cuda/bin/ncu
```

This generates `out/ncu_v14.ncu-rep`.
