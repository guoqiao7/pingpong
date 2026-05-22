CUDA_HOME ?= /usr/local/cuda
OUT_DIR := out
TARGET := pingpong_v14_bench

NVCC := $(CUDA_HOME)/bin/nvcc
NVCC_FLAGS := -std=c++17 -O3 -DNDEBUG -w
NVCC_FLAGS += -I$(CUDA_HOME)/cuda_cudart/include -I$(CUDA_HOME)/cuda_cccl/include -I$(CUDA_HOME)/libcublas/include
NVCC_FLAGS += --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
NVCC_FLAGS += -Xcompiler=-fPIE -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing
NVCC_FLAGS += -arch=sm_90a
EPILOGUE_STAGE ?= 0
NVCC_FLAGS += -DMATMUL14_EPILOGUE_STAGE=$(EPILOGUE_STAGE)

LDFLAGS := -L$(CUDA_HOME)/libcublas/targets/x86_64-linux/lib
LDFLAGS += -L$(CUDA_HOME)/cuda_cudart/targets/x86_64-linux/lib
LDFLAGS += -lcublas -lcuda

SRC := src/v14_benchmark.cu
BIN := $(OUT_DIR)/$(TARGET)

all: bench

bench: $(BIN)

$(BIN): $(SRC) kernels/matmul_v14.cuh
	mkdir -p $(OUT_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(LDFLAGS) -lineinfo -o $@

run: bench
	$(BIN)

# Example: make profile NCU=/usr/local/cuda/bin/ncu
NCU ?= $(CUDA_HOME)/bin/ncu
profile: bench
	TMPDIR=$(CURDIR)/$(OUT_DIR)/tmp_ncu $(NCU) --target-processes all \
	  --clock-control none --cache-control none \
	  --section LaunchStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis \
	  --kernel-name-base demangled --kernel-name "regex:.*matmulKernel14.*" \
	  -o $(OUT_DIR)/ncu_v14 $(BIN)

clean:
	rm -rf $(OUT_DIR)

.PHONY: all bench run profile clean
