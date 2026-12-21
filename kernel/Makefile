# C++ builds of the bit-level model and the C-simulation testbenches (g++ against the
# Vitis HLS headers). Outputs go to OUT (default: out/csim).
#   make            build everything
#   make test       run the GEMM engine testbench
# -ffp-contract=off: never fuse a*b+c into an FMA, matching the hardware's separate
# FP32 multiply and add, so the model and the kernel round identically.
HLS_INC ?= /opt/xilinx/2025.2/Vitis/include
OUT ?= $(abspath out/csim)
CXXFLAGS = -std=c++17 -O2 -ffp-contract=off -Wall -Wno-unknown-pragmas -Wno-unused-label -I$(HLS_INC)
HDRS = arith.h config.h gemm.h erf_table.h rope_table.h

all: $(OUT)/spec_model $(OUT)/tb_gemm $(OUT)/tb_attn $(OUT)/tb_vjepa2

$(OUT)/spec_model: spec_model.cpp spec_ops.h arith.h erf_table.h | $(OUT)
	$(CXX) $(CXXFLAGS) -O3 -march=native -fopenmp -o $@ spec_model.cpp

$(OUT)/tb_gemm: tb_gemm.cpp gemm_top.cpp spec_ops.h rope_table.h $(HDRS) | $(OUT)
	$(CXX) $(CXXFLAGS) -o $@ tb_gemm.cpp gemm_top.cpp

$(OUT):
	mkdir -p $@

test: $(OUT)/tb_gemm
	$(OUT)/tb_gemm

.PHONY: all test test-attn

$(OUT)/tb_attn: tb_attn.cpp attn_top.cpp attention.h spec_ops.h $(HDRS) | $(OUT)
	$(CXX) $(CXXFLAGS) -o $@ tb_attn.cpp attn_top.cpp

test-attn: $(OUT)/tb_attn
	$(OUT)/tb_attn

$(OUT)/tb_vjepa2: tb_vjepa2.cpp vjepa2.cpp units.h attention.h weight_offsets.h $(HDRS) | $(OUT)
	$(CXX) $(CXXFLAGS) -O3 -o $@ tb_vjepa2.cpp vjepa2.cpp
