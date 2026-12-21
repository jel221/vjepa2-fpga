// Shared sizes, types and HBM layouts of the V-JEPA 2 kernel.
#pragma once
#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

typedef ap_uint<512> beat_t;        // one AXI beat: 64 bytes

// ---- GEMM engine geometry ----
// TM x TN processing elements, each a BLK-long block dot product per cycle.
#ifndef GEMM_TM
#define GEMM_TM 4
#endif
#ifndef GEMM_TN
#define GEMM_TN 32
#endif
static const int TM = GEMM_TM;      // A rows per cycle
static const int TN = GEMM_TN;      // output columns per tile (one column block)
static const int BLK = 32;          // block length = values per FP16 beat
static const int MBITS = 16;        // mantissa bits (v1: 16 everywhere)
static const int KB_MAX = 128;      // K <= 4096
static const int EB_MAX = 2;        // exponent beats per weight row: ceil(KB / 64)
static const int A_BEATS = 65536;   // on-chip A operand capacity (2M values: 2048 rows x K 1024)
static const int MS_MAX = 2048;     // rows per A super-tile

// ---- HBM activation layouts (all activations are blocked by 32 columns) ----
// FP16 tensor [rows, C]: beat index (cb * rows_alloc + row), 32 FP16 values of one row.
// FP32 tensor [rows, C]: beats 2 * (cb * rows_alloc + row) + {0, 1}, 16 FP32 values each.
//
// ---- Prepared weight stream of one linear layer W [N, K], bias [N] ----
// For each 32-row output tile t (rows 32t..32t+31):
//   2 beats  bias[32t .. 32t+31] as FP32
//   for j in 0..31:  KB beats of BFP16 mantissas (row 32t+j, block kb, 32 x int16)
//                    EB beats of block exponents (int8, block kb at byte kb % 64 of beat kb / 64)
// KB = K / 32, EB = ceil(KB / 64). See prepare_weights.py.
static inline int tile_beats(int KB) { return 2 + 32 * (KB + (KB + 63) / 64); }

// Epilogue modes
enum Epi { EPI_F16 = 0, EPI_GELU_F16 = 1, EPI_RESID = 2, EPI_F32_ROWMAJOR = 3, EPI_ROPE_F16 = 4, EPI_F32_BLK = 5 };

struct row32f { float v[32]; };

// ---- Row statistics of the FP32 residual stream (v9) ----
// The GEMM epilogue of every FP32 blocked output (EPI_RESID, EPI_F32_BLK) accumulates, per
// absolute row, the sum and the sum of squares of the values it writes; LayerNorm then needs
// only its normalising pass. Order (mirrored by spec_model.cpp row_stats): per 32-column tile
// four 8-lane trees ((z0 + z1) + (z2 + z3)) + ((z4 + z5) + (z6 + z7)), the tile sum is
// (q0 + q1) + (q2 + q3), tiles accumulate in column order.
static const int STAT_ROWS = 8192;
static float g_row_s1[STAT_ROWS], g_row_s2[STAT_ROWS];

inline float tree8(const float* v) {
#pragma HLS INLINE
  return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}
