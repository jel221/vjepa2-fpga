// Testbench-side single-tile wrappers for RTL co-simulation of tile_top (tile_cosim.tcl): the
// design file's tile_gemm_top / tile_attn_top are C-simulation only, and co-simulation needs
// the testbench itself to call the top function.
#include "tile.h"

extern "C" void tile_top(const beat_t* a, const beat_t* w, const beat_t* resid, beat_t* out, int op,
                         int rows, int rows_alloc, int K, int N, int mode, int out_rows_alloc, int out_ld, int a_fp32,
                         int d, int hd, int nseg, int seg_stride, int n, int q0, int nq, int p8);

extern "C" void cosim_gemm_top(const beat_t* a16, const beat_t* w, const beat_t* resid, beat_t* out, int rows,
                               int rows_alloc, int K, int N, int mode, int out_rows_alloc, int out_ld, int a_fp32,
                               int d, int hd, int nseg, int seg_stride) {
  tile_top(a16, w, resid, out, tile::OP_GEMM, rows, rows_alloc, K, N, mode, out_rows_alloc, out_ld, a_fp32, d, hd,
           nseg, seg_stride, 0, 0, 0, 0);
}

extern "C" void cosim_attn_top(const beat_t* qkv, beat_t* out, int n, int q0, int nq, int d, int hd, int p8,
                               int rows_alloc, int out_rows_alloc) {
  tile_top(qkv, qkv, qkv, out, tile::OP_ATTN, 0, rows_alloc, 32, 32, 0, out_rows_alloc, 0, 0, d, hd, 1, 0, n, q0,
           nq, p8);
}
