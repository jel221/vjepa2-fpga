// Standalone top for synthesising and testing one unified tile (v11): GEMM and attention on
// one matrix unit. tile_gemm_top / tile_attn_top have the signatures of gemm_top / tattn_top,
// so tb_gemm.cpp and tb_tattn.cpp test the tile unchanged (-Dgemm_top=tile_gemm_top, ...).
#include "tile.h"
#ifndef TT_ATT
#define TT_ATT 1
#endif
#ifndef TT_FAB
#define TT_FAB 0
#endif
#ifndef TT_GEM
#define TT_GEM 1
#endif

extern "C" void tile_top(const beat_t* a, const beat_t* w, const beat_t* resid, beat_t* out, int op,
                         int rows, int rows_alloc, int K, int N, int mode, int out_rows_alloc, int out_ld, int a_fp32,
                         int d, int hd, int nseg, int seg_stride, int n, int q0, int nq, int p8) {
#pragma HLS INTERFACE m_axi port=a bundle=gmem0 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=w bundle=gmem1 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=resid bundle=gmem3 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=out bundle=gmem2 offset=slave depth=65536 max_write_burst_length=64 num_write_outstanding=16
#pragma HLS INTERFACE s_axilite port=a bundle=control
#pragma HLS INTERFACE s_axilite port=w bundle=control
#pragma HLS INTERFACE s_axilite port=resid bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=op bundle=control
#pragma HLS INTERFACE s_axilite port=rows bundle=control
#pragma HLS INTERFACE s_axilite port=rows_alloc bundle=control
#pragma HLS INTERFACE s_axilite port=K bundle=control
#pragma HLS INTERFACE s_axilite port=N bundle=control
#pragma HLS INTERFACE s_axilite port=mode bundle=control
#pragma HLS INTERFACE s_axilite port=out_rows_alloc bundle=control
#pragma HLS INTERFACE s_axilite port=out_ld bundle=control
#pragma HLS INTERFACE s_axilite port=a_fp32 bundle=control
#pragma HLS INTERFACE s_axilite port=d bundle=control
#pragma HLS INTERFACE s_axilite port=hd bundle=control
#pragma HLS INTERFACE s_axilite port=nseg bundle=control
#pragma HLS INTERFACE s_axilite port=seg_stride bundle=control
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=q0 bundle=control
#pragma HLS INTERFACE s_axilite port=nq bundle=control
#pragma HLS INTERFACE s_axilite port=p8 bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
  tile::Params pp;
  pp.op = op;
  gemm::Params& p = pp.g;
  p.rows = op == tile::OP_GEMM ? rows : 0;
  p.rows_alloc = rows_alloc; p.K = K; p.N = N; p.mode = mode; p.out_rows_alloc = out_rows_alloc;
  p.out_ld = out_ld; p.a_fp32 = a_fp32; p.d = d; p.hd = hd; p.seg_tiles = N / 32 / nseg;
  for (int g = 0; g < 3; ++g) {
    p.wseg[g] = g * seg_stride;
    p.bseg[g] = g * seg_stride + (N / nseg) * K / 16;
    p.oseg[g] = g * p.seg_tiles;
  }
  p.seg_n[0] = p.seg_n[1] = p.seg_n[2] = p.seg_tiles;
  p.a_keep = 0;
  p.stat_r0 = 0;
  p.a_cap = tile::A_CAP;
  pp.a.n = n; pp.a.q0 = q0; pp.a.nq = nq; pp.a.d = d; pp.a.hd = hd; pp.a.p8 = p8;
  pp.a.rows_alloc = rows_alloc; pp.a.out_rows_alloc = out_rows_alloc;
  pp.a.h0 = 0; pp.a.h1 = op == tile::OP_ATTN ? d / hd : 0;
  pp.sto = 0;
  // TT_ATT / TT_FAB / TT_GEM: the tile configuration (default: attention + GEMM, DSP FP32); e.g. the
  // kernel's attention tile is TT_ATT=1 TT_FAB=1 TT_GEM=0
  tile::run<0, TT_ATT != 0, TT_FAB != 0, TT_GEM != 0>(a, w, resid, out, out, pp);
}

#ifndef __SYNTHESIS__
extern "C" void tile_gemm_top(const beat_t* a16, const beat_t* w, const beat_t* resid, beat_t* out, int rows,
                              int rows_alloc, int K, int N, int mode, int out_rows_alloc, int out_ld, int a_fp32,
                              int d, int hd, int nseg, int seg_stride) {
  tile_top(a16, w, resid, out, tile::OP_GEMM, rows, rows_alloc, K, N, mode, out_rows_alloc, out_ld, a_fp32, d, hd,
           nseg, seg_stride, 0, 0, 0, 0);
}

extern "C" void tile_attn_top(const beat_t* qkv, beat_t* out, int n, int q0, int nq, int d, int hd, int p8,
                              int rows_alloc, int out_rows_alloc) {
  tile_top(qkv, qkv, qkv, out, tile::OP_ATTN, 0, rows_alloc, 32, 32, 0, out_rows_alloc, 0, 0, d, hd, 1, 0, n, q0,
           nq, p8);
}
#endif
