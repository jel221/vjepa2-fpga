// Synthesis tops for the specialised tiles (v11 heterogeneous option): attention-only
// (tile_attn_only_top: run<0, ATT, no GEMM>) and GEMM-only (tile_gemm_only_top).
#include "tile.h"

#define TILE_PORTS                                                                                                   \
  _Pragma("HLS INTERFACE m_axi port=a bundle=gmem0 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16") \
  _Pragma("HLS INTERFACE m_axi port=w bundle=gmem1 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16") \
  _Pragma("HLS INTERFACE m_axi port=resid bundle=gmem3 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16") \
  _Pragma("HLS INTERFACE m_axi port=out bundle=gmem2 offset=slave depth=65536 max_write_burst_length=64 num_write_outstanding=16") \
  _Pragma("HLS INTERFACE s_axilite port=return bundle=control")

extern "C" void tile_attn_only_top(const beat_t* a, const beat_t* w, const beat_t* resid, beat_t* out, int n, int q0,
                                   int nq, int d, int hd, int p8, int rows_alloc, int out_rows_alloc) {
  TILE_PORTS
  tile::Params pp;
  pp.op = tile::OP_ATTN;
  pp.sto = 0;
  pp.g.rows = 0; pp.g.rows_alloc = rows_alloc; pp.g.K = 32; pp.g.N = 32; pp.g.mode = 0; pp.g.out_rows_alloc = 0;
  pp.g.out_ld = 0; pp.g.a_fp32 = 0; pp.g.d = d; pp.g.hd = hd; pp.g.seg_tiles = 1; pp.g.seg_n[0] = pp.g.seg_n[1] = pp.g.seg_n[2] = 1; pp.g.a_keep = 0; pp.g.stat_r0 = 0;
  pp.g.a_cap = tile::A_CAP;
  for (int g = 0; g < 3; ++g) { pp.g.wseg[g] = 0; pp.g.bseg[g] = 0; pp.g.oseg[g] = 0; }
  pp.a.n = n; pp.a.q0 = q0; pp.a.nq = nq; pp.a.d = d; pp.a.hd = hd; pp.a.p8 = p8;
  pp.a.rows_alloc = rows_alloc; pp.a.out_rows_alloc = out_rows_alloc; pp.a.h0 = 0; pp.a.h1 = d / hd;
  tile::run<0, true, false, false>(a, w, resid, out, out, pp);
}

extern "C" void tile_gemm_only_top(const beat_t* a, const beat_t* w, const beat_t* resid, beat_t* out, int rows,
                                   int rows_alloc, int K, int N, int mode, int out_rows_alloc, int out_ld, int a_fp32,
                                   int d, int hd) {
  TILE_PORTS
  tile::Params pp;
  pp.op = tile::OP_GEMM;
  pp.sto = 1;
  gemm::Params& p = pp.g;
  p.rows = rows; p.rows_alloc = rows_alloc; p.K = K; p.N = N; p.mode = mode; p.out_rows_alloc = out_rows_alloc;
  p.out_ld = out_ld; p.a_fp32 = a_fp32; p.d = d; p.hd = hd; p.seg_tiles = N / 32; p.seg_n[0] = p.seg_n[1] = p.seg_n[2] = N / 32;
  for (int g = 0; g < 3; ++g) { p.wseg[g] = 0; p.bseg[g] = (N / 3) * K / 16; p.oseg[g] = 0; }
  p.a_keep = 0; p.stat_r0 = 0; p.a_cap = tile::A_CAP;
  pp.a.n = 0; pp.a.q0 = 0; pp.a.nq = 0; pp.a.d = 32; pp.a.hd = 32; pp.a.p8 = 0; pp.a.rows_alloc = rows_alloc;
  pp.a.out_rows_alloc = out_rows_alloc; pp.a.h0 = 0; pp.a.h1 = 0;
  tile::run<0, false, false, true>(a, w, resid, out, out, pp);
}
