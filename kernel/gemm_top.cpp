// Standalone top for synthesising and testing the GEMM engine on its own.
#include "gemm.h"

extern "C" void gemm_top(const beat_t* a16, const beat_t* w, const beat_t* resid, beat_t* out, int rows, int rows_alloc, int K,
                         int N, int mode, int out_rows_alloc, int out_ld, int a_fp32, int d, int hd,
                         int nseg, int seg_stride) {
#pragma HLS INTERFACE m_axi port=a16 bundle=gmem0 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=w bundle=gmem1 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=resid bundle=gmem3 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=out bundle=gmem2 offset=slave depth=65536 max_write_burst_length=64 num_write_outstanding=16
#pragma HLS INTERFACE s_axilite port=a16 bundle=control
#pragma HLS INTERFACE s_axilite port=w bundle=control
#pragma HLS INTERFACE s_axilite port=resid bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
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
#pragma HLS INTERFACE s_axilite port=return bundle=control
  // test layout: segment g at beat g * seg_stride: its [N / nseg, K] FP32 rows, then its bias
  gemm::Params p;
  p.rows = rows; p.rows_alloc = rows_alloc; p.K = K; p.N = N; p.mode = mode; p.out_rows_alloc = out_rows_alloc;
  p.out_ld = out_ld; p.a_fp32 = a_fp32; p.d = d; p.hd = hd; p.seg_tiles = N / 32 / nseg;
  for (int g = 0; g < 3; ++g) {
    p.wseg[g] = g * seg_stride;
    p.bseg[g] = g * seg_stride + (N / nseg) * K / 16;
    p.oseg[g] = g * p.seg_tiles;
  }
  p.seg_n[0] = p.seg_n[1] = p.seg_n[2] = p.seg_tiles;
  p.a_keep = 0;
  p.stat_r0 = 0;
  p.a_cap = 0;
  gemm::run(a16, w, resid, out, p);
}
