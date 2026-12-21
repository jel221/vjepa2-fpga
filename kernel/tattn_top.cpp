// Standalone top for synthesising and testing the unified-tile attention unit (v11).
#include "tile_attn.h"

extern "C" void tattn_top(const beat_t* qkv, beat_t* out, int n, int q0, int nq, int d, int hd, int p8,
                          int rows_alloc, int out_rows_alloc) {
#pragma HLS INTERFACE m_axi port=qkv bundle=gmem0 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=out bundle=gmem2 offset=slave depth=65536 max_write_burst_length=64 num_write_outstanding=16
#pragma HLS INTERFACE s_axilite port=qkv bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=q0 bundle=control
#pragma HLS INTERFACE s_axilite port=nq bundle=control
#pragma HLS INTERFACE s_axilite port=d bundle=control
#pragma HLS INTERFACE s_axilite port=hd bundle=control
#pragma HLS INTERFACE s_axilite port=p8 bundle=control
#pragma HLS INTERFACE s_axilite port=rows_alloc bundle=control
#pragma HLS INTERFACE s_axilite port=out_rows_alloc bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
  tattn::Params p{n, q0, nq, d, hd, p8, rows_alloc, out_rows_alloc, 0, d / hd};
  tattn::run(qkv, out, p);
}
