// Standalone top for synthesising and testing the attention engine on its own.
#include "attention.h"

extern "C" void attn_top(const beat_t* qkv_k, const beat_t* qkv_v, beat_t* out, int n, int q0, int nq, int d,
                         int hd, int rows_alloc, int out_rows_alloc, int p8, int kv_load) {
#pragma HLS INTERFACE m_axi port=qkv_k bundle=gmem0 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=qkv_v bundle=gmem1 offset=slave depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=out bundle=gmem2 offset=slave depth=65536 max_write_burst_length=64 num_write_outstanding=16
#pragma HLS INTERFACE s_axilite port=qkv_k bundle=control
#pragma HLS INTERFACE s_axilite port=qkv_v bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=q0 bundle=control
#pragma HLS INTERFACE s_axilite port=nq bundle=control
#pragma HLS INTERFACE s_axilite port=d bundle=control
#pragma HLS INTERFACE s_axilite port=hd bundle=control
#pragma HLS INTERFACE s_axilite port=rows_alloc bundle=control
#pragma HLS INTERFACE s_axilite port=out_rows_alloc bundle=control
#pragma HLS INTERFACE s_axilite port=p8 bundle=control
#pragma HLS INTERFACE s_axilite port=kv_load bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
  attn::Params p{n, q0, nq, d, hd, rows_alloc, out_rows_alloc, p8, 0, d / hd, kv_load};
  attn::run(qkv_k, qkv_v, out, p);
}
