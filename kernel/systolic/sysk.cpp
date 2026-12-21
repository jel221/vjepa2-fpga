// U55C test kernel around the systolic matrix-unit prototype: m_axi readers for A and W, the
// systolic unit (sys_top), and a writer that gathers one 32-value output row per cycle.
// Buffer layouts (512-bit beats):
//   W: 2 beats per block, column-major (column c, block k): {mantissas, exponent in bits 7:0}
//   A: 3 beats per row-pair beat in A order (pass, block, row pair): {m row 0, m row 1, {e1, e0}}
//   out: 2 beats (32 floats) per output row, in (pass, row-pair r, row i) order
#include "sys.h"

using namespace sys;

static void rd_w(const ap_uint<512>* W, hls::stream<WBeat>& w, int kb) {
  for (int i = 0; i < STN * kb; ++i) {
#pragma HLS PIPELINE II=2
#pragma HLS LOOP_TRIPCOUNT max=4096
    WBeat b;
    b.m = W[2 * i];
    b.e = (ap_int<8>)W[2 * i + 1].range(7, 0);
    w.write(b);
  }
}

static void rd_a(const ap_uint<512>* A, hls::stream<ABeat>& a, int kb, int passes) {
  for (int i = 0; i < passes * kb * SD; ++i) {
#pragma HLS PIPELINE II=3
#pragma HLS LOOP_TRIPCOUNT max=131072
    ABeat b;
    b.m[0] = A[3 * i];
    b.m[1] = A[3 * i + 1];
    const ap_uint<512> e = A[3 * i + 2];
    b.e[0] = (ap_int<8>)e.range(7, 0);
    b.e[1] = (ap_int<8>)e.range(15, 8);
    a.write(b);
  }
}

static void wr_out(hls::stream<float> o[STN], ap_uint<512>* out, int passes) {
  for (int i = 0; i < passes * SD * STM; ++i) {
#pragma HLS PIPELINE II=2
#pragma HLS LOOP_TRIPCOUNT max=2048
    ap_uint<512> lo, hi;
    for (int c = 0; c < STN; ++c) {
#pragma HLS UNROLL
      float v = o[c].read();
      uint32_t u;
      memcpy(&u, &v, 4);
      if (c < 16) lo.range(32 * c + 31, 32 * c) = u;
      else hi.range(32 * (c - 16) + 31, 32 * (c - 16)) = u;
    }
    out[2 * i] = lo;
    out[2 * i + 1] = hi;
  }
}

extern "C" void sysk(const ap_uint<512>* A, const ap_uint<512>* W, ap_uint<512>* out, int kb, int passes) {
#pragma HLS INTERFACE m_axi port=A bundle=gmem0 offset=slave depth=1 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=W bundle=gmem1 offset=slave depth=1 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=out bundle=gmem2 offset=slave depth=1 max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=A
#pragma HLS INTERFACE s_axilite port=W
#pragma HLS INTERFACE s_axilite port=out
#pragma HLS INTERFACE s_axilite port=kb
#pragma HLS INTERFACE s_axilite port=passes
#pragma HLS INTERFACE s_axilite port=return
#pragma HLS DATAFLOW
  hls::stream<ABeat> a_s("a_s");
  hls::stream<WBeat> w_s("w_s");
  hls::stream<float> o_s[STN];
#pragma HLS STREAM variable=a_s depth=4
#pragma HLS STREAM variable=w_s depth=4
#pragma HLS STREAM variable=o_s depth=64
  rd_w(W, w_s, kb);
  rd_a(A, a_s, kb, passes);
  sys_top(a_s, w_s, o_s, kb, passes);
  wr_out(o_s, out, passes);
}
