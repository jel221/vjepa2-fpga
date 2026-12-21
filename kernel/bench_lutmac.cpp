// Microbenchmark (v11 exploration, idea B): block dot products of int8 x int8 with the
// multipliers in LUTs (no DSPs), to measure LUT cost per MAC and the achievable clock.
// NPE processing elements, each a 32-lane dot of a broadcast activation beat with its own
// stationary weight beat, one dot per cycle per PE; FP32 conversion and accumulation as in
// the GEMM engine's PEs. Outputs are folded so nothing is optimised away.
//   UNIT=lutmac (bench.tcl): top lutmac_top
#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

#ifndef NPE
#define NPE 64
#endif
static const int L = 32;
typedef ap_uint<256> b8_t;      // 32 x int8

static int dot8_lut(b8_t a, b8_t w) {
#pragma HLS INLINE
  ap_int<21> s = 0;
  for (int k = 0; k < L; ++k) {
#pragma HLS UNROLL
    ap_int<8> x = a.range(8 * k + 7, 8 * k);
    ap_int<8> y = w.range(8 * k + 7, 8 * k);
    ap_int<16> pr = x * y;
#pragma HLS BIND_OP variable=pr op=mul impl=fabric
    s += pr;
  }
  return s;
}

extern "C" void lutmac_top(hls::stream<b8_t>& ain, hls::stream<b8_t>& win, hls::stream<ap_uint<32> >& out, int n) {
#pragma HLS INTERFACE axis port=ain
#pragma HLS INTERFACE axis port=win
#pragma HLS INTERFACE axis port=out
#pragma HLS INTERFACE s_axilite port=n
#pragma HLS INTERFACE s_axilite port=return
  static b8_t W[NPE];
#pragma HLS ARRAY_PARTITION variable=W complete
  static float acc[NPE][16];
#pragma HLS ARRAY_PARTITION variable=acc dim=1 complete
  for (int j = 0; j < NPE; ++j) {
#pragma HLS PIPELINE II=1
    W[j] = win.read();
  }
  for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter false
    b8_t a = ain.read();
    ap_uint<32> fold = 0;
    for (int j = 0; j < NPE; ++j) {
#pragma HLS UNROLL
      const int s = dot8_lut(a, W[j]);
      const float v = acc[j][i & 15] + (float)s;
      acc[j][i & 15] = v;
      union { float f; uint32_t u; } c;
      c.f = v;
      fold ^= c.u;
    }
    out.write(fold);
  }
}
