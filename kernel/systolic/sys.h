// Systolic matrix-unit prototype (feasibility study, not part of the final kernel).
//
// Same arithmetic as the tile's GEMM matrix unit (gemm::block_dot + FP32 accumulation): a
// STM x STN array of PEs, each PE one 32-element int16 x int16 block dot per cycle, scaled by the
// two block exponents (i2f_scaled, bit-identical to ldexp_fast((float)s, k)) and accumulated in
// FP32. What changes is the wiring:
//   - one dataflow process per PE column; A beats travel column to column through FIFOs
//     (neighbour links only, no broadcast of the A operand to all 32 columns);
//   - each column holds its own weight blocks (local memory, local address counter);
//   - weights are loaded through the same neighbour chain (column j keeps its blocks, forwards
//     the rest), so there is no 32-way distribution either;
//   - each column has its own controller (no global pipeline enable across the array).
// Rows: STM rows per beat, SD row pairs interleaved so each accumulator is updated every SD
// cycles (covers the FP add latency). Order of A beats: pass p, block k, row pair r.
#pragma once
#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>
#include <string.h>

namespace sys {

static const int SB = 32;        // block length (values per beat)
static const int STM = 2;        // A rows per beat
static const int STN = 32;       // PE columns
static const int SD = 16;        // row pairs per pass (accumulator depth)
static const int SKB_MAX = 128;  // blocks per row (K <= 4096)
static const int SHIFT = 2 * (16 - 2);

struct ABeat {
  ap_uint<512> m[STM];
  ap_int<8> e[STM];
};
struct WBeat {
  ap_uint<512> m;
  ap_int<8> e;
};

inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// exact ldexp_fast((float)s, k) for an N-bit signed s (copy of tile.h's i2f_scaled)
template <int N>
inline float i2f_scaled(ap_int<N> s, int k) {
#pragma HLS INLINE
  const int W = N < 26 ? 26 : N;
  const bool neg = s < 0;
  const ap_int<N + 1> sx = s;
  const ap_uint<W> m = (ap_uint<W>)(neg ? (ap_int<N + 1>)(-sx) : sx);
  const int lz = m.countLeadingZeros();
  const ap_uint<W> nm = m << lz;
  const ap_uint<24> mt = nm.range(W - 1, W - 24);
  const bool g = nm[W - 25];
  const bool st = nm.range(W - 26, 0) != 0;
  const bool rup = g && (st || mt[0]);
  const ap_uint<25> mr = (ap_uint<25>)mt + rup;
  const int e = 127 + (W - 1 - lz) + (int)mr[24] + k;
  const ap_uint<23> fr = mr[24] ? (ap_uint<23>)0 : (ap_uint<23>)mr.range(22, 0);
  const int ec = e >= 255 ? 254 : e;
  const uint32_t u = ((uint32_t)neg << 31) | ((uint32_t)(ec & 0xff) << 23) | (uint32_t)fr;
  return (m == 0 || e <= 0) ? 0.0f : u2f(u);
}

// 32-product integer block dot, exact (|sum| < 2^35)
inline ap_int<37> dot32(ap_uint<512> a, ap_uint<512> w) {
#pragma HLS INLINE
  ap_int<37> t = 0;
  for (int k = 0; k < SB; ++k) {
#pragma HLS UNROLL
    const ap_int<16> x = a.range(16 * k + 15, 16 * k);
    const ap_int<16> y = w.range(16 * k + 15, 16 * k);
    t += x * y;
  }
  return t;
}

// One PE column (every column forwards A and W; a sink consumes the end of the chain).
template <int J>
void col(hls::stream<ABeat>& ain, hls::stream<ABeat>& aout, hls::stream<WBeat>& win,
         hls::stream<WBeat>& wout, hls::stream<float>& out, int kb, int passes) {
  WBeat wm[SKB_MAX];
#pragma HLS BIND_STORAGE variable=wm type=ram_2p impl=bram
  float acc[STM][SD];
#pragma HLS ARRAY_PARTITION variable=acc dim=1 complete
load:
  for (int i = 0; i < (STN - J) * kb; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=4096
    const WBeat w = win.read();
    if (i < kb) wm[i] = w;
    else wout.write(w);
  }
pass:
  for (int p = 0; p < passes; ++p) {
#pragma HLS LOOP_TRIPCOUNT max=64
  mac:
    for (int t = 0; t < kb * SD; ++t) {
#pragma HLS PIPELINE II=1 style=frp
#pragma HLS LOOP_TRIPCOUNT max=2048
#pragma HLS DEPENDENCE variable=acc type=inter direction=RAW distance=16 dependent=true
      const int k = t / SD, r = t % SD;
      const ABeat a = ain.read();
      aout.write(a);
      const WBeat w = wm[k];
      for (int i = 0; i < STM; ++i) {
#pragma HLS UNROLL
        const ap_int<37> s = dot32(a.m[i], w.m);
        const float v = i2f_scaled<37>(s, (int)a.e[i] + (int)w.e - SHIFT);
        const float base = k == 0 ? 0.0f : acc[i][r];
        acc[i][r] = base + v;
      }
    }
  drain:
    for (int q = 0; q < SD * STM; ++q) {
#pragma HLS PIPELINE II=1
      out.write(acc[q % STM][q / STM]);
    }
  }
}

}  // namespace sys

// top function (global: HLS cannot use a namespaced top)
void sys_top(hls::stream<sys::ABeat>& a_in, hls::stream<sys::WBeat>& w_in,
             hls::stream<float> out[sys::STN], int kb, int passes);
