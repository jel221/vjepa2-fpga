// Block-floating-point GEMM engine: out = epilogue(quant(A16) . W^T + bias).
//
// A16: FP16 activations [rows, K] in the 32-column blocked layout (config.h), quantised to
// BFP16 on load. W: prepared weight stream (config.h). Three dataflow processes:
//
//   w_reader  --ws-->  compute  --res[TM], bias-->  epilogue
//
// compute holds an A super-tile (Ms rows x K) in URAM and one 32-row weight tile in a
// ping-pong buffer that it refills from `ws` while it computes (one beat per cycle), so
// weight loading is hidden. For each tile it runs KB x Ms/TM cycles of TM x TN block dot
// products (kb outer, so consecutive cycles accumulate into different rows and the FP32
// adder latency never stalls the pipeline), then streams the finished rows to the epilogue,
// which overlaps with the next tile.
#pragma once
#include "arith.h"
#include "rope_table.h"
#include "config.h"
#include "utils/x_hls_utils.h"   // ::reg (forced pipeline register)

namespace gemm {

// ---------------------------------------------------------------- arithmetic
inline float ldexp_fast(float f, int k) {
#pragma HLS INLINE
  uint32_t u = arith::f2u(f);
  int e = (int)((u >> 23) & 0xff);
  if (e == 0) return 0.0f;
  e += k;
  if (e <= 0) return 0.0f;
  if (e >= 255) e = 254;
  return arith::u2f((u & 0x807fffffu) | ((uint32_t)e << 23));
}

// One block dot product: sum(qa * qw) * 2^(ea + ew - 2 (M - 2)), exact integer sum.
// Timing (v10t): the 32 products are summed as four 8-product groups, each group sum and
// the total registered (::reg from x_hls_utils.h), so the long multi-SLR routes of the PE array end at a
// register instead of continuing into the next adder stage. Integer sums are exact, so
// the grouping does not change any result.
inline float block_dot(beat_t a, beat_t w, int ea, int ew) {
#pragma HLS INLINE
  ap_int<35> part[4];   // |8 products| <= 8 * 2^30
#pragma HLS ARRAY_PARTITION variable=part complete
  for (int g = 0; g < 4; ++g) {
#pragma HLS UNROLL
    ap_int<35> t = 0;
    for (int k = 8 * g; k < 8 * g + 8; ++k) {
#pragma HLS UNROLL
      ap_int<16> x = a.range(16 * k + 15, 16 * k);
      ap_int<16> y = w.range(16 * k + 15, 16 * k);
      t += x * y;
    }
    part[g] = ::reg(t);
  }
  const ap_int<38> s = ::reg((ap_int<38>)((ap_int<36>)(part[0] + part[1]) + (ap_int<36>)(part[2] + part[3])));
  if (ea == arith::EXP_NONE || ew == arith::EXP_NONE || s == 0) return 0.0f;
  float f = (float)(long long)s;            // exact integer, rounded to FP32 (RNE)
  return ldexp_fast(f, ea + ew - 2 * (MBITS - 2));
}

// FP16 beat (32 values) -> 32 x int16 BFP mantissas + shared exponent.
inline int quant_f16_beat(beat_t in, beat_t& out) {
#pragma HLS INLINE
  float x[BLK];
  uint32_t amax = 0;
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    x[k] = arith::f16_to_f32((uint16_t)in.range(16 * k + 15, 16 * k));
    uint32_t a = arith::f2u(x[k]) & 0x7fffffffu;
    if (a > amax) amax = a;
  }
  int e = arith::ilog2(arith::u2f(amax));
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    out.range(16 * k + 15, 16 * k) = (ap_int<16>)arith::quant_mant<MBITS>(x[k], e);
  }
  return e;
}

// ---------------------------------------------------------------- parameters
struct Params {
  int rows;        // A rows (M)
  int rows_alloc;  // row stride of A16's column blocks
  int K, N;        // reduction and output sizes (multiples of 32)
  int mode;        // Epi
  int out_rows_alloc;   // row stride of the output's column blocks (blocked layouts)
  int out_ld;           // row length in floats for EPI_F32_ROWMAJOR
  int a_fp32;           // A is FP32 blocked (2 beats per block) instead of FP16
  int d, hd;            // EPI_ROPE_F16: model width and head dim (columns < 2d are q, k)
  // Weights in the standard FP32 layout (weights.bin), beat offsets from the W pointer.
  // Output columns are up to 3 consecutive segments of seg_tiles 32-row tiles each (the
  // fused q/k/v projection reads three tensors); segment g: W rows at wseg[g] ([N_g, K]
  // row-major FP32), bias at bseg[g].
  uint32_t wseg[3], bseg[3];
  int seg_tiles;
  int seg_n[3];         // tiles of each segment (v11: segments of different lengths; set all three)
  // Output column block of segment g's first tile (tile tl of segment g writes block
  // oseg[g] + tl; contiguous outputs: oseg[g] = g * seg_tiles). RoPE uses the same block.
  int oseg[3];
  int a_keep;           // reuse the A super-tile left by the previous call (one super-tile only)
  int stat_r0;          // EPI_RESID / EPI_F32_BLK: absolute row of row 0 in g_row_s1 / g_row_s2
  int a_cap;            // A super-tile capacity in beats (0: A_BEATS; the v11 tile double-buffers)
};

inline int super_rows(const Params& p) {
  int KB = p.K / BLK;
  int ms = (p.a_cap > 0 ? p.a_cap : A_BEATS) / KB;
  if (ms > MS_MAX) ms = MS_MAX;
  ms -= ms % (p.a_cap > 0 ? 16 : TM);   // v11 tile: whole 8-row statistics beats per super-tile
  return ms < p.rows ? ms : p.rows;
}

// ---------------------------------------------------------------- processes
// Streams the weight tiles in the order compute consumes them: for each super-tile, all
// N/32 tiles (the weights are re-read once per super-tile). Reads the standard FP32 weights
// and quantises them to BFP16 here (two FP32 beats per block), emitting the stream format
// of config.h: per tile 2 bias beats, then per row KB mantissa beats and EB exponent beats.
// Rate: one FP32 beat per cycle, so at most half a BFP beat per cycle; compute needs
// 32 (KB + EB) beats per mg_n * KB cycles, which this covers for mg_n >= 66 (rows >= 66 TM).
// HBM side of the weight stream: only plain linear loops touch the port, so every tile is
// one burst-inferred run (2 bias beats, then the tile's 32 consecutive FP32 rows). A load
// under a condition or with a non-affine index is issued as single-beat AXI reads, which
// caps the port at (outstanding / latency) beats per cycle.
static void w_fetch(const beat_t* W, Params p, hls::stream<beat_t>& wraw) {
  const int NT = p.N / TN;
  const int ms = super_rows(p), nsup = (p.rows + ms - 1) / ms;
  const int tile_len = 32 * (p.K / 16);                // FP32 beats of a tile's 32 rows
  for (int s = 0; s < nsup; ++s) {
    int seg = 0, tl = 0;
    for (int t = 0; t < NT; ++t) {
      const size_t bb = p.bseg[seg] + 2 * tl;
      for (int h = 0; h < 2; ++h) {
#pragma HLS PIPELINE II=1
        wraw.write(W[bb + h]);
      }
      const size_t wb = p.wseg[seg] + (size_t)tl * tile_len;
      for (int i = 0; i < tile_len; ++i) {
#pragma HLS PIPELINE II=1
        wraw.write(W[wb + i]);
      }
      if (++tl == p.seg_n[seg < 2 ? seg : 2]) { tl = 0; ++seg; }
    }
  }
}

#ifndef GEMM_WR_FRP
#define GEMM_WR_FRP 0
#endif
static void w_reader(hls::stream<beat_t>& wraw, Params p, hls::stream<beat_t>& ws) {
  const int KB = p.K / BLK, EB = (KB + 63) / 64, NT = p.N / TN;
  const int ms = super_rows(p), nsup = (p.rows + ms - 1) / ms;
  const int tile_iters = 32 * (2 * KB + EB);
  for (int s = 0; s < nsup; ++s) {
    for (int t = 0; t < NT; ++t) {
      for (int h = 0; h < 2; ++h) {
#pragma HLS PIPELINE II=1
        ws.write(wraw.read());
      }
      // one flattened loop over the tile's 32 rows (no per-row pipeline restart):
      // i = beat within the row (2 KB FP32 beats, then EB exponent beats out)
      beat_t ebuf[EB_MAX];
#pragma HLS ARRAY_PARTITION variable=ebuf complete
      float xf[BLK];
#pragma HLS ARRAY_PARTITION variable=xf complete
      int i = 0;
      for (int c = 0; c < tile_iters; ++c) {
#if GEMM_WR_FRP
        // free-running: the ws full flag stalls only the skid buffer, not the clock enables of
        // the quantiser's pipeline registers (x8h F2: that net was among the worst paths)
#pragma HLS PIPELINE II=1 style=frp
#else
#pragma HLS PIPELINE II=1
#endif
        if (i < 2 * KB) {
          const int kb = i >> 1, e = i & 1;
          beat_t x = wraw.read();
          for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
            xf[16 * e + k] = arith::u2f((uint32_t)x.range(32 * k + 31, 32 * k));
          }
          if (e == 1) {
            int32_t q[BLK];
            int ex = arith::quant_block<MBITS, BLK>(xf, BLK, q);
            beat_t m;
            for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
              m.range(16 * k + 15, 16 * k) = (ap_int<16>)q[k];
            }
            ws.write(m);
            ebuf[kb >> 6].range(8 * (kb & 63) + 7, 8 * (kb & 63)) = (ap_uint<8>)(uint8_t)(int8_t)ex;
          }
        } else {
          ws.write(ebuf[i - 2 * KB]);
        }
        if (++i == 2 * KB + EB) i = 0;
      }
    }
  }
}

// HBM side of the A super-tile load: per block column kb, the super-tile's rows are one
// linear run (FP16: one beat per row; FP32: two).
static void a_fetch(const beat_t* A16, Params p, hls::stream<beat_t>& araw) {
  const int KB = p.K / BLK;
  const int ms = super_rows(p), nsup = (p.rows + ms - 1) / ms;
  const int per = p.a_fp32 ? 2 : 1;
  for (int s = 0; s < nsup; ++s) {
    const int r0 = s * ms, rows = (p.rows - r0) < ms ? (p.rows - r0) : ms;
    for (int kb = 0; kb < (p.a_keep ? 0 : KB); ++kb) {
      const size_t base = (size_t)per * ((size_t)kb * p.rows_alloc + r0);
      for (int i = 0; i < per * rows; ++i) {
#pragma HLS PIPELINE II=1
        araw.write(A16[base + i]);
      }
    }
  }
}

static void compute(hls::stream<beat_t>& araw, Params p, hls::stream<beat_t>& ws,
                    hls::stream<row32f> res[TM], hls::stream<row32f>& bias_s) {
  static beat_t Abuf[TM][A_BEATS / TM];
#pragma HLS BIND_STORAGE variable=Abuf type=ram_t2p impl=uram
#pragma HLS ARRAY_PARTITION variable=Abuf dim=1 complete
  static int8_t Aexp[TM][A_BEATS / TM];
#pragma HLS ARRAY_PARTITION variable=Aexp dim=1 complete
  // ping-pong halves share each bank (index buf * KB_MAX + kb): one read port for compute,
  // one write port for the prefetch
  static beat_t Wbuf[TN][2 * KB_MAX];
#pragma HLS ARRAY_PARTITION variable=Wbuf dim=1 complete
#pragma HLS BIND_STORAGE variable=Wbuf type=ram_t2p impl=bram
  static beat_t Wexp[TN][2 * EB_MAX];
#pragma HLS ARRAY_PARTITION variable=Wexp dim=1 complete
  static float Wbias[2][32];
#pragma HLS ARRAY_PARTITION variable=Wbias dim=0 complete
  static float acc[TM][TN][MS_MAX / TM];
#pragma HLS ARRAY_PARTITION variable=acc dim=1 complete
#pragma HLS ARRAY_PARTITION variable=acc dim=2 complete

  const int KB = p.K / BLK, EB = (KB + 63) / 64, NT = p.N / TN, tb = tile_beats(KB);
  const int ms = super_rows(p), nsup = (p.rows + ms - 1) / ms;
  int cur = 0;
  // weight tile beat c >= 2 goes to bank wr, offset wo: (c - 2) = wr (KB + EB) + wo, kept as
  // running counters (no divider in the prefetch path)
  int wr = 0, wo = 0;

  // first tile: blocking load
  for (int c = 0; c < tb; ++c) {
#pragma HLS PIPELINE II=1
    beat_t w = ws.read();
    if (c < 2) {
      for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
        Wbias[0][16 * c + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
      }
    } else {
      if (wo < KB) Wbuf[wr][wo] = w; else Wexp[wr][wo - KB] = w;
      if (++wo == KB + EB) { wo = 0; ++wr; }
    }
  }

  for (int s = 0; s < nsup; ++s) {
    const int r0 = s * ms, rows = (p.rows - r0) < ms ? (p.rows - r0) : ms;
    // at least ACC_DIST row groups so an accumulator is never re-read before its FP32 add
    // completes (rows beyond `rows` are zero and never written out)
    const int ACC_DIST = 16;
    const int mg_n = (rows + TM - 1) / TM < ACC_DIST ? ACC_DIST : (rows + TM - 1) / TM;
    // load and quantise the A super-tile (rows past `rows` are zero)
    // FP16 A: one beat per block. FP32 A (patch embedding): two beats per block.
    const int per = p.a_fp32 ? 2 : 1;
    float xf[BLK];
#pragma HLS ARRAY_PARTITION variable=xf complete
    beat_t x = 0;
    for (int kb = 0; kb < (p.a_keep ? 0 : KB); ++kb)
      for (int re = 0; re < mg_n * TM * per; ++re) {
#pragma HLS PIPELINE II=1
        const int r = p.a_fp32 ? (re >> 1) : re, e = p.a_fp32 ? (re & 1) : 0;
        // rows >= rows keep the last beat read (valid data); they only feed accumulator rows
        // that are never written out, so no 512-bit zeroing mux is needed
        if (r < rows) x = araw.read();
        for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
          if (p.a_fp32) {
            if ((k >> 4) == e) xf[k] = arith::u2f((uint32_t)x.range(32 * (k & 15) + 31, 32 * (k & 15)));
          } else {
            xf[k] = arith::f16_to_f32((uint16_t)x.range(16 * k + 15, 16 * k));
          }
        }
        if (e == per - 1) {
          int32_t qv[BLK];
          int ex = arith::quant_block<MBITS, BLK>(xf, BLK, qv);
          beat_t q = 0;
          for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
            q.range(16 * k + 15, 16 * k) = (ap_int<16>)qv[k];
          }
          Abuf[r % TM][(r / TM) * KB + kb] = q;
          Aexp[r % TM][(r / TM) * KB + kb] = (int8_t)ex;
        }
      }

    for (int t = 0; t < NT; ++t) {
      const bool last_tile = (s == nsup - 1) && (t == NT - 1);
      const int nxt = cur ^ 1;
      row32f bias;
      for (int k = 0; k < 32; ++k) {
#pragma HLS UNROLL
        bias.v[k] = Wbias[cur][k];
      }
      bias_s.write(bias);
      int c = 0;   // beats of the next tile absorbed so far
      wr = 0;
      wo = 0;
      // The prefetched weight beat is written one iteration after it is read, from registers
      // (valid, one-hot bank, offset, exponent flag): the stream-empty test, the counters and
      // the bank decode no longer drive the 32 x 8 BRAM write enables combinationally.
      bool pw = false, pwx = false;
      ap_uint<TN> psel = 0;
      int po = 0;
      beat_t pd = 0;
      ap_uint<TN> wsel = 1;      // one-hot of wr

      for (int kb = 0; kb < KB; ++kb)
        for (int mg = 0; mg < mg_n; ++mg) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter false
#pragma HLS DEPENDENCE variable=Wbuf type=inter false
#pragma HLS DEPENDENCE variable=Wexp type=inter false
#pragma HLS DEPENDENCE variable=Wbias type=inter false
          // write the beat prefetched in the previous iteration
          for (int j = 0; j < TN; ++j) {
#pragma HLS UNROLL
            if (pw && psel[j]) {
              if (pwx) Wexp[j][nxt * EB_MAX + po] = pd;
              else Wbuf[j][nxt * KB_MAX + po] = pd;
            }
          }
          pw = false;
          // prefetch one beat of the next tile
          if (!last_tile && c < tb && !ws.empty()) {
            beat_t w = ws.read();
            if (c < 2) {
              for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
                Wbias[nxt][16 * c + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
              }
            } else {
              pw = true;
              pwx = wo >= KB;
              po = wo < KB ? wo : wo - KB;
              psel = wsel;
              pd = w;
              if (++wo == KB + EB) { wo = 0; ++wr; wsel = wsel << 1; }
            }
            ++c;
          }
          beat_t a[TM];
          int ea[TM];
          for (int i = 0; i < TM; ++i) {
#pragma HLS UNROLL
            a[i] = Abuf[i][mg * KB + kb];
            ea[i] = Aexp[i][mg * KB + kb];
          }
          row32f out[TM];
          for (int j = 0; j < TN; ++j) {
#pragma HLS UNROLL
            beat_t w = Wbuf[j][cur * KB_MAX + kb];
            beat_t eb = Wexp[j][cur * EB_MAX + kb / 64];
            int ew = (int)(ap_int<8>)eb.range(8 * (kb % 64) + 7, 8 * (kb % 64));
            for (int i = 0; i < TM; ++i) {
#pragma HLS UNROLL
              float v = block_dot(a[i], w, ea[i], ew);
              float prev = acc[i][j][mg];
              float sum = (kb == 0 ? 0.0f : prev) + v;
#pragma HLS BIND_OP variable=sum op=fadd impl=fabric latency=8
              acc[i][j][mg] = sum;
              out[i].v[j] = sum;
            }
          }
          if (kb == KB - 1)
            for (int i = 0; i < TM; ++i) {
#pragma HLS UNROLL
              if (mg * TM + i < rows) res[i].write(out[i]);
            }
        }
      // the last prefetched beat (read in the final iteration) is still pending
      for (int j = 0; j < TN; ++j) {
#pragma HLS UNROLL
        if (pw && psel[j]) {
          if (pwx) Wexp[j][nxt * EB_MAX + po] = pd;
          else Wbuf[j][nxt * KB_MAX + po] = pd;
        }
      }
      // finish absorbing the next tile if compute was shorter than the load
      if (!last_tile)
        for (; c < tb; ++c) {
#pragma HLS PIPELINE II=1
          beat_t w = ws.read();
          if (c < 2) {
            for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
              Wbias[nxt][16 * c + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
            }
          } else {
            if (wo < KB) Wbuf[wr][nxt * KB_MAX + wo] = w; else Wexp[wr][nxt * EB_MAX + wo - KB] = w;
            if (++wo == KB + EB) { wo = 0; ++wr; }
          }
        }
      cur = nxt;
    }
  }
}

// ---------------------------------------------------------------- output stage
// Three processes so that only dedicated loops touch HBM: r_reader streams the old FP32
// residual beats (EPI_RESID), epi_math applies bias / GELU / residual add / FP16 packing on
// one 16-value half row per cycle, o_writer writes the beats in address order.
// A row takes two cycles; the engine produces at most one row per 3 cycles (KB >= 12).
static void r_reader(const beat_t* resid, Params p, hls::stream<beat_t>& oldq, hls::stream<int>& posq) {
  const int NT = p.N / TN;
  const int ms = super_rows(p), nsup = (p.rows + ms - 1) / ms;
  if (p.mode == EPI_RESID) {
    for (int s = 0; s < nsup; ++s) {
      const int r0 = s * ms, rows = (p.rows - r0) < ms ? (p.rows - r0) : ms;
      for (int t = 0; t < NT; ++t)
        for (int i = 0; i < 2 * rows; ++i) {
#pragma HLS PIPELINE II=1
          oldq.write(resid[2 * ((size_t)t * p.out_rows_alloc + r0) + i]);
        }
    }
  } else if (p.mode == EPI_ROPE_F16) {
    // `resid` holds int32 token positions (16 per beat); one per row, for every tile. The
    // super-tile's position beats are loaded once by a linear (burst) loop and replayed per
    // tile: a conditional single-beat read every 16 rows would stall this loop for the full
    // HBM round trip each time.
    beat_t pb[MS_MAX / 16 + 1];
    for (int s = 0; s < nsup; ++s) {
      const int r0 = s * ms, rows = (p.rows - r0) < ms ? (p.rows - r0) : ms;
      const int b0 = r0 >> 4, nb = ((r0 + rows - 1) >> 4) - b0 + 1;
      for (int i = 0; i < nb; ++i) {
#pragma HLS PIPELINE II=1
        pb[i] = resid[b0 + i];
      }
      for (int t = 0; t < NT; ++t)
        for (int r = 0; r < rows; ++r) {
#pragma HLS PIPELINE II=1
          const int g = r0 + r;
          const beat_t b = pb[(g >> 4) - b0];
          posq.write((int)(uint32_t)b.range(32 * (g & 15) + 31, 32 * (g & 15)));
        }
    }
  }
}

// EL lanes per cycle: a row takes 32 / EL = 4 cycles. The engine delivers TM rows per KB
// cycles of a column tile, so with TM = 2 and KB >= 12 the epilogue is never the bottleneck.
static const int EL = 8;

// RoPE lane parameters of head dim dh: section a (0 t, 1 h, 2 w, 3 unrotated) and frequency f.
// sw = 2 * ((hd / 3) / 2) = 20 (hd 64) or 10 (hd 32); compares only, no tables or dividers.
inline void rope_lane(int dh, int sw, int& a, int& f) {
#pragma HLS INLINE
  a = dh >= 3 * sw ? 3 : dh >= 2 * sw ? 2 : dh >= sw ? 1 : 0;
  const int m = dh - a * sw, half = sw >> 1;   // m < sw when a < 3
  f = a == 3 ? 0 : m >= half ? m - half : m;
}

// ST: accumulate the row statistics in g_row_s1 / g_row_s2 (one instance only; the
// three-tile kernel uses ST = false)
template <bool ST = true>
static void epi_math(Params p, hls::stream<row32f> res[TM], hls::stream<row32f>& bias_s,
                     hls::stream<beat_t>& oldq, hls::stream<int>& posq, hls::stream<beat_t>& outq) {
  const int NT = p.N / TN;
  const int ms = super_rows(p), nsup = (p.rows + ms - 1) / ms;
  const bool f16 = (p.mode == EPI_F16 || p.mode == EPI_GELU_F16 || p.mode == EPI_ROPE_F16);
  const bool rope = (p.mode == EPI_ROPE_F16);
  const int rv = p.hd == 64 ? 0 : 1, sw = p.hd == 64 ? 20 : 10;
  // one cos/sin ROM copy per lane (ROPE_CS from rope_table.h, the model's values)
  uint64_t rcs[EL][640];
#pragma HLS ARRAY_PARTITION variable=rcs dim=1 complete
  if (rope)
    for (int i = 0; i < 640; ++i) {
#pragma HLS PIPELINE II=1
      const uint64_t v = ROPE_CS[i / 320][i % 320];
      for (int l = 0; l < EL; ++l) {
#pragma HLS UNROLL
        rcs[l][i] = v;
      }
    }
  for (int s = 0; s < nsup; ++s) {
    const int r0 = s * ms, rows = (p.rows - r0) < ms ? (p.rows - r0) : ms;
    int seg = 0, tl = 0;
    for (int t = 0; t < NT; ++t) {
      const int ab = p.oseg[seg] + tl;      // absolute output column block
      if (++tl == p.seg_n[seg < 2 ? seg : 2]) { tl = 0; ++seg; }
      row32f bias = bias_s.read();
      const bool rot_tile = rope && 32 * ab < 2 * p.d;
      row32f v;
      int pos = 0;
      beat_t old = 0;
      ap_uint<512> acc16 = 0;              // FP16 mode: quarters shifted in from the top
      ap_uint<256> prev = 0;               // FP32 modes: first half of the beat
      float ps0 = 0, ps1 = 0, ps2 = 0, pq0 = 0, pq1 = 0, pq2 = 0;   // row statistics quarters
      for (int rq = 0; rq < 4 * rows; ++rq) {
#pragma HLS PIPELINE II=1 style=frp
#pragma HLS DEPENDENCE variable=g_row_s1 type=inter false
#pragma HLS DEPENDENCE variable=g_row_s2 type=inter false
        const int r = rq >> 2, q = rq & 3;
        if (q == 0) {
          v = res[r % TM].read();
          if (rope) pos = posq.read();
        }
        if (p.mode == EPI_RESID && (q & 1) == 0) old = oldq.read();
        float y[EL];
        for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
          y[k] = v.v[EL * q + k] + bias.v[EL * q + k];
          if (p.mode == EPI_GELU_F16) y[k] = arith::gelu(y[k]);
        }
        if (rot_tile) {
          // rotate pairs (2i, 2i+1): out = y cos + (-y[2i+1] | y[2i]) sin
          const int pc[4] = {pos >> 8, (pos >> 4) & 15, pos & 15, 0};
          float z[EL];
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            const int dh = (32 * ab + EL * q + k) & (p.hd - 1);   // hd is 32 or 64
            int a, f;
            rope_lane(dh, sw, a, f);
            const uint64_t cs = rcs[k][rv * 320 + f * 32 + pc[a]];
            const float c = arith::u2f((uint32_t)(cs >> 32)), sn = arith::u2f((uint32_t)cs);
            const float rot = (k & 1) ? y[k - 1] : -y[k + 1];
            z[k] = a < 3 ? y[k] * c + rot * sn : y[k];
          }
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            y[k] = z[k];
          }
        }
        if (f16) {
          ap_uint<128> hq;
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            hq.range(16 * k + 15, 16 * k) = arith::f32_to_f16(y[k]);
          }
          acc16 = (hq, (ap_uint<384>)acc16.range(511, 128));
          if (q == 3) outq.write(acc16);
        } else {
          ap_uint<256> hb;
          float zs[EL], zq[EL];
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            float z = y[k];
            if (p.mode == EPI_RESID) z += arith::u2f((uint32_t)old.range(32 * (EL * (q & 1) + k) + 31, 32 * (EL * (q & 1) + k)));
            hb.range(32 * k + 31, 32 * k) = arith::f2u(z);
            zs[k] = z;
            zq[k] = z * z;
          }
          if (q & 1) outq.write((hb, prev));
          prev = hb;
          if (ST && (p.mode == EPI_RESID || p.mode == EPI_F32_BLK)) {
            const float s8 = tree8(zs), q8 = tree8(zq);
            if (q == 0) { ps0 = s8; pq0 = q8; }
            if (q == 1) { ps1 = s8; pq1 = q8; }
            if (q == 2) { ps2 = s8; pq2 = q8; }
            if (q == 3) {
              const int ar = p.stat_r0 + r0 + r;
              const float b1 = (ps0 + ps1) + (ps2 + s8), b2 = (pq0 + pq1) + (pq2 + q8);
              const float o1 = g_row_s1[ar], o2 = g_row_s2[ar];
              g_row_s1[ar] = t == 0 ? b1 : o1 + b1;
              g_row_s2[ar] = t == 0 ? b2 : o2 + b2;
            }
          }
        }
      }
    }
  }
}

static void o_writer(beat_t* out, Params p, hls::stream<beat_t>& outq) {
  const int NT = p.N / TN;
  const int ms = super_rows(p), nsup = (p.rows + ms - 1) / ms;
  const bool f16 = (p.mode == EPI_F16 || p.mode == EPI_GELU_F16 || p.mode == EPI_ROPE_F16);
  for (int s = 0; s < nsup; ++s) {
    const int r0 = s * ms, rows = (p.rows - r0) < ms ? (p.rows - r0) : ms;
    int seg = 0, tl = 0;
    for (int t = 0; t < NT; ++t) {
      const int ab = p.oseg[seg] + tl;      // absolute output column block
      if (++tl == p.seg_n[seg < 2 ? seg : 2]) { tl = 0; ++seg; }
      if (f16) {
        for (int r = 0; r < rows; ++r) {
#pragma HLS PIPELINE II=1
          out[(size_t)ab * p.out_rows_alloc + r0 + r] = outq.read();
        }
      } else if (p.mode == EPI_RESID || p.mode == EPI_F32_BLK) {
        for (int i = 0; i < 2 * rows; ++i) {
#pragma HLS PIPELINE II=1
          out[2 * ((size_t)ab * p.out_rows_alloc + r0) + i] = outq.read();
        }
      } else {
        for (int i = 0; i < 2 * rows; ++i) {
#pragma HLS PIPELINE II=1
          out[((size_t)(r0 + (i >> 1)) * p.out_ld + (size_t)ab * 32) / 16 + (i & 1)] = outq.read();
        }
      }
    }
  }
}

// out: FP16 blocked (EPI_F16, EPI_GELU_F16, EPI_ROPE_F16), FP32 blocked (EPI_F32_BLK), FP32
// blocked residual updated in place (EPI_RESID: `resid` is the same buffer, read through its
// own port), or FP32 row-major (EPI_F32_ROWMAJOR). EPI_ROPE_F16: `resid` points to int32 row
// positions (token indices).
static void run(const beat_t* A16, const beat_t* W, const beat_t* resid, beat_t* out, Params p) {
#pragma HLS DATAFLOW
  hls::stream<beat_t, 64> ws("ws");
  hls::stream<beat_t, 128> wraw("wraw"), araw("araw");
  hls::stream<row32f, MS_MAX / TM> res[TM];
  hls::stream<row32f, 4> bias_s("bias_s");
  hls::stream<beat_t, 64> oldq("oldq"), outq("outq");
  hls::stream<int, 64> posq("posq");
  w_fetch(W, p, wraw);
  w_reader(wraw, p, ws);
  a_fetch(A16, p, araw);
  compute(araw, p, ws, res, bias_s);
  r_reader(resid, p, oldq, posq);
  epi_math(p, res, bias_s, oldq, posq, outq);
  o_writer(out, p, outq);
}

}  // namespace gemm
