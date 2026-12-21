// Multi-head attention engine: out = softmax(q k^T / sqrt(hd)) v for every head.
//
// Input: the fused qkv tensor (FP16, 32-column blocked layout, columns [q | k | v], RoPE
// already applied to q and k). Output: FP16 [nq, d] blocked. Queries are rows
// q0 .. q0 + nq - 1 of qkv; keys and values are all n rows.
//
// Two arithmetic modes share the DSP lanes (a "slot" = 32 lanes of 16 x 27-bit products):
//   16-bit (encoder, hd 64; bfp16 blocks of 32): a slot is one 32-element block dot.
//   8-bit packed (p8: predictor, hd 32; bfp8 blocks of 32, v10): lane e multiplies one int8
//     operand by two int8 operands packed as (y2 << 19) + y1; lanes 0-15 and 16-31 are summed
//     separately and split exactly (|dot| <= 16 * 127^2 < 2^18), and the halves added as
//     integers, so a slot computes 2 block dots of 32 with one shared exponent pair each:
//     twice the MACs per DSP for one extra int->float conversion per slot.
// Three dataflow stages, rate-matched for TQ = 8 queries per tile (n keys):
//   qk_stage  K of the head in URAM. TQ x 4 slots per cycle: 2 keys (hd 64, 16-bit),
//             4 keys (hd 32, 16-bit) or 8 keys (p8) per query
//   sm_stage  double-buffered score tile in 64 banks; exact row max; p = exp2_lut(t - max);
//             FP32 row sums of the unrounded p; P quantised per key block: 32 keys (16-bit)
//             or 64 keys = 2 blocks of 32 (p8) per query per cycle
//   pv_stage  V^T of the head on chip; TQ x 4 slots per cycle: 4 columns x 32 keys
//             (16-bit) or 8 columns x 32 keys (p8); FP32 accumulation; out = acc * (1 / l)
// Cycles per tile and stage: hd 64 n/2 (sm n/4), hd 32 n/4, p8 n/8.
//
// Rounding order (mirrored by spec_ops.h attention / attention8): score = sum over hd
// blocks in order. 16-bit: l = l0 + l1 and o = a0 + a1, split by 32-key block parity.
// p8: 32-key block sums into l[kb & 1]; block products into a[kb & 3]; o = (a0 + a1) + (a2 + a3).
#pragma once
#include "arith.h"
#include "config.h"
#include "gemm.h"

// ATTN_P8_HW = 1 builds the packed 8-bit datapath next to the 16-bit one (v10 lean form;
// the v6 blocks-of-16 form cost about +330k LUT); 0 removes it (p8 requests
// then run in 16-bit).
#ifndef ATTN_P8_HW
#define ATTN_P8_HW 1
#endif

namespace attn {

static const int TQ = 8;          // queries per tile
static const int SLOTS = 4;       // block-dot slots per query per cycle (qk and pv)
static const int NC = 4;          // pv slots
static const int NMAX = 8192;     // keys
static const int HDMAX = 64;
static const int KBMAXA = NMAX / BLK;   // 32-key chunks
// K / V^T of all heads stay on chip (chunked queries reuse them): entries per slot.
// Encoder 16 heads x n 2048 / 2; predictor 12 heads x n 8192 / 8 (packed) or / 4 (16-bit).
static const int KVCAP = ATTN_P8_HW ? 16384 : 24576;

struct Params {
  int n;            // keys / values (rows of qkv); p8: a multiple of 64, >= 128
  int q0, nq;       // query rows
  int d, hd;        // model width, head dim (64 or 32)
  int rows_alloc;   // row stride of qkv's column blocks
  int out_rows_alloc;
  int p8;           // packed 8-bit mode (hd 32 only)
  int h0, h1;       // heads h0 .. h1 - 1 (all heads: 0, d / hd)
  int kv_load;      // load K and V^T of heads h0 .. h1 - 1 first (else reuse the resident ones)
};

struct sgroup { float s[TQ][8]; };           // scores of 2, 4 or 8 keys per query
struct pbeat { beat_t q[TQ]; };              // P mantissas: 32 x int16 or 64 x int8 per query
struct pexp { ap_uint<32> e[TQ]; };          // their block exponents (1 or 4 bytes)

inline float softmax_scale(int hd) {
#pragma HLS INLINE
  return 1.4426950408889634f / (hd == 64 ? 8.0f : 5.656854249492381f);   // log2(e) / sqrt(hd)
}

// ---------------------------------------------------------------- shared slot arithmetic
// a: 32 lanes of 16 bits (int16 mantissas, or int8 sign-extended). b: 32 lanes of 16 bits
// (int16, or two int8 bytes y1 = low, y2 = high). lo / hi = sums over lanes 0-15 / 16-31.
inline void slot_dot(beat_t a, beat_t b, bool m8, ap_int<48>& lo, ap_int<48>& hi) {
#pragma HLS INLINE
  ap_int<48> sl = 0, sh = 0;
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    ap_int<16> x = a.range(16 * k + 15, 16 * k);
    ap_int<16> y16 = b.range(16 * k + 15, 16 * k);
    ap_int<8> y1 = b.range(16 * k + 7, 16 * k), y2 = b.range(16 * k + 15, 16 * k + 8);
    ap_int<27> yy = m8 ? (ap_int<27>)((((ap_int<27>)y2) << 19) + (ap_int<27>)y1) : (ap_int<27>)y16;
    ap_int<43> pr = x * yy;
    if (k < 16) sl += pr; else sh += pr;
  }
  lo = sl;
  hi = sh;
}

// packed sum s = d1 + d2 * 2^19 with |d1|, |d2| < 2^18 -> (d1, d2)
inline void unpack2(ap_int<48> s, ap_int<20>& d1, ap_int<20>& d2) {
#pragma HLS INLINE
  ap_int<19> l = s.range(18, 0);
  d1 = l;
  d2 = (ap_int<48>)(s - (ap_int<48>)l) >> 19;
}

// integer block dot * 2^(ea + eb - sh); 0 for empty blocks (matches gemm::block_dot)
inline float scaled(ap_int<48> s, int ea, int eb, int sh) {
#pragma HLS INLINE
  if (ea == arith::EXP_NONE || eb == arith::EXP_NONE || s == 0) return 0.0f;
  return gemm::ldexp_fast((float)(long long)s, ea + eb - sh);
}

// the same for a packed 8-bit dot (|s| < 2^20): exact through a 32-bit integer conversion
inline float scaled20(ap_int<21> s, int ea, int eb, int sh) {
#pragma HLS INLINE
  if (ea == arith::EXP_NONE || eb == arith::EXP_NONE || s == 0) return 0.0f;
  return gemm::ldexp_fast((float)(int)s, ea + eb - sh);
}

inline int ebyte(ap_uint<32> e, int k) {
#pragma HLS INLINE
  return (int)(ap_int<8>)e.range(8 * k + 7, 8 * k);
}

static const int SH16 = 2 * (16 - 2), SH8 = 2 * (8 - 2);

// FP16 beat (32 values) -> one BFP block: 32 x int16 mantissas, or (m8) 32 x int8
// sign-extended in the 16-bit lanes; one shared exponent either way.
inline int quant_beat(beat_t in, beat_t& out, bool m8) {
#pragma HLS INLINE
  float x[BLK];
  uint32_t amax = 0;
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    x[k] = arith::f16_to_f32((uint16_t)in.range(16 * k + 15, 16 * k));
    uint32_t a = arith::f2u(x[k]) & 0x7fffffffu;
    if (a > amax) amax = a;
  }
  const int e = arith::ilog2(arith::u2f(amax));
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    out.range(16 * k + 15, 16 * k) =
        (ap_int<16>)(m8 ? arith::quant_mant<8>(x[k], e) : arith::quant_mant<MBITS>(x[k], e));
  }
  return e;
}

// packed slot sums lo / hi (16 lanes each, |dot| < 2^18 per packed half) -> the two exact
// 32-lane dots
inline void unpack_dots(ap_int<48> lo, ap_int<48> hi, ap_int<21>& d1, ap_int<21>& d2) {
#pragma HLS INLINE
  ap_int<20> a1, a2, b1, b2;
  unpack2(lo, a1, a2);
  unpack2(hi, b1, b2);
  d1 = (ap_int<21>)a1 + (ap_int<21>)b1;
  d2 = (ap_int<21>)a2 + (ap_int<21>)b2;
}

// two int8-in-16 beats -> one packed beat (low byte from a, high byte from b)
inline beat_t pack_bytes(beat_t a, beat_t b) {
#pragma HLS INLINE
  beat_t o;
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    o.range(16 * k + 7, 16 * k) = a.range(16 * k + 7, 16 * k);
    o.range(16 * k + 15, 16 * k + 8) = b.range(16 * k + 7, 16 * k);
  }
  return o;
}

// ---------------------------------------------------------------- QK
// HBM side of qk_stage, in its consumption order: the K blocks of every head (kv_load), then
// per head, query tile and block the tile's valid Q rows. Linear runs only (burst inference);
// the FIFO also prefetches the next tile's Q rows during the current tile.
static void kq_fetch(const beat_t* qkv, Params p, hls::stream<beat_t>& kq) {
  const int HB = p.hd / BLK, ntile = (p.nq + TQ - 1) / TQ;
  const int cbk = p.d / BLK;
  for (int h = p.h0; h < (p.kv_load ? p.h1 : p.h0); ++h)
    for (int b = 0; b < HB; ++b) {
      const size_t kbase = (size_t)(cbk + h * HB + b) * p.rows_alloc;
      for (int j = 0; j < p.n; ++j) {
#pragma HLS PIPELINE II=1
        kq.write(qkv[kbase + j]);
      }
    }
  for (int h = p.h0; h < p.h1; ++h)
    for (int t = 0; t < ntile; ++t)
      for (int b = 0; b < HB; ++b) {
        const int nv = (p.nq - t * TQ) < TQ ? (p.nq - t * TQ) : TQ;
        const size_t qbase = (size_t)(h * HB + b) * p.rows_alloc + p.q0 + t * TQ;
        for (int i = 0; i < nv; ++i) {
#pragma HLS PIPELINE II=1
          kq.write(qkv[qbase + i]);
        }
      }
}

static void qk_stage(hls::stream<beat_t>& kq, Params p, hls::stream<sgroup>& ss) {
  // 16-bit: slot s holds (key j, block b) with s = (j % kpc) * HB + b, address j / kpc.
  // p8: slot s holds keys 8 g + 2 s (low bytes) and 8 g + 2 s + 1 (high bytes) at address g.
  // head h's entries start at (h - h0) * ngroups
  static beat_t Kb[SLOTS][KVCAP];
#pragma HLS ARRAY_PARTITION variable=Kb dim=1 complete
#pragma HLS BIND_STORAGE variable=Kb type=ram_t2p impl=uram
  static ap_uint<32> Ke[SLOTS][KVCAP];
#pragma HLS ARRAY_PARTITION variable=Ke dim=1 complete
  const bool m8 = ATTN_P8_HW && p.p8;
  const int HB = p.hd / BLK, kpc = SLOTS / HB, ntile = (p.nq + TQ - 1) / TQ;
  const int cbk = p.d / BLK;
  const int ngroups = m8 ? (p.n >> 3) : HB == 2 ? (p.n >> 1) : (p.n >> 2);
  for (int h = p.h0; h < (p.kv_load ? p.h1 : p.h0); ++h) {
    const int hb = (h - p.h0) * ngroups;
    beat_t kprev = 0;
    int pe0 = 0;
    for (int b = 0; b < HB; ++b)
      for (int j = 0; j < p.n; ++j) {
#pragma HLS PIPELINE II=1
        const beat_t x = kq.read();
        beat_t q;
        const int e = quant_beat(x, q, m8);
        if (m8) {
          if (j & 1) {
            Kb[(j >> 1) & 3][hb + (j >> 3)] = pack_bytes(kprev, q);
            ap_uint<32> ee = 0;
            ee.range(7, 0) = (ap_uint<8>)pe0;
            ee.range(15, 8) = (ap_uint<8>)e;
            Ke[(j >> 1) & 3][hb + (j >> 3)] = ee;
          }
          kprev = q;
          pe0 = e;
        } else {
          const int js = HB == 2 ? (j >> 1) : (j >> 2), jm = j & (kpc - 1);   // j / kpc, j % kpc
          Kb[jm * HB + b][hb + js] = q;
          Ke[jm * HB + b][hb + js] = (ap_uint<32>)(ap_uint<8>)e;
        }
      }
  }
  for (int h = p.h0; h < p.h1; ++h) {
    const int hb = (h - p.h0) * ngroups;
    for (int t = 0; t < ntile; ++t) {
      beat_t Q[TQ][SLOTS];                    // Q[i][s] = block (s % HB) of query i
#pragma HLS ARRAY_PARTITION variable=Q dim=0 complete
      int Qe[TQ][SLOTS];
#pragma HLS ARRAY_PARTITION variable=Qe dim=0 complete
      for (int b = 0; b < HB; ++b)
        for (int i = 0; i < TQ; ++i) {
#pragma HLS PIPELINE II=1
          int row = t * TQ + i;
          beat_t q = 0;
          int e = arith::EXP_NONE;
          if (row < p.nq) {
            const beat_t x = kq.read();
            e = quant_beat(x, q, m8);
          }
          for (int s = 0; s < SLOTS; ++s) {
#pragma HLS UNROLL
            if (s % HB == b) { Q[i][s] = q; Qe[i][s] = e; }
          }
        }
      for (int g = 0; g < ngroups; ++g) {
#pragma HLS PIPELINE II=1
        sgroup out;
        for (int s = 0; s < SLOTS; ++s) {
#pragma HLS UNROLL
          beat_t kv = Kb[s][hb + g];
          ap_uint<32> ke = Ke[s][hb + g];
          for (int i = 0; i < TQ; ++i) {
#pragma HLS UNROLL
            ap_int<48> lo, hi;
            slot_dot(Q[i][s], kv, m8, lo, hi);
            ap_int<21> d1, d2;
            unpack_dots(lo, hi, d1, d2);
            // one shared converter: the 16-bit block dot, or the first packed dot (p8)
            const float x0 = scaled(m8 ? (ap_int<48>)d1 : (ap_int<48>)(lo + hi), Qe[i][s], ebyte(ke, 0), m8 ? SH8 : SH16);
            const float x1 = scaled20(d2, Qe[i][s], ebyte(ke, 1), SH8);
            out.s[i][2 * s] = x0;      // 16-bit: gathered into key order below
            out.s[i][2 * s + 1] = m8 ? x1 : 0.0f;
          }
        }
        if (!m8) {
          // 16-bit: HB == 2: key k = slots 2k, 2k+1 (k < 2); HB == 1: key k = slot k
          sgroup o2;
          for (int i = 0; i < TQ; ++i)
            for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
              o2.s[i][k] = k >= 4 ? 0.0f : (HB == 2) ? (k < 2 ? out.s[i][4 * k] + out.s[i][4 * k + 2] : 0.0f)
                                                     : out.s[i][2 * k];
            }
          ss.write(o2);
        } else {
          ss.write(out);
        }
      }
    }
  }
}

// float max on bit patterns (no FP comparator in the recurrence)
inline float fmaxb(float a, float b) {
#pragma HLS INLINE
  int32_t x = (int32_t)arith::f2u(a), y = (int32_t)arith::f2u(b);
  int32_t kx = x < 0 ? (int32_t)(0x80000000u - (uint32_t)x) : x;   // monotone key
  int32_t ky = y < 0 ? (int32_t)(0x80000000u - (uint32_t)y) : y;
  return kx >= ky ? a : b;
}

// ---------------------------------------------------------------- softmax
// Step u receives the score groups of tile u into one half of S while emitting the P beats
// of tile u - 1 from the other half. Key j of query i is in bank j % 64 at address j / 64.
static void sm_stage(Params p, hls::stream<sgroup>& ss, hls::stream<pbeat>& ps, hls::stream<pexp>& pe,
                     hls::stream<row32f>& ls) {
  static float S[2][TQ][64][NMAX / 64];
#pragma HLS ARRAY_PARTITION variable=S dim=2 complete
#pragma HLS ARRAY_PARTITION variable=S dim=3 complete
  static const arith::Exp2Table T;
  const bool m8 = ATTN_P8_HW && p.p8;
  const int heads = p.h1 - p.h0, HB = p.hd / BLK;
  const int kpc = m8 ? 8 : SLOTS / HB;
  const int ntile = (p.nq + TQ - 1) / TQ, total = heads * ntile;
  const int ngroups = m8 ? (p.n >> 3) : HB == 2 ? (p.n >> 1) : (p.n >> 2);
  const int nemit = m8 ? (p.n >> 6) : (p.n >> 5);   // 64- or 32-key blocks per query
  const float c = softmax_scale(p.hd);
  float mx[2][TQ], lsum[2][TQ];
#pragma HLS ARRAY_PARTITION variable=mx dim=0 complete
#pragma HLS ARRAY_PARTITION variable=lsum dim=0 complete
  pbeat acc;
  pexp acce;
  for (int u = 0; u <= total; ++u) {
    const int rb = u & 1, eb = rb ^ 1;
    const bool recv = u < total, emit = u > 0;
    for (int i = 0; i < TQ; ++i) {
#pragma HLS UNROLL
      mx[rb][i] = -3.0e38f;
      lsum[0][i] = 0.0f;
      lsum[1][i] = 0.0f;
    }
    const int nr = recv ? ngroups : 0, ne = emit ? nemit * TQ : 0;
    const int steps = nr > ne ? nr : ne;
    for (int st = 0; st < steps; ++st) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=S type=inter false
#pragma HLS DEPENDENCE variable=lsum type=inter false
      if (st < nr) {
        sgroup g = ss.read();
        for (int i = 0; i < TQ; ++i) {
          float m = mx[rb][i];
          for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
            if (k < kpc) {
              int key = st * kpc + k;
              float t = g.s[i][k] * c;
              S[rb][i][key & 63][key >> 6] = t;
              m = fmaxb(m, t);
            }
          }
          mx[rb][i] = m;
        }
      }
      if (st < ne) {
        const int kb = st / TQ, i = st % TQ;      // emitted block (32 or 64 keys), query
        const int addr = m8 ? kb : (kb >> 1), base = m8 ? 0 : 32 * (kb & 1);
        float pv[64];
        for (int k = 0; k < 64; ++k) {
#pragma HLS UNROLL
          pv[k] = arith::exp2_lut(T.t, S[eb][i][k][addr] - mx[eb][i]);
        }
        float x[64];                                 // 16-bit: the 32 keys of the block first
        for (int k = 0; k < 64; ++k) {
#pragma HLS UNROLL
          x[k] = k < 32 ? pv[(base + k) & 63] : pv[k];
        }
        // sequential sums of each 32-key block: x[0..31] (16-bit: the block; p8: block 2 kb)
        // and x[32..63] (p8: block 2 kb + 1)
        float sa = 0.0f, sb = 0.0f;
        for (int k = 0; k < 32; ++k) {
#pragma HLS UNROLL
          sa += x[k];
        }
        for (int k = 32; k < 64; ++k) {
#pragma HLS UNROLL
          sb += x[k];
        }
        if (m8) {
          lsum[0][i] += sa;
          lsum[1][i] += sb;
        } else {
          lsum[kb & 1][i] += sa;
        }
        beat_t b;
        ap_uint<32> eo = 0;
        if (m8) {
          for (int blk = 0; blk < 2; ++blk) {
#pragma HLS UNROLL
            int32_t q[32];
            int e = arith::quant_block<8, 32>(x + 32 * blk, 32, q);
            eo.range(8 * blk + 7, 8 * blk) = (ap_uint<8>)e;
            for (int k = 0; k < 32; ++k) {
#pragma HLS UNROLL
              b.range(8 * (32 * blk + k) + 7, 8 * (32 * blk + k)) = (ap_int<8>)q[k];
            }
          }
        } else {
          int32_t q[BLK];
          int e = arith::quant_block<16, BLK>(x, BLK, q);
          eo.range(7, 0) = (ap_uint<8>)e;
          for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
            b.range(16 * k + 15, 16 * k) = (ap_int<16>)q[k];
          }
        }
        acc.q[i] = b;
        acce.e[i] = eo;
        if (i == TQ - 1) { ps.write(acc); pe.write(acce); }
      }
    }
    if (emit) {
      row32f l;
      for (int i = 0; i < 32; ++i) {
#pragma HLS UNROLL
        l.v[i] = i < TQ ? lsum[0][i] + lsum[1][i] : 0.0f;
      }
      ls.write(l);
    }
  }
}

// ---------------------------------------------------------------- PV
static void pv_stage(const beat_t* qkv, Params p, hls::stream<pbeat>& ps, hls::stream<pexp>& pe,
                     hls::stream<row32f>& ls, hls::stream<beat_t>& ow, hls::stream<uint32_t>& oa) {
  // 16-bit: column c, chunk kb at bank c % NC, address (c / NC) * nkb + kb.
  // p8: columns c1 = 8 cg + 2 cc (low bytes) and c1 + 1 (high bytes) at bank cc, address
  // cg * nkb + kb; lanes 0-15 / 16-31 are the 16-key blocks 2 kb / 2 kb + 1.
  // head h's entries start at (h - h0) * CG * nkb
  static beat_t Vt[NC][KVCAP];
#pragma HLS ARRAY_PARTITION variable=Vt dim=1 complete
#pragma HLS BIND_STORAGE variable=Vt type=ram_t2p impl=uram
  static ap_uint<32> Ve[NC][KVCAP];
#pragma HLS ARRAY_PARTITION variable=Ve dim=1 complete
  const bool m8 = ATTN_P8_HW && p.p8;
  const int HB = p.hd / BLK, ntile = (p.nq + TQ - 1) / TQ, nkb = p.n / BLK;
  const int cbv = 2 * p.d / BLK, CG = m8 ? (p.hd >> 3) : (p.hd >> 2);
  for (int h = p.h0; h < (p.kv_load ? p.h1 : p.h0); ++h) {
    const int hv = (h - p.h0) * CG * nkb;
    // 32 keys x 32 columns are read row-wise and transposed in a shift register of FP16
    // values: loading shifts each column register left by one key, unloading shifts the
    // rows up by one column, so every register has a 2:1 input (no 32:1 selects).
    for (int b = 0; b < HB; ++b)
      for (int kb = 0; kb < nkb; ++kb) {
        ap_uint<16> sr[BLK][BLK];   // sr[column][key]
#pragma HLS ARRAY_PARTITION variable=sr dim=0 complete
        beat_t vprev = 0;
        int pe0 = 0;
        for (int st = 0; st < 2 * BLK; ++st) {
#pragma HLS PIPELINE II=1
          if (st < BLK) {
            beat_t x = qkv[(size_t)(cbv + h * HB + b) * p.rows_alloc + kb * BLK + st];
            for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
              for (int i = 0; i < BLK - 1; ++i) {
#pragma HLS UNROLL
                sr[k][i] = sr[k][i + 1];
              }
              sr[k][BLK - 1] = (uint16_t)x.range(16 * k + 15, 16 * k);
            }
          } else {
            const int k = st - BLK;
            beat_t col16;
            for (int j = 0; j < BLK; ++j) {
#pragma HLS UNROLL
              col16.range(16 * j + 15, 16 * j) = sr[0][j];
            }
            for (int r = 0; r < BLK - 1; ++r) {
#pragma HLS UNROLL
              for (int j = 0; j < BLK; ++j) {
#pragma HLS UNROLL
                sr[r][j] = sr[r + 1][j];
              }
            }
            int c = b * BLK + k;
            beat_t qb;
            const int e = quant_beat(col16, qb, m8);
            if (m8) {
              if (k & 1) {
                const int c1 = c - 1, cc = (c1 >> 1) & 3, cg = c1 >> 3;
                Vt[cc][hv + cg * nkb + kb] = pack_bytes(vprev, qb);
                ap_uint<32> ee = 0;
                ee.range(7, 0) = (ap_uint<8>)pe0;
                ee.range(15, 8) = (ap_uint<8>)e;
                Ve[cc][hv + cg * nkb + kb] = ee;
              }
              vprev = qb;
              pe0 = e;
            } else {
              Vt[c % NC][hv + (c / NC) * nkb + kb] = qb;
              Ve[c % NC][hv + (c / NC) * nkb + kb] = (ap_uint<32>)(ap_uint<8>)e;
            }
          }
        }
      }
  }
  for (int h = p.h0; h < p.h1; ++h) {
    const int hv = (h - p.h0) * CG * nkb;
    for (int t = 0; t < ntile; ++t) {
      // Registers acc[parity][i][cc][sub][addr]; every slot lane cc writes only its own
      // registers. 16-bit: column c = 4 addr + cc (sub 0), parity kb & 1. p8 (hd 32): columns
      // c1 = 8 cg + 2 cc + sub, addr = cg + 4 ((kb >> 1) & 1), parity kb & 1, so the chunk
      // accumulator a[kk & 3] is (parity, addr / 4) = (0,0), (1,0), (0,1), (1,1).
      float acc[2][TQ][NC][2][16];
#pragma HLS ARRAY_PARTITION variable=acc dim=0 complete
      pbeat pb;
      pexp pbe;
      for (int kb = 0; kb < nkb; ++kb)
        for (int cg = 0; cg < CG; ++cg) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter false
          if (cg == 0 && (!m8 || (kb & 1) == 0)) { pb = ps.read(); pbe = pe.read(); }
          for (int cc = 0; cc < NC; ++cc) {
#pragma HLS UNROLL
            beat_t vv = Vt[cc][hv + cg * nkb + kb];
            ap_uint<32> ve = Ve[cc][hv + cg * nkb + kb];
            for (int i = 0; i < TQ; ++i) {
#pragma HLS UNROLL
              // p8: this chunk's 32 P bytes, sign-extended into 16-bit lanes
              beat_t a8;
              for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
                const int src = 32 * (kb & 1) + k;
                a8.range(16 * k + 15, 16 * k) = (ap_int<16>)(ap_int<8>)pb.q[i].range(8 * src + 7, 8 * src);
              }
              ap_int<48> lo, hi;
              slot_dot(m8 ? a8 : pb.q[i], vv, m8, lo, hi);
              ap_int<21> d1, d2;
              unpack_dots(lo, hi, d1, d2);
              const int ep = ebyte(pbe.e[i], m8 ? (kb & 1) : 0);
              const float x0 = scaled(m8 ? (ap_int<48>)d1 : (ap_int<48>)(lo + hi), ep, ebyte(ve, 0), m8 ? SH8 : SH16);
              const float v2 = scaled20(d2, ep, ebyte(ve, 1), SH8);
              const int ad = m8 ? cg + 4 * ((kb >> 1) & 1) : cg;
              const bool init = m8 ? kb < 4 : kb < 2;
              acc[kb & 1][i][cc][0][ad] = (init ? 0.0f : acc[kb & 1][i][cc][0][ad]) + x0;
              if (m8) acc[kb & 1][i][cc][1][ad] = (init ? 0.0f : acc[kb & 1][i][cc][1][ad]) + v2;
            }
          }
        }
      row32f l = ls.read();
      float il[TQ];
#pragma HLS ARRAY_PARTITION variable=il complete
      for (int i = 0; i < TQ; ++i) {
#pragma HLS PIPELINE II=1
        il[i] = 1.0f / l.v[i];   // one divider, TQ reciprocals per tile
      }
      for (int i = 0; i < TQ; ++i)
        for (int b = 0; b < HB; ++b) {
#pragma HLS PIPELINE II=1
          int row = t * TQ + i;
          beat_t o;
          for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
            const int c = b * BLK + k;
            const int c8 = k >> 3, cc8 = (k & 7) >> 1, sb8 = k & 1;            // p8 (b == 0)
            // in LUTs: the kernel is DSP-bound (pblock_CL has 7,919 DSP sites)
            const float u0 = m8 ? acc[0][i][cc8][sb8][c8] : acc[0][i][c & 3][0][c >> 2];
            const float u1 = m8 ? acc[1][i][cc8][sb8][c8] : (nkb > 1) ? acc[1][i][c & 3][0][c >> 2] : 0.0f;
            const float u2 = acc[0][i][cc8][sb8][c8 + 4], u3 = acc[1][i][cc8][sb8][c8 + 4];
            const float t0 = u0 + u1;
#pragma HLS BIND_OP variable=t0 op=fadd impl=fabric
            const float t1 = u2 + u3;
#pragma HLS BIND_OP variable=t1 op=fadd impl=fabric
            const float t2 = t0 + t1;
#pragma HLS BIND_OP variable=t2 op=fadd impl=fabric
            const float a = m8 ? t2 : t0;
            const float y = a * il[i];
#pragma HLS BIND_OP variable=y op=fmul impl=fabric
            o.range(16 * k + 15, 16 * k) = arith::f32_to_f16(y);
          }
          if (row < p.nq) {
            ow.write(o);
            oa.write((uint32_t)((h * HB + b) * p.out_rows_alloc + row));
          }
        }
    }
  }
}

// Output writer: decouples the AXI write channel's backpressure from the PV pipeline (the
// m_axi full flag would otherwise fan out to every PV pipeline enable).
static void o_writer(beat_t* out, Params p, hls::stream<beat_t>& ow, hls::stream<uint32_t>& oa) {
  const int HB = p.hd / BLK;
  const int total = (p.h1 - p.h0) * HB * p.nq;
  for (int i = 0; i < total; ++i) {
#pragma HLS PIPELINE II=1
    beat_t o = ow.read();
    out[oa.read()] = o;
  }
}

// qkv_k and qkv_v point to the same tensor through two ports (K/Q reads, V reads).
static void run(const beat_t* qkv_k, const beat_t* qkv_v, beat_t* out, Params p) {
#pragma HLS DATAFLOW
  hls::stream<sgroup, 64> ss("ss");
  hls::stream<pbeat, 64> ps("ps");
  hls::stream<pexp, 64> pe("pe");
  hls::stream<row32f, 4> ls("ls");
  hls::stream<beat_t, 64> ow("ow");
  hls::stream<uint32_t, 64> oa("oa");
  hls::stream<beat_t, 128> kq("kq");
  kq_fetch(qkv_k, p, kq);
  qk_stage(kq, p, ss);
  sm_stage(p, ss, ps, pe, ls);
  pv_stage(qkv_v, p, ps, pe, ls, ow, oa);
  o_writer(out, p, ow, oa);
}

}  // namespace attn
