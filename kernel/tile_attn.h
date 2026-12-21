// Unified-tile attention (v11): flash-style attention on a TTM x TC matrix unit (the same PE
// structure as the GEMM engine), with the softmax fused one key block behind the matrix unit.
//
// Numerics: spec_ops.h attention_flash<M> (M = 16, or 8 = packed p8 for hd 32), bit-exact.
//   Online softmax over SB-key blocks (SB = 32 for 16-bit, 64 for p8) with an INTEGER running
//   max, so the O / l rescale by 2^(m - m') is an exponent shift (ldexp_flush).
//
// Matrix-unit mappings (PE (i, c): i < TTM rows of the A side, c < TC columns of the W side):
//   QK 16-bit  A = Q row 2mg+i (block kb of hd), W = K key 32s+c        -> score (row, key)
//   QK p8      A = Q row 2mg+i,                 W = K keys 64s+2c, +1 packed -> two scores
//   PV 16-bit  A = P row 2mg+i (32 keys),       W = V^T column 32ct+c   -> O(row, col)
//   PV p8      A = V^T column 2mg'+i (32 keys), W = P rows 2c, 2c+1 packed -> O(2c+q, col)
// A query block is QB = 64 rows (TC query pairs in the p8 PV mapping).
//
// Step s of a query block (s = 0 .. nsb + 1): QK(s) if s < nsb, then PV(s - 2) if s >= 2; the
// softmax of block s - 1 runs alongside, one row per cycle (a step lasts at least QB cycles).
#pragma once
#include "attention.h"

namespace tattn {
using namespace attn;

static const int TTM = 2;            // matrix-unit rows
static const int TC = 32;            // matrix-unit columns
static const int QB = 64;            // queries per block
static const int TQG = QB / TTM;     // row groups per query block
static const int WD = 256;           // W-side entries per column bank: K (128) + 16-bit V^T (128)
static const int WK0 = 0, WV0 = 128;
static const int AD = 4096 + 64;     // A-side entries per row bank: Q (64) + p8 V^T (4096)
static const int AQ0 = 0, AV0 = 64;

struct Params {
  int n;              // keys (multiple of 32; p8: of 64)
  int q0, nq;         // query rows
  int d, hd;          // width, head dim (64 or 32)
  int p8;             // packed 8-bit (hd 32)
  int rows_alloc, out_rows_alloc;
  int h0, h1;
};

inline int ceil_i(float x) {
#pragma HLS INLINE
  const int t = arith::f2i_trunc(x);
  return x > (float)t ? t + 1 : t;
}

// HBM side: per head the K blocks, the V blocks, then per query block its Q rows (linear runs).
static void fetch(const beat_t* qkv, Params p, hls::stream<beat_t>& fq) {
  const int HB = p.hd / BLK, cbk = p.d / BLK, cbv = 2 * p.d / BLK;
  const int nqb = (p.nq + QB - 1) / QB;
  for (int h = p.h0; h < p.h1; ++h) {
    for (int b = 0; b < HB; ++b)
      for (int j = 0; j < p.n; ++j) {
#pragma HLS PIPELINE II=1
        fq.write(qkv[(size_t)(cbk + h * HB + b) * p.rows_alloc + j]);
      }
    for (int b = 0; b < HB; ++b)
      for (int j = 0; j < p.n; ++j) {
#pragma HLS PIPELINE II=1
        fq.write(qkv[(size_t)(cbv + h * HB + b) * p.rows_alloc + j]);
      }
    for (int qb = 0; qb < nqb; ++qb)
      for (int b = 0; b < HB; ++b) {
        const int nv = (p.nq - qb * QB) < QB ? (p.nq - qb * QB) : QB;
        const size_t base = (size_t)(h * HB + b) * p.rows_alloc + p.q0 + qb * QB;
        for (int r = 0; r < nv; ++r) {
#pragma HLS PIPELINE II=1
          fq.write(qkv[base + r]);
        }
      }
  }
}

static void core(hls::stream<beat_t>& fq, Params p, hls::stream<beat_t>& ow) {
  static beat_t Wm[TC][WD];
#pragma HLS ARRAY_PARTITION variable=Wm dim=1 complete
#pragma HLS BIND_STORAGE variable=Wm type=ram_t2p impl=bram
  static ap_uint<16> We[TC][WD];
#pragma HLS ARRAY_PARTITION variable=We dim=1 complete
  static beat_t Am[TTM][AD];
#pragma HLS ARRAY_PARTITION variable=Am dim=1 complete
#pragma HLS BIND_STORAGE variable=Am type=ram_t2p impl=uram
  static int8_t Ae[TTM][AD];
#pragma HLS ARRAY_PARTITION variable=Ae dim=1 complete
  static beat_t Pa[TTM][3 * TQG];          // 16-bit P (A side), 3 key blocks in flight
#pragma HLS ARRAY_PARTITION variable=Pa dim=1 complete
  static int8_t Pae[TTM][3 * TQG];
#pragma HLS ARRAY_PARTITION variable=Pae dim=1 complete
  static ap_uint<1024> Pw[TC][3];          // p8 P (W side): rows 2c, 2c+1 packed, 2 x 32 keys
#pragma HLS ARRAY_PARTITION variable=Pw dim=1 complete
  static ap_uint<32> Pwe[TC][3];           // exps (q0 kk0, q1 kk0, q0 kk1, q1 kk1)
#pragma HLS ARRAY_PARTITION variable=Pwe dim=1 complete
  static float S[2][TTM][64][TQG];         // raw scores of one key block (double buffered)
#pragma HLS ARRAY_PARTITION variable=S dim=1 complete
#pragma HLS ARRAY_PARTITION variable=S dim=2 complete
#pragma HLS ARRAY_PARTITION variable=S dim=3 complete
  static float smax[2][TTM][TQG];
#pragma HLS ARRAY_PARTITION variable=smax dim=1 complete
#pragma HLS ARRAY_PARTITION variable=smax dim=2 complete
  static int Mx[QB];
  static float Lr[QB];
  static int dsh[3][QB];
#pragma HLS ARRAY_PARTITION variable=dsh complete dim=0
  static float oacc[TTM][TC][64];
#pragma HLS ARRAY_PARTITION variable=oacc dim=1 complete
#pragma HLS ARRAY_PARTITION variable=oacc dim=2 complete
  static float sacc[TTM][TC][TQG];
#pragma HLS ARRAY_PARTITION variable=sacc dim=1 complete
#pragma HLS ARRAY_PARTITION variable=sacc dim=2 complete
  static const arith::Exp2Table T;

  const bool m8 = p.p8 != 0;
  const int HB = p.hd / BLK, nkb = p.n / BLK;
  const int SB = m8 ? 64 : 32, nsb = p.n / SB;
  const float csc = softmax_scale(p.hd);
  const int nqb = (p.nq + QB - 1) / QB;
  const int qk_len = HB * TQG;                    // QK iterations per key block
  const int pv_len = m8 ? 2 * (TQG / 2) : HB * TQG;   // p8: kk x 16 column groups; 16-bit: ct x 32

  for (int h = p.h0; h < p.h1; ++h) {
    // ---- K of the head -> W side
    {
      beat_t kprev = 0;
      int pe0 = 0;
      for (int b = 0; b < HB; ++b)
        for (int j = 0; j < p.n; ++j) {
#pragma HLS PIPELINE II=1
          beat_t q;
          const int e = quant_beat(fq.read(), q, m8);
          if (m8) {
            if (j & 1) {
              const int c = (j & 63) >> 1, a = WK0 + (j >> 6);
              Wm[c][a] = pack_bytes(kprev, q);
              We[c][a] = (ap_uint<16>)(((ap_uint<16>)(ap_uint<8>)e << 8) | (ap_uint<8>)pe0);
            }
            kprev = q;
            pe0 = e;
          } else {
            const int c = j & 31, a = WK0 + (j >> 5) * HB + b;
            Wm[c][a] = q;
            We[c][a] = (ap_uint<16>)(ap_uint<8>)e;
          }
        }
    }
    // ---- V of the head: 32 keys x 32 columns transposed in a shift register, then quantised
    // per column (32 keys): 16-bit -> W side column bank, p8 -> A side row bank
    for (int b = 0; b < HB; ++b)
      for (int kb = 0; kb < nkb; ++kb) {
        ap_uint<16> sr[BLK][BLK];   // sr[column][key]
#pragma HLS ARRAY_PARTITION variable=sr dim=0 complete
        for (int st = 0; st < 2 * BLK; ++st) {
#pragma HLS PIPELINE II=1
          if (st < BLK) {
            beat_t x = fq.read();
            for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
              for (int i = 0; i < BLK - 1; ++i) {
#pragma HLS UNROLL
                sr[k][i] = sr[k][i + 1];
              }
              sr[k][BLK - 1] = (uint16_t)x.range(16 * k + 15, 16 * k);
            }
          } else {
            const int k = st - BLK, col = b * BLK + k;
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
            beat_t qb;
            const int e = quant_beat(col16, qb, m8);
            if (m8) {
              const int a = AV0 + (col >> 1) * nkb + kb;
              Am[col & 1][a] = qb;
              Ae[col & 1][a] = (int8_t)e;
            } else {
              const int a = WV0 + (col >> 5) * nkb + kb;
              Wm[col & 31][a] = qb;
              We[col & 31][a] = (ap_uint<16>)(ap_uint<8>)e;
            }
          }
        }
      }

    for (int qb = 0; qb < nqb; ++qb) {
      const int nv = (p.nq - qb * QB) < QB ? (p.nq - qb * QB) : QB;
      // ---- Q rows of the block -> A side (rows past nv: zero, empty exponent)
      for (int b = 0; b < HB; ++b)
        for (int r = 0; r < QB; ++r) {
#pragma HLS PIPELINE II=1
          beat_t q = 0;
          int e = arith::EXP_NONE;
          if (r < nv) e = quant_beat(fq.read(), q, m8);
          const int a = AQ0 + (r >> 1) * HB + b;
          Am[r & 1][a] = q;
          Ae[r & 1][a] = (int8_t)e;
        }

      // ---- steps
      ap_uint<1024> ppend = 0;        // p8: quantised P bytes of the even row, waiting for its pair
      ap_uint<16> epend = 0;
      for (int s = 0; s < nsb + 2; ++s) {
        const bool do_qk = s < nsb, do_sm = s >= 1 && s - 1 < nsb, do_pv = s >= 2;
        const int len_mu = (do_qk ? qk_len : 0) + (do_pv ? pv_len : 0);
        const int len = do_sm && len_mu < QB ? QB : len_mu;
        const int sp = s - 2, sbuf = s & 1, rbuf = (s - 1) & 1;
        for (int it = 0; it < len; ++it) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=oacc type=inter false
#pragma HLS DEPENDENCE variable=sacc type=inter false
#pragma HLS DEPENDENCE variable=S type=inter false
#pragma HLS DEPENDENCE variable=smax type=inter false
#pragma HLS DEPENDENCE variable=Lr type=inter false
#pragma HLS DEPENDENCE variable=Mx type=inter false
#pragma HLS DEPENDENCE variable=Pa type=inter false
#pragma HLS DEPENDENCE variable=Pw type=inter false
          // ================= matrix unit
          const bool qk = do_qk && it < qk_len;
          const bool pv = do_pv && it >= (do_qk ? qk_len : 0) && it < len_mu;
          const int iq = it, ip = it - (do_qk ? qk_len : 0);
          // QK: kb outer, mg inner. PV 16-bit: ct outer, mg inner. PV p8: kk outer, mg' inner.
          const int qkb = iq / TQG, qmg = iq % TQG;
          // (idle / padding iterations also form addresses: keep them in range)
          const int pv_hi = (m8 ? ip / (TQG / 2) : ip / TQG) & 1, pv_lo = m8 ? ip % (TQG / 2) : ip % TQG;
          const int spa = sp < 0 ? 0 : sp, sp3 = spa % 3;
          beat_t av[TTM];
          int ea[TTM];
          for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
            if (qk) {
              const int a = AQ0 + qmg * HB + qkb;
              av[i] = Am[i][a];
              ea[i] = Ae[i][a];
            } else if (m8) {        // PV p8: V^T column 2 mg' + i, 32-key block 2 sp + kk
              const int a = AV0 + pv_lo * nkb + 2 * spa + pv_hi;
              av[i] = Am[i][a];
              ea[i] = Ae[i][a];
            } else {                // PV 16-bit: P row 2 mg + i
              const int a = sp3 * TQG + pv_lo;
              av[i] = Pa[i][a];
              ea[i] = Pae[i][a];
            }
          }
          float sc[TTM][64];
#pragma HLS ARRAY_PARTITION variable=sc complete dim=0
          float rmax[TTM];
          for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
            beat_t wv;
            int ew0, ew1;
            if (qk) {
              const int a = m8 ? WK0 + s : WK0 + s * HB + qkb;
              wv = Wm[c][a];
              ew0 = (int)(ap_int<8>)We[c][a].range(7, 0);
              ew1 = (int)(ap_int<8>)We[c][a].range(15, 8);
            } else if (m8) {
              const ap_uint<1024> pw = Pw[c][sp3];
              wv = pv_hi ? (beat_t)pw.range(1023, 512) : (beat_t)pw.range(511, 0);
              const ap_uint<32> pe = Pwe[c][sp3];
              ew0 = (int)(ap_int<8>)pe.range(16 * pv_hi + 7, 16 * pv_hi);
              ew1 = (int)(ap_int<8>)pe.range(16 * pv_hi + 15, 16 * pv_hi + 8);
            } else {
              const int a = WV0 + pv_hi * nkb + spa;
              wv = Wm[c][a];
              ew0 = (int)(ap_int<8>)We[c][a].range(7, 0);
              ew1 = 0;
            }
            for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
              ap_int<48> lo, hi;
              slot_dot(av[i], wv, m8, lo, hi);
              ap_int<21> d1, d2;
              unpack_dots(lo, hi, d1, d2);
              const float x0 = scaled(m8 ? (ap_int<48>)d1 : (ap_int<48>)(lo + hi), ea[i], ew0, m8 ? SH8 : SH16);
              const float x1 = scaled20(d2, ea[i], ew1, SH8);
              if (qk) {
                const float s0 = (qkb == 0 ? 0.0f : sacc[i][c][qmg]) + x0;
                const float s1 = 0.0f + x1;
                sacc[i][c][qmg] = s0;
                if (m8) { sc[i][2 * c] = s0; sc[i][2 * c + 1] = s1; }
                else { sc[i][c] = s0; sc[i][c + 32] = -3.0e38f; }
              } else if (pv) {
                if (m8) {
                  for (int q = 0; q < 2; ++q) {
#pragma HLS UNROLL
                    const int oa = pv_lo * 2 + q, row = 2 * c + q;
                    const float xq = q ? x1 : x0;
                    const float base = pv_hi == 0 ? (sp == 0 ? 0.0f : arith::ldexp_flush(oacc[i][c][oa], dsh[sp3][row]))
                                                  : oacc[i][c][oa];
                    oacc[i][c][oa] = base + xq;
                  }
                } else {
                  const int oa = pv_hi * TQG + pv_lo, row = 2 * pv_lo + i;
                  const float base = sp == 0 ? 0.0f : arith::ldexp_flush(oacc[i][c][oa], dsh[sp3][row]);
                  oacc[i][c][oa] = base + x0;
                }
              }
            }
          }
          if (qk && qkb == HB - 1) {
            for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
              float mx = -3.0e38f;
              for (int k = 0; k < 64; ++k) {
#pragma HLS UNROLL
                S[sbuf][i][k][qmg] = sc[i][k];
                mx = fmaxb(mx, sc[i][k]);
              }
              smax[sbuf][i][qmg] = mx;
            }
          }

          // ================= softmax of block s - 1, row r = it
          if (do_sm && it < QB) {
            const int r = it, i = r & 1, mg = r >> 1;
            const bool first = (s - 1) == 0;
            const float tb = smax[rbuf][i][mg] * csc;
            const int cb = ceil_i(tb);
            const int mold = Mx[r];
            const int mb = (first || cb > mold) ? cb : mold;
            const int dd = first ? 0 : mold - mb;
            const float mbf = (float)mb;
            float pr[64];
            for (int k = 0; k < 64; ++k) {
#pragma HLS UNROLL
              const float t = S[rbuf][i][k][mg] * csc;
              pr[k] = k < SB ? arith::exp2_lut(T.t, t - mbf) : 0.0f;
            }
            // tree sums (spec tree32)
            float tr[64];
            for (int k = 0; k < 64; ++k) {
#pragma HLS UNROLL
              tr[k] = pr[k];
            }
            for (int w = 32; w >= 1; w >>= 1) {
#pragma HLS UNROLL
              for (int k = 0; k < w; ++k) {
#pragma HLS UNROLL
                tr[k] = tr[2 * k] + tr[2 * k + 1];
              }
            }
            // tr[0] = tree over 64 = tree32(p[0:32]) + tree32(p[32:64]); 16-bit uses p[0:32] only
            // (p[32:64] = 0, and x + 0 = x for x > 0)
            const float ps = tr[0];
            Lr[r] = (first ? 0.0f : arith::ldexp_flush(Lr[r], dd)) + ps;
            Mx[r] = mb;
            dsh[(s - 1) % 3][r] = dd;
            if (m8) {
              ap_uint<1024> pb = 0;
              ap_uint<16> eb = 0;
              for (int hh = 0; hh < 2; ++hh) {
#pragma HLS UNROLL
                int32_t q[BLK];
                const int e = arith::quant_block<8, BLK>(pr + BLK * hh, BLK, q);
                eb.range(8 * hh + 7, 8 * hh) = (ap_uint<8>)e;
                for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
                  pb.range(512 * hh + 16 * k + 7, 512 * hh + 16 * k) = (ap_uint<8>)(ap_int<8>)q[k];
                }
              }
              if (i == 0) {
                ppend = pb;
                epend = eb;
              } else {
                ap_uint<1024> w = ppend;
                for (int hh = 0; hh < 2; ++hh)
                  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
                    w.range(512 * hh + 16 * k + 15, 512 * hh + 16 * k + 8) = pb.range(512 * hh + 16 * k + 7, 512 * hh + 16 * k);
                  }
                Pw[mg][(s - 1) % 3] = w;
                ap_uint<32> e4;
                e4.range(7, 0) = epend.range(7, 0);
                e4.range(15, 8) = eb.range(7, 0);
                e4.range(23, 16) = epend.range(15, 8);
                e4.range(31, 24) = eb.range(15, 8);
                Pwe[mg][(s - 1) % 3] = e4;
              }
            } else {
              int32_t q[BLK];
              const int e = arith::quant_block<16, BLK>(pr, BLK, q);
              beat_t pb;
              for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
                pb.range(16 * k + 15, 16 * k) = (ap_int<16>)q[k];
              }
              Pa[i][((s - 1) % 3) * TQG + mg] = pb;
              Pae[i][((s - 1) % 3) * TQG + mg] = (int8_t)e;
            }
          }
        }
      }

      // ---- output: O * (1 / l), FP16, row beats
      float il[QB];
#pragma HLS ARRAY_PARTITION variable=il complete
      for (int r = 0; r < QB; ++r) {
#pragma HLS PIPELINE II=1
        il[r] = 1.0f / Lr[r];
      }
      if (m8) {
        // oacc[i][c][2 mg' + q] = O(query 2c + q, column 2 mg' + i): gather into row registers
        ap_uint<16> tr[QB][BLK];
#pragma HLS ARRAY_PARTITION variable=tr complete dim=0
        for (int g = 0; g < TQG; ++g) {   // g = 2 mg' + q
#pragma HLS PIPELINE II=1
          const int mgp = g >> 1, q = g & 1;
          for (int c = 0; c < TC; ++c)
            for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
              tr[2 * c + q][2 * mgp + i] = arith::f32_to_f16(oacc[i][c][g] * il[2 * c + q]);
            }
        }
        for (int r = 0; r < nv; ++r) {
#pragma HLS PIPELINE II=1
          beat_t o;
          for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
            o.range(16 * k + 15, 16 * k) = tr[r][k];
          }
          ow.write(o);
        }
      } else {
        for (int ct = 0; ct < HB; ++ct)
          for (int r = 0; r < nv; ++r) {
#pragma HLS PIPELINE II=1
            const int i = r & 1, mg = r >> 1;
            beat_t o;
            for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
              o.range(16 * c + 15, 16 * c) = arith::f32_to_f16(oacc[i][c][ct * TQG + mg] * il[r]);
            }
            ow.write(o);
          }
      }
    }
  }
}

static void writer(beat_t* out, Params p, hls::stream<beat_t>& ow) {
  const int HB = p.hd / BLK, nqb = (p.nq + QB - 1) / QB;
  for (int h = p.h0; h < p.h1; ++h)
    for (int qb = 0; qb < nqb; ++qb) {
      const int nv = (p.nq - qb * QB) < QB ? (p.nq - qb * QB) : QB;
      for (int b = 0; b < HB; ++b) {
        const size_t base = (size_t)(h * HB + b) * p.out_rows_alloc + qb * QB;
        for (int r = 0; r < nv; ++r) {
#pragma HLS PIPELINE II=1
          out[base + r] = ow.read();
        }
      }
    }
}

static void run(const beat_t* qkv, beat_t* out, Params p) {
#pragma HLS DATAFLOW
  hls::stream<beat_t, 128> fq("fq");
  hls::stream<beat_t, 128> ow("ow");
  fetch(qkv, p, fq);
  core(fq, p, ow);
  writer(out, p, ow);
}

}  // namespace tattn
