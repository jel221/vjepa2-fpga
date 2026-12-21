// Reference operations of the accelerator's arithmetic, shared by spec_model.cpp and the
// C-simulation testbenches. See spec_model.cpp for the dataflow they implement.
#pragma once
#include <cmath>
#include <cstring>
#include <vector>

#include "arith.h"

using namespace arith;
typedef std::vector<float> F32;

// ---------------------------------------------------------------- BFP matrices
// A BFP matrix [rows, K] blocked along K: mantissas (as exact doubles) and exponents.
struct BFP {
  int rows = 0, K = 0, B = 0, nb = 0;
  std::vector<double> q;     // rows * nb * B
  std::vector<int> e;        // rows * nb
};

template <int M, int B>
BFP quantize(const float* x, int rows, int K) {
  BFP r; r.rows = rows; r.K = K; r.B = B; r.nb = (K + B - 1) / B;
  r.q.assign((size_t)rows * r.nb * B, 0.0); r.e.assign((size_t)rows * r.nb, EXP_NONE);
#pragma omp parallel for
  for (int i = 0; i < rows; ++i)
    for (int b = 0; b < r.nb; ++b) {
      int32_t q[B];
      int n = K - b * B < B ? K - b * B : B;
      r.e[(size_t)i * r.nb + b] = quant_block<M, B>(x + (size_t)i * K + b * B, n, q);
      for (int k = 0; k < B; ++k) r.q[((size_t)i * r.nb + b) * B + k] = q[k];
    }
  return r;
}

// out[i, j] = sum_b scale * dot(A_ib, W_jb) (+ bias): FP32 accumulation in block order.
template <int M>
void gemm_ref(const BFP& A, const BFP& W, const float* bias, float* out) {
  const int n = A.rows, N = W.rows, nb = A.nb, B = A.B;
#pragma omp parallel for collapse(2) schedule(static)
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int b = 0; b < nb; ++b) {
        const double* a = &A.q[((size_t)i * nb + b) * B];
        const double* w = &W.q[((size_t)j * nb + b) * B];
        double s = 0.0;
        for (int k = 0; k < B; ++k) s += a[k] * w[k];          // exact integer
        acc += (float)s * block_scale<M>(A.e[(size_t)i * nb + b], W.e[(size_t)j * nb + b]);
      }
      out[(size_t)i * N + j] = acc + (bias ? bias[j] : 0.0f);
    }
}

// ---------------------------------------------------------------- attention
// q [nq, d] (rows qrow0..), k, v [n, d], all FP16-rounded FP32. out [nq, d] (FP32).
// Rounding order of the attention engine (attention.h): score = sum over hd blocks; two-pass
// softmax with the exact row max; per 32-key block psum = sequential sum of the unrounded p,
// row sum l = l0 + l1 and PV accumulators o = (a0 + a1) split by key-block parity.
template <int M, int B>
void attention(const float* q, int nq, const float* k, const float* v, int n, int d, int hd, float* out) {
  static const Exp2Table T;
  const int heads = d / hd, nkb = (n + B - 1) / B, hb = (hd + B - 1) / B;
  const float c = 1.4426950408889634f / (hd == 64 ? 8.0f : 5.656854249492381f);   // log2(e) / sqrt(hd)
  for (int h = 0; h < heads; ++h) {
    F32 qh((size_t)nq * hd), kh((size_t)n * hd), vt((size_t)hd * n);
    for (int i = 0; i < nq; ++i) for (int j = 0; j < hd; ++j) qh[(size_t)i * hd + j] = q[(size_t)i * d + h * hd + j];
    for (int i = 0; i < n; ++i) for (int j = 0; j < hd; ++j) {
      kh[(size_t)i * hd + j] = k[(size_t)i * d + h * hd + j];
      vt[(size_t)j * n + i] = v[(size_t)i * d + h * hd + j];
    }
    BFP Q = quantize<M, B>(qh.data(), nq, hd), K = quantize<M, B>(kh.data(), n, hd), V = quantize<M, B>(vt.data(), hd, n);
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < nq; ++i) {
      std::vector<float> t(n);
      float m = -3.0e38f;
      for (int j = 0; j < n; ++j) {
        float s = 0.0f;
        for (int b = 0; b < hb; ++b) {
          const double* a = &Q.q[((size_t)i * hb + b) * B];
          const double* w = &K.q[((size_t)j * hb + b) * B];
          double dsum = 0.0;
          for (int x = 0; x < B; ++x) dsum += a[x] * w[x];
          float vb = (float)dsum * block_scale<M>(Q.e[(size_t)i * hb + b], K.e[(size_t)j * hb + b]);
          s = (b == 0) ? vb : s + vb;
        }
        t[j] = s * c;
        if (t[j] > m) m = t[j];
      }
      float l2[2] = {0.0f, 0.0f}, acc[2][64] = {{0}};
      for (int kb = 0; kb < nkb; ++kb) {
        const int k0 = kb * B, nk = n - k0 < B ? n - k0 : B;
        float p[32], psum = 0.0f;
        for (int j = 0; j < nk; ++j) { p[j] = exp2_lut(T.t, t[k0 + j] - m); psum += p[j]; }
        l2[kb & 1] += psum;
        int32_t pq[32];
        int ep = quant_block<M, B>(p, nk, pq);
        for (int x = 0; x < hd; ++x) {
          const double* vv = &V.q[((size_t)x * nkb + kb) * B];
          double dsum = 0.0;
          for (int j = 0; j < nk; ++j) dsum += pq[j] * vv[j];
          acc[kb & 1][x] += (float)dsum * block_scale<M>(ep, V.e[(size_t)x * nkb + kb]);
        }
      }
      float l = nkb > 1 ? l2[0] + l2[1] : l2[0];
      const float il = 1.0f / l;   // one reciprocal per query row, then multiplies
      for (int x = 0; x < hd; ++x)
        out[(size_t)i * d + h * hd + x] = (nkb > 1 ? acc[0][x] + acc[1][x] : acc[0][x]) * il;
    }
  }
}


// Experiment (v10 design study): mixed mantissa widths per operand, blocks of 32, same
// rounding order as attention<M, B>.
inline float scale_mx(int ea, int eb, int ma, int mb) {
  if (ea == EXP_NONE || eb == EXP_NONE) return 0.0f;
  return pow2i(ea + eb - (ma - 2) - (mb - 2));
}
template <int MQ, int MK, int MP, int MV>
void attention_mx(const float* q, int nq, const float* k, const float* v, int n, int d, int hd, float* out) {
  static const Exp2Table T;
  const int B = 32;
  const int heads = d / hd, nkb = (n + B - 1) / B, hb = (hd + B - 1) / B;
  const float c = 1.4426950408889634f / (hd == 64 ? 8.0f : 5.656854249492381f);
  for (int h = 0; h < heads; ++h) {
    F32 qh((size_t)nq * hd), kh((size_t)n * hd), vt((size_t)hd * n);
    for (int i = 0; i < nq; ++i) for (int j = 0; j < hd; ++j) qh[(size_t)i * hd + j] = q[(size_t)i * d + h * hd + j];
    for (int i = 0; i < n; ++i) for (int j = 0; j < hd; ++j) {
      kh[(size_t)i * hd + j] = k[(size_t)i * d + h * hd + j];
      vt[(size_t)j * n + i] = v[(size_t)i * d + h * hd + j];
    }
    BFP Q = quantize<MQ, 32>(qh.data(), nq, hd), K = quantize<MK, 32>(kh.data(), n, hd), V = quantize<MV, 32>(vt.data(), hd, n);
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < nq; ++i) {
      std::vector<float> t(n);
      float m = -3.0e38f;
      for (int j = 0; j < n; ++j) {
        float s = 0.0f;
        for (int b = 0; b < hb; ++b) {
          const double* a = &Q.q[((size_t)i * hb + b) * B];
          const double* w = &K.q[((size_t)j * hb + b) * B];
          double dsum = 0.0;
          for (int x = 0; x < B; ++x) dsum += a[x] * w[x];
          float vb = (float)dsum * scale_mx(Q.e[(size_t)i * hb + b], K.e[(size_t)j * hb + b], MQ, MK);
          s = (b == 0) ? vb : s + vb;
        }
        t[j] = s * c;
        if (t[j] > m) m = t[j];
      }
      float l2[2] = {0.0f, 0.0f}, acc[2][64] = {{0}};
      for (int kb = 0; kb < nkb; ++kb) {
        const int k0 = kb * B, nk = n - k0 < B ? n - k0 : B;
        float p[32], psum = 0.0f;
        for (int j = 0; j < nk; ++j) { p[j] = exp2_lut(T.t, t[k0 + j] - m); psum += p[j]; }
        l2[kb & 1] += psum;
        int32_t pq[32];
        int ep = quant_block<MP, 32>(p, nk, pq);
        for (int x = 0; x < hd; ++x) {
          const double* vv = &V.q[((size_t)x * nkb + kb) * B];
          double dsum = 0.0;
          for (int j = 0; j < nk; ++j) dsum += pq[j] * vv[j];
          acc[kb & 1][x] += (float)dsum * scale_mx(ep, V.e[(size_t)x * nkb + kb], MP, MV);
        }
      }
      float l = nkb > 1 ? l2[0] + l2[1] : l2[0];
      const float il = 1.0f / l;
      for (int x = 0; x < hd; ++x)
        out[(size_t)i * d + h * hd + x] = (nkb > 1 ? acc[0][x] + acc[1][x] : acc[0][x]) * il;
    }
  }
}

// Packed 8-bit attention (predictor, hd 32; v10 "lean p8"): bfp8 blocks of 32 for Q, K
// (along hd), V^T and P (along keys) -- one exponent per block, so a packed DSP slot yields two
// exact integer dots (the 16-lane halves are unpacked and added as integers) and two
// conversions. Rounding order: score = one block dot; per 32-key block psum = sequential sum
// of the unrounded p into l2[kb & 1]; PV block products into acc[kb & 3];
// out = ((a0 + a1) + (a2 + a3)) * (1 / (l0 + l1)).
inline void attention8(const float* q, int nq, const float* k, const float* v, int n, int d, int hd, float* out) {
  static const Exp2Table T;
  const int heads = d / hd, nkb = n / 32;
  const float c = 1.4426950408889634f / 5.656854249492381f;   // log2(e) / sqrt(32)
  for (int h = 0; h < heads; ++h) {
    F32 qh((size_t)nq * hd), kh((size_t)n * hd), vt((size_t)hd * n);
    for (int i = 0; i < nq; ++i) for (int j = 0; j < hd; ++j) qh[(size_t)i * hd + j] = q[(size_t)i * d + h * hd + j];
    for (int i = 0; i < n; ++i) for (int j = 0; j < hd; ++j) {
      kh[(size_t)i * hd + j] = k[(size_t)i * d + h * hd + j];
      vt[(size_t)j * n + i] = v[(size_t)i * d + h * hd + j];
    }
    BFP Q = quantize<8, 32>(qh.data(), nq, hd), K = quantize<8, 32>(kh.data(), n, hd), V = quantize<8, 32>(vt.data(), hd, n);
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < nq; ++i) {
      std::vector<float> t(n);
      float m = -3.0e38f;
      for (int j = 0; j < n; ++j) {
        const double* a = &Q.q[(size_t)i * 32];
        const double* w = &K.q[(size_t)j * 32];
        double dsum = 0.0;
        for (int x = 0; x < 32; ++x) dsum += a[x] * w[x];
        t[j] = ((float)dsum * block_scale<8>(Q.e[i], K.e[j])) * c;
        if (t[j] > m) m = t[j];
      }
      float l2[2] = {0.0f, 0.0f}, acc[4][32] = {{0}};
      for (int kb = 0; kb < nkb; ++kb) {
        const int k0 = kb * 32;
        float p[32], psum = 0.0f;
        for (int j = 0; j < 32; ++j) { p[j] = exp2_lut(T.t, t[k0 + j] - m); psum += p[j]; }
        l2[kb & 1] += psum;
        int32_t pq[32];
        int ep = quant_block<8, 32>(p, 32, pq);
        for (int x = 0; x < hd; ++x) {
          const double* vv = &V.q[((size_t)x * nkb + kb) * 32];
          double dsum = 0.0;
          for (int j = 0; j < 32; ++j) dsum += pq[j] * vv[j];
          acc[kb & 3][x] += (float)dsum * block_scale<8>(ep, V.e[(size_t)x * nkb + kb]);
        }
      }
      const float il = 1.0f / (l2[0] + l2[1]);
      for (int x = 0; x < hd; ++x)
        out[(size_t)i * d + h * hd + x] = ((acc[0][x] + acc[1][x]) + (acc[2][x] + acc[3][x])) * il;
    }
  }
}


// pairwise tree sum of 32 values: ((v0 + v1) + (v2 + v3)) + ... (one level per adder stage)
inline float tree32(const float* v) {
  float a[32];
  for (int k = 0; k < 32; ++k) a[k] = v[k];
  for (int w = 16; w >= 1; w >>= 1)
    for (int k = 0; k < w; ++k) a[k] = a[2 * k] + a[2 * k + 1];
  return a[0];
}

// Flash-style attention of the unified tile (v11): online softmax over key blocks of SB keys
// (SB = 32 for 16-bit, 64 for packed 8-bit); M-bit BFP (blocks of 32) for Q, K, V and P.
// Rounding order (the tile's): score = hd blocks summed in order (0 + v0 + v1), t = score * c;
// per softmax block: integer running max m' = max(m, ceil(max t)) (softmax is shift-invariant,
// so any upper bound works; an integer one makes a = 2^(m - m') an exact power of two, i.e. the
// O / l rescale is an exponent shift, ldexp_flush); p = 2^(t - m') through exp2_lut;
// l = l * a + ps with ps = tree32(p) (SB 32) or tree32(p[0:32]) + tree32(p[32:64]) (SB 64);
// P quantised per 32-key block; o = o * a + v0 (+ v1 for the second 32-key block).
// out = o * (1 / l). n must be a multiple of SB.
template <int M>
void attention_flash(const float* q, int nq, const float* k, const float* v, int n, int d, int hd, float* out) {
  static const Exp2Table T;
  const int B = 32, SB = M == 8 ? 64 : 32, heads = d / hd, nkb = n / B, hb = hd / B;
  const float c = 1.4426950408889634f / (hd == 64 ? 8.0f : 5.656854249492381f);
  for (int h = 0; h < heads; ++h) {
    F32 qh((size_t)nq * hd), kh((size_t)n * hd), vt((size_t)hd * n);
    for (int i = 0; i < nq; ++i) for (int j = 0; j < hd; ++j) qh[(size_t)i * hd + j] = q[(size_t)i * d + h * hd + j];
    for (int i = 0; i < n; ++i) for (int j = 0; j < hd; ++j) {
      kh[(size_t)i * hd + j] = k[(size_t)i * d + h * hd + j];
      vt[(size_t)j * n + i] = v[(size_t)i * d + h * hd + j];
    }
    BFP Q = quantize<M, 32>(qh.data(), nq, hd), K = quantize<M, 32>(kh.data(), n, hd), V = quantize<M, 32>(vt.data(), hd, n);
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < nq; ++i) {
      float m = -3.0e38f, l = 0.0f, o[64] = {0};
      for (int k0 = 0; k0 < n; k0 += SB) {
        float t[64], tb = -3.0e38f;
        for (int j = 0; j < SB; ++j) {
          float s = 0.0f;
          for (int b = 0; b < hb; ++b) {
            const double* a = &Q.q[((size_t)i * hb + b) * B];
            const double* w = &K.q[((size_t)(k0 + j) * hb + b) * B];
            double dsum = 0.0;
            for (int x = 0; x < B; ++x) dsum += a[x] * w[x];
            float vb = (float)dsum * block_scale<M>(Q.e[(size_t)i * hb + b], K.e[(size_t)(k0 + j) * hb + b]);
            s = s + vb;
          }
          t[j] = s * c;
          if (t[j] > tb) tb = t[j];
        }
        const float cb = std::ceil(tb);
        const float mb = (k0 == 0 || cb > m) ? cb : m;
        const int dsh = k0 == 0 ? 0 : (int)(m - mb);                 // <= 0: rescale by 2^dsh
        float p[64];
        for (int j = 0; j < SB; ++j) p[j] = exp2_lut(T.t, t[j] - mb);
        const float ps = SB == 32 ? tree32(p) : tree32(p) + tree32(p + 32);
        l = (k0 == 0 ? 0.0f : ldexp_flush(l, dsh)) + ps;
        for (int hh = 0; hh < SB / B; ++hh) {
          const int kb = k0 / B + hh;
          int32_t pq[32];
          int ep = quant_block<M, 32>(p + B * hh, B, pq);
          for (int x = 0; x < hd; ++x) {
            const double* vv = &V.q[((size_t)x * nkb + kb) * B];
            double dsum = 0.0;
            for (int j = 0; j < B; ++j) dsum += pq[j] * vv[j];
            const float vb = (float)dsum * block_scale<M>(ep, V.e[(size_t)x * nkb + kb]);
            o[x] = hh == 0 ? (k0 == 0 ? 0.0f : ldexp_flush(o[x], dsh)) + vb : o[x] + vb;
          }
        }
        m = mb;
      }
      const float il = 1.0f / l;
      for (int x = 0; x < hd; ++x) out[(size_t)i * d + h * hd + x] = o[x] * il;
    }
  }
}

// ---------------------------------------------------------------- fixed-point softmax (v11 fx)
// The flash softmax with integer arithmetic after one FP32 multiply per score (tile vector
// unit without FP adders):
//   K_j = rnd(s_j * c * 64)                      (round half away from zero; c = log2 e / sqrt hd)
//   cb = ceil(max_j K_j / 64), m' = max(m, cb) (first block: cb), dsh = m - m'
//   k_j = K_j - 64 m' <= 0, ip_j = k_j >> 6, fr_j = k_j & 63, p_j = T16[fr_j] * 2^(ip_j - 15)
//   with T16 = arith.h FX_T16 (16-bit table), fx_rnd / fx_qmant from arith.h
//   block sum: E = max ip_j, ps = 2^(E - 15) * sum_j (T16[fr_j] >> (E - ip_j))  (integer)
//   l = 2^dsh l + ps (FP32); P quantised per 32-key block as quant_block<M, 32> of the exact p_j
//   (shared exponent = the sub-block's max ip; mantissa = rounded right shift of T16).
//   Underflow: a block sum or a P sub-block whose max is below 2^-64 (relative to m') is zero.
// PVFX (x8 area study): P.V accumulated in fixed point instead of FP32. Per (query row, head dim x)
// a 64-bit integer A with LSB 2^L, L = eVmax(x) - 2 (M - 2) - PV_G, where eVmax(x) is the largest
// V^T block exponent of dim x in this head (the hardware takes it while loading V^T). A block's
// product dsum (integer) enters as dsum << sh, sh = Eb + eV - eVmax + PV_G (arithmetic right shift
// by -sh when sh < 0, at most 63); a max change rescales A >> -dsh (at most 63); the output is
// ldexp_flush((float)A, L) (one FP32 rounding), times 1 / l. Bound: |o| < l 2^(eVmax + 1) <=
// 2^(eVmax + 14) for n <= 8192, so |A| < 2^(14 + 2 (M - 2) + PV_G) = 2^62 at M = 16, PV_G = 20.
static const int PV_G = 20;
inline int64_t pv_shift(int64_t x, int sh) {
  if (sh >= 0) return x << sh;
  const int r = -sh > 63 ? 63 : -sh;
  return x >> r;                                   // arithmetic (floor)
}
inline std::vector<int> pv_emax(const BFP& V, int hd, int nkb) {
  std::vector<int> em(hd, EXP_NONE);
  for (int x = 0; x < hd; ++x)
    for (int kb = 0; kb < nkb; ++kb) {
      const int e = V.e[(size_t)x * nkb + kb];
      if (e != EXP_NONE && (em[x] == EXP_NONE || e > em[x])) em[x] = e;
    }
  return em;
}
template <int M, bool PVFX = false>
void attention_flash_fx(const float* q, int nq, const float* k, const float* v, int n, int d, int hd, float* out) {
  const int B = 32, SB = M == 8 ? 64 : 32, heads = d / hd, nkb = n / B, hb = hd / B;
  const float c64 = 1.4426950408889634f / (hd == 64 ? 8.0f : 5.656854249492381f) * 64.0f;
  for (int h = 0; h < heads; ++h) {
    F32 qh((size_t)nq * hd), kh((size_t)n * hd), vt((size_t)hd * n);
    for (int i = 0; i < nq; ++i) for (int j = 0; j < hd; ++j) qh[(size_t)i * hd + j] = q[(size_t)i * d + h * hd + j];
    for (int i = 0; i < n; ++i) for (int j = 0; j < hd; ++j) {
      kh[(size_t)i * hd + j] = k[(size_t)i * d + h * hd + j];
      vt[(size_t)j * n + i] = v[(size_t)i * d + h * hd + j];
    }
    BFP Q = quantize<M, 32>(qh.data(), nq, hd), K = quantize<M, 32>(kh.data(), n, hd), V = quantize<M, 32>(vt.data(), hd, n);
    const std::vector<int> em = PVFX ? pv_emax(V, hd, nkb) : std::vector<int>();
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < nq; ++i) {
      int m = 0;
      float l = 0.0f, o[64] = {0};
      int64_t A[64] = {0};
      for (int k0 = 0; k0 < n; k0 += SB) {
        int Kj[64], Kmax = -(1 << 30);
        for (int j = 0; j < SB; ++j) {
          float s = 0.0f;
          for (int b = 0; b < hb; ++b) {
            const double* a = &Q.q[((size_t)i * hb + b) * B];
            const double* w = &K.q[((size_t)(k0 + j) * hb + b) * B];
            double dsum = 0.0;
            for (int x = 0; x < B; ++x) dsum += a[x] * w[x];
            float vb = (float)dsum * block_scale<M>(Q.e[(size_t)i * hb + b], K.e[(size_t)(k0 + j) * hb + b]);
            s = s + vb;
          }
          Kj[j] = fx_rnd(s * c64);
          if (Kj[j] > Kmax) Kmax = Kj[j];
        }
        const int cb = (Kmax + 63) >> 6;
        const int mb = (k0 == 0 || cb > m) ? cb : m;
        const int dsh = k0 == 0 ? 0 : m - mb;
        int ip[64], fr[64];
        for (int j = 0; j < SB; ++j) { const int kk = Kj[j] - 64 * mb; ip[j] = kk >> 6; fr[j] = kk & 63; }
        const int E = (Kmax - 64 * mb) >> 6;
        int64_t si = 0;
        for (int j = 0; j < SB; ++j) {
          const int sh = E - ip[j];
          si += sh >= 16 ? 0 : ((int)FX_T16[fr[j]] >> sh);
        }
        const float ps = E < -64 ? 0.0f : ldexp_flush((float)si, E - 15);
        l = (k0 == 0 ? 0.0f : ldexp_flush(l, dsh)) + ps;
        for (int hh = 0; hh < SB / B; ++hh) {
          const int kb = k0 / B + hh;
          int Eb = -(1 << 30);
          for (int j = 0; j < B; ++j) if (ip[B * hh + j] > Eb) Eb = ip[B * hh + j];
          int32_t pq[32];
          for (int j = 0; j < B; ++j) pq[j] = fx_qmant<M>(FX_T16[fr[B * hh + j]], ip[B * hh + j], Eb);
          if (Eb < -64) { for (int j = 0; j < B; ++j) pq[j] = 0; Eb = EXP_NONE; }   // below 2^-64: zero block
          for (int x = 0; x < hd; ++x) {
            const double* vv = &V.q[((size_t)x * nkb + kb) * B];
            double dsum = 0.0;
            for (int j = 0; j < B; ++j) dsum += pq[j] * vv[j];
            if (PVFX) {
              const int ev = V.e[(size_t)x * nkb + kb];
              const int64_t t = (Eb == EXP_NONE || ev == EXP_NONE) ? 0 : pv_shift((int64_t)dsum, Eb + ev - em[x] + PV_G);
              A[x] = hh == 0 ? (k0 == 0 ? 0 : pv_shift(A[x], dsh)) + t : A[x] + t;
              continue;
            }
            const float vb = (float)dsum * block_scale<M>(Eb, V.e[(size_t)x * nkb + kb]);
            o[x] = hh == 0 ? (k0 == 0 ? 0.0f : ldexp_flush(o[x], dsh)) + vb : o[x] + vb;
          }
        }
        m = mb;
      }
      const float il = 1.0f / l;
      if (PVFX)
        for (int x = 0; x < hd; ++x) o[x] = em[x] == EXP_NONE ? 0.0f : ldexp_flush((float)A[x], em[x] - 2 * (M - 2) - PV_G);
      for (int x = 0; x < hd; ++x) out[(size_t)i * d + h * hd + x] = o[x] * il;
    }
  }
}

// ---------------------------------------------------------------- packed 8-bit attention (x8)
// The v11 tile's packed mode (TILE_P8M, predictor hd 32): one attention step covers 64 keys in
// the same 64 matrix-unit iterations as a 16-bit step's 32. Q, K bfp8 per row (32 = hd);
// V^T bfp8 per (dim, 32-key block); scores as attention_flash_fx<8> (SB 64); P quantised per
// 32-key half (block exponent = the half's max ip). P.V keeps one FP32 accumulator per key
// half (the two halves run in different matrix-unit columns):
//   o_h = (first step ? 0 : 2^dsh o_h) + dot(P_h, V_h) * scale,  h = 0, 1
//   out = (o_0 + o_1) * (1 / l)
// Requires hd == 32 and n % 64 == 0.
template <bool PVFX = false>
inline void attention_p8m(const float* q, int nq, const float* k, const float* v, int n, int d, int hd, float* out) {
  const int B = 32, SB = 64, heads = d / hd, nkb = n / B;
  const float c64 = 1.4426950408889634f / 5.656854249492381f * 64.0f;
  for (int h = 0; h < heads; ++h) {
    F32 qh((size_t)nq * hd), kh((size_t)n * hd), vt((size_t)hd * n);
    for (int i = 0; i < nq; ++i) for (int j = 0; j < hd; ++j) qh[(size_t)i * hd + j] = q[(size_t)i * d + h * hd + j];
    for (int i = 0; i < n; ++i) for (int j = 0; j < hd; ++j) {
      kh[(size_t)i * hd + j] = k[(size_t)i * d + h * hd + j];
      vt[(size_t)j * n + i] = v[(size_t)i * d + h * hd + j];
    }
    BFP Q = quantize<8, 32>(qh.data(), nq, hd), K = quantize<8, 32>(kh.data(), n, hd), V = quantize<8, 32>(vt.data(), hd, n);
    const std::vector<int> em = PVFX ? pv_emax(V, hd, nkb) : std::vector<int>();
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < nq; ++i) {
      int m = 0;
      float l = 0.0f, o[2][32] = {{0}};
      int64_t A[2][32] = {{0}};
      for (int k0 = 0; k0 < n; k0 += SB) {
        int Kj[64], Kmax = -(1 << 30);
        for (int j = 0; j < SB; ++j) {
          const double* a = &Q.q[(size_t)i * B];
          const double* w = &K.q[(size_t)(k0 + j) * B];
          double dsum = 0.0;
          for (int x = 0; x < B; ++x) dsum += a[x] * w[x];
          const float s = 0.0f + (float)dsum * block_scale<8>(Q.e[i], K.e[k0 + j]);
          Kj[j] = fx_rnd(s * c64);
          if (Kj[j] > Kmax) Kmax = Kj[j];
        }
        const int cb = (Kmax + 63) >> 6;
        const int mb = (k0 == 0 || cb > m) ? cb : m;
        const int dsh = k0 == 0 ? 0 : m - mb;
        int ip[64], fr[64];
        for (int j = 0; j < SB; ++j) { const int kk = Kj[j] - 64 * mb; ip[j] = kk >> 6; fr[j] = kk & 63; }
        const int E = (Kmax - 64 * mb) >> 6;
        int64_t si = 0;
        for (int j = 0; j < SB; ++j) {
          const int sh = E - ip[j];
          si += sh >= 16 ? 0 : ((int)FX_T16[fr[j]] >> sh);
        }
        const float ps = E < -64 ? 0.0f : ldexp_flush((float)si, E - 15);
        l = (k0 == 0 ? 0.0f : ldexp_flush(l, dsh)) + ps;
        for (int hh = 0; hh < 2; ++hh) {
          const int kb = k0 / B + hh;
          int Eb = -(1 << 30);
          for (int j = 0; j < B; ++j) if (ip[B * hh + j] > Eb) Eb = ip[B * hh + j];
          int32_t pq[32];
          for (int j = 0; j < B; ++j) pq[j] = fx_qmant<8>(FX_T16[fr[B * hh + j]], ip[B * hh + j], Eb);
          if (Eb < -64) { for (int j = 0; j < B; ++j) pq[j] = 0; Eb = EXP_NONE; }
          for (int x = 0; x < hd; ++x) {
            const double* vv = &V.q[((size_t)x * nkb + kb) * B];
            double dsum = 0.0;
            for (int j = 0; j < B; ++j) dsum += pq[j] * vv[j];
            if (PVFX) {
              const int ev = V.e[(size_t)x * nkb + kb];
              const int64_t t = (Eb == EXP_NONE || ev == EXP_NONE) ? 0 : pv_shift((int64_t)dsum, Eb + ev - em[x] + PV_G);
              A[hh][x] = (k0 == 0 ? 0 : pv_shift(A[hh][x], dsh)) + t;
              continue;
            }
            const float vb = (float)dsum * block_scale<8>(Eb, V.e[(size_t)x * nkb + kb]);
            o[hh][x] = (k0 == 0 ? 0.0f : ldexp_flush(o[hh][x], dsh)) + vb;
          }
        }
        m = mb;
      }
      const float il = 1.0f / l;
      if (PVFX) {
        // the two key halves' integer sums add exactly before the one FP32 rounding
        for (int x = 0; x < hd; ++x)
          out[(size_t)i * d + h * hd + x] =
              (em[x] == EXP_NONE ? 0.0f : ldexp_flush((float)(A[0][x] + A[1][x]), em[x] - 2 * (8 - 2) - PV_G)) * il;
        continue;
      }
      for (int x = 0; x < hd; ++x) out[(size_t)i * d + h * hd + x] = (o[0][x] + o[1][x]) * il;
    }
  }
}

// ---------------------------------------------------------------- RoPE
// Rotate head dims of x [n, d] in place; pos[i] = token index (t, h, w from it).
inline void rope(float* x, int n, int d, int hd, const int* pos) {
  const int s = 2 * ((hd / 3) / 2), half = s / 2;
  std::vector<float> omega(half);
  for (int j = 0; j < half; ++j) omega[j] = 1.0f / std::pow(10000.0f, (float)j / half);
#pragma omp parallel for
  for (int i = 0; i < n; ++i) {
    int idx = pos[i], p3[3] = {idx / 256, (idx % 256) / 16, idx % 16};
    for (int h0 = 0; h0 < d; h0 += hd)
      for (int a = 0; a < 3; ++a) {
        float* v = x + (size_t)i * d + h0 + a * s;
        float tmp[32];
        for (int k = 0; k < s; ++k) tmp[k] = v[k];
        for (int k = 0; k < s; ++k) {
          float ang = (float)p3[a] * omega[k % half];
          float rot = (k & 1) ? tmp[k - 1] : -tmp[k + 1];
          v[k] = tmp[k] * std::cos(ang) + rot * std::sin(ang);
        }
      }
  }
}

