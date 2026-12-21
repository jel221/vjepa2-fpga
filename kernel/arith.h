// Arithmetic primitives shared by the HLS kernel and the C++ model (spec_model.cpp).
//
// Formats:
//   BFP<M, B>: B consecutive values along a reduction axis share one power-of-two exponent;
//   each value is an M-bit signed integer mantissa. value = q * 2^(e - (M - 2)), where
//   e = floor(log2(max |x|)) of the block. Encoder: M=16, B=32. Predictor: M=8, B=16
//   (v1 runs the predictor at M=16, B=32 as well).
//   FP16 (IEEE binary16) for activations stored between ops; FP32 everywhere else.
#pragma once
#include <stdint.h>
#include <string.h>
#ifndef __SYNTHESIS__
#include <cmath>
#else
#include <hls_math.h>
#endif

namespace arith {

static const int EXP_NONE = -128;   // exponent of an all-zero block

inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
inline float fneg(float x) { return u2f(f2u(x) ^ 0x80000000u); }   // exact -x

// floor(log2(|x|)) of a normal or subnormal float; EXP_NONE for 0.
inline int ilog2(float x) {
#pragma HLS INLINE
  uint32_t u = f2u(x) & 0x7fffffffu;
  if (u == 0) return EXP_NONE;
  int e = (int)(u >> 23);
  if (e == 0) {               // subnormal: position of the leading one
    int p = 0;                // highest set bit of u (bounded loop so it unrolls in pipelines)
    for (int b = 1; b <= 22; ++b) {
#pragma HLS UNROLL
      if ((u >> b) & 1) p = b;
    }
    return p - 149;
  }
  return e - 127;
}

// trunc(x) for |x| < 2^30, by bit manipulation (HLS would otherwise instantiate an
// fptosi core, which cannot be inlined into free-running pipelines).
inline int f2i_trunc(float x) {
#pragma HLS INLINE
  uint32_t u = f2u(x);
  int e = (int)((u >> 23) & 0xff) - 127;
  if (e < 0) return 0;
  uint32_t m = (u & 0x7fffffu) | 0x800000u;
  int v = e >= 23 ? (int)(m << (e - 23)) : (int)(m >> (23 - e));
  return (u >> 31) ? -v : v;
}

// Round x * 2^-(e - (M - 2)) to a signed M-bit integer (round half away from zero, clamp).
template <int M>
inline int32_t quant_mant(float x, int e) {
#pragma HLS INLINE
  const int32_t lim = (1 << (M - 1)) - 1;
  if (e == EXP_NONE) return 0;
  uint32_t u = f2u(x);
  int ex = (int)((u >> 23) & 0xff);
  if (ex == 0) return 0;      // subnormal values are below any useful block scale
  uint32_t m24 = (u & 0x7fffffu) | 0x800000u;      // |x| = m24 * 2^(ex - 150)
  int s = e - (M - 2) + 150 - ex;                     // q = m24 >> s
  int32_t q;
  if (s <= 0) q = lim;                                // cannot happen for |x| <= block max
  else if (s > 25) q = 0;
  else q = (int32_t)((m24 + (1u << (s - 1))) >> s);
  if (q > lim) q = lim;
  return (u >> 31) ? -q : q;
}

// Quantise n values (n <= B) as one block; returns the shared exponent.
template <int M, int B>
inline int quant_block(const float* x, int n, int32_t* q) {
#pragma HLS INLINE
  uint32_t amax = 0;
  for (int i = 0; i < n; ++i) {
    uint32_t a = f2u(x[i]) & 0x7fffffffu;
    if (a > amax) amax = a;
  }
  int e = ilog2(u2f(amax));
  for (int i = 0; i < B; ++i) q[i] = i < n ? quant_mant<M>(x[i], e) : 0;
  return e;
}

// x * 2^k by exponent arithmetic: 0 for zero / subnormal x or an underflowing result (flush),
// saturating exponent. Identical to gemm::ldexp_fast (the tile's softmax rescale).
inline float ldexp_flush(float f, int k) {
#pragma HLS INLINE
  uint32_t u = f2u(f);
  int e = (int)((u >> 23) & 0xff);
  if (e == 0) return 0.0f;
  e += k;
  if (e <= 0) return 0.0f;
  if (e >= 255) e = 254;
  return u2f((u & 0x807fffffu) | ((uint32_t)e << 23));
}

// 2^k for integer k, as a float (k in the normal range; flush below).
inline float pow2i(int k) {
#pragma HLS INLINE
  if (k < -126) return 0.0f;
  if (k > 127) k = 127;
  return u2f((uint32_t)(k + 127) << 23);
}

// Block dot product scale: value = sum(qa * qb) * 2^(ea + eb - 2 * (M - 2)).
template <int M>
inline float block_scale(int ea, int eb) {
#pragma HLS INLINE
  if (ea == EXP_NONE || eb == EXP_NONE) return 0.0f;
  return pow2i(ea + eb - 2 * (M - 2));
}

// ---- FP16 (binary16) storage, round to nearest even ----
inline uint16_t f32_to_f16(float x) {
#pragma HLS INLINE
  uint32_t u = f2u(x);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t ex = (int32_t)((u >> 23) & 0xff) - 127 + 15;
  uint32_t man = u & 0x7fffffu;
  if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0));
  if (ex >= 31) return (uint16_t)(sign | 0x7c00u);               // overflow to inf
  if (ex <= 0) {                                                   // subnormal or zero
    if (ex < -10) return (uint16_t)sign;
    man |= 0x800000u;
    int shift = 14 - ex;
    uint32_t half = 1u << (shift - 1);
    uint32_t r = man & ((1u << shift) - 1);
    uint32_t q = man >> shift;
    if (r > half || (r == half && (q & 1))) ++q;
    return (uint16_t)(sign | q);
  }
  uint32_t q = man >> 13, r = man & 0x1fffu;
  if (r > 0x1000u || (r == 0x1000u && (q & 1))) {
    ++q;
    if (q == 0x400u) { q = 0; ++ex; if (ex >= 31) return (uint16_t)(sign | 0x7c00u); }
  }
  return (uint16_t)(sign | ((uint32_t)ex << 10) | q);
}

inline float f16_to_f32(uint16_t h) {
#pragma HLS INLINE
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t ex = (h >> 10) & 0x1f, man = h & 0x3ffu;
  if (ex == 0) {
    if (man == 0) return u2f(sign);
    int sh = 0;               // normalise: shift so bit 10 is set (bounded loop, unrolls)
    for (int b = 0; b < 10; ++b) {
#pragma HLS UNROLL
      if ((man >> b) & 1) sh = 10 - b;
    }
    int e = -14 - sh;
    man = (man << sh) & 0x3ffu;
    return u2f(sign | ((uint32_t)(e + 127) << 23) | (man << 13));
  }
  if (ex == 31) return u2f(sign | 0x7f800000u | (man << 13));
  return u2f(sign | ((ex - 15 + 127) << 23) | (man << 13));
}

inline float round_f16(float x) { return f16_to_f32(f32_to_f16(x)); }

// ---- exp2 for softmax: 2^t, t <= 0, with t rounded to 1/64 (a 64-entry fraction table) ----
static const int EXP_FRAC = 6;
struct Exp2Table {
  float t[1 << EXP_FRAC];
  Exp2Table() {
    for (int i = 0; i < (1 << EXP_FRAC); ++i)
#ifndef __SYNTHESIS__
      t[i] = (float)std::exp2((double)i / (1 << EXP_FRAC));
#else
      t[i] = hls::exp2((float)i / (1 << EXP_FRAC));
#endif
  }
};

// p = 2^(round(t * 64) / 64) for t <= 0 (t already includes log2(e) / sqrt(head_dim)).
inline float exp2_lut(const float* tab, float t) {
#pragma HLS INLINE
  float s = t * (float)(1 << EXP_FRAC);
  int k = f2i_trunc(s >= 0 ? s + 0.5f : s - 0.5f);   // round half away from zero
  if (k > 0) k = 0;
  if (k < -126 * (1 << EXP_FRAC)) return 0.0f;
  int ip = k >> EXP_FRAC;                         // floor division (arithmetic shift)
  int fp = k & ((1 << EXP_FRAC) - 1);
  return tab[fp] * pow2i(ip);
}

// ---- fixed-point softmax (v11 fx, spec_ops.h attention_flash_fx) ----
// FX_T16[f] = round(2^(f / 64) * 2^15)
#define FX_T16_INIT {32768,33125,33486,33850,34219,34591,34968,35349,35734,36123,36516,36914,37316,37722,38133,38548,38968,39392,39821,40255,40693,41136,41584,42037,42495,42958,43425,43898,44376,44859,45348,45842,46341,46846,47356,47871,48393,48920,49452,49991,50535,51085,51642,52204,52773,53347,53928,54515,55109,55709,56316,56929,57549,58176,58809,59449,60097,60751,61413,62081,62757,63441,64132,64830}
static const uint16_t FX_T16[64] = FX_T16_INIT;
// 64 copies (one per softmax lane: a constant LUT ROM each)
#define FX_T16_R8 FX_T16_INIT, FX_T16_INIT, FX_T16_INIT, FX_T16_INIT, FX_T16_INIT, FX_T16_INIT, FX_T16_INIT, FX_T16_INIT
#define FX_T16_R64 FX_T16_R8, FX_T16_R8, FX_T16_R8, FX_T16_R8, FX_T16_R8, FX_T16_R8, FX_T16_R8, FX_T16_R8

// round half away from zero of x to an integer (bit operations), saturating at +-2^30
inline int fx_rnd(float x) {
#pragma HLS INLINE
  const uint32_t u = f2u(x);
  const int e = (int)((u >> 23) & 0xff) - 127;
  const uint32_t m = (u & 0x7fffffu) | 0x800000u;      // |x| = m * 2^(e - 23)
  int v;
  if (e < -1) v = 0;
  else if (e >= 30) v = 1 << 30;
  else if (e >= 23) v = (int)(m << (e - 23));
  else v = (int)((m + (1u << (22 - e))) >> (23 - e));  // + half, truncate
  return (u >> 31) ? -v : v;
}

// BFP mantissa (M bits) of p = t * 2^(ip - 15), t = FX_T16[fr], in a block with exponent eb
// (eb >= ip): the rounded right shift that quant_mant<M> applies to the exact p
template <int M>
inline int32_t fx_qmant(uint32_t t, int ip, int eb) {
#pragma HLS INLINE
  const int32_t lim = (1 << (M - 1)) - 1;
  const int sh = (eb - ip) + 17 - M;                  // >= 17 - M >= 1
  const int32_t v = sh > 24 ? 0 : (int32_t)((t + (1u << (sh - 1))) >> sh);
  return v > lim ? lim : v;
}

// ---- RoPE: cos and sin of position q times omega[f] = 1 / 10000^(f / half) (FP32) ----
inline void rope_cs(int q, int f, int half, float& c, float& s) {
#ifndef __SYNTHESIS__
  float omega = 1.0f / std::pow(10000.0f, (float)f / half);
  float ang = (float)q * omega;
  c = std::cos(ang);
  s = std::sin(ang);
#else
  float omega = 1.0f / hls::pow(10000.0f, (float)f / half);
  float ang = (float)q * omega;
  c = hls::cos(ang);
  s = hls::sin(ang);
#endif
}

// ---- exact (erf) GELU: x/2 (1 + erf(x / sqrt 2)) ----
// erf by 64 cubic segments on [0, 4) (erf_table.h), max abs error 8.3e-8 (FP32 level);
// erf = 1 beyond 4 (1 - erf(4) = 1.5e-8). hls::erf costs ~250 DSPs per instance.
}  // namespace arith
#include "erf_table.h"
namespace arith {

inline float erf_pw(float x) {
#pragma HLS INLINE
  float a = x < 0 ? -x : x;
  float r;
  if (a >= 4.0f) {
    r = 1.0f;
  } else {
    // powers of two by exponent arithmetic (v11: no multipliers; identical for these ranges)
    int s = f2i_trunc(ldexp_flush(a, 4));
    if (s > 63) s = 63;
    float u = a - ldexp_flush((float)s, -4);
    r = ((ERF_COEF[s][3] * u + ERF_COEF[s][2]) * u + ERF_COEF[s][1]) * u + ERF_COEF[s][0];
  }
  return x < 0 ? -r : r;
}

#ifdef GELU_LIN
// ---- GELU_LIN: the exact GELU x Phi(x) evaluated to FP16-output precision: Phi(|x|) by 256
// linear segments (phi_table.h, interpolation error <= 7.4e-6), Phi(-a) = 1 - Phi(a), Phi = 1 / 0
// beyond |x| = 4. 2 multiplies + 3 adds per value (the erf form: 5 + 5); used by the spec model
// and the kernel alike (same operations, same order).
}  // namespace arith
#include "phi_table.h"
namespace arith {
inline float gelu(float x) {
#pragma HLS INLINE
  const float a = x < 0 ? -x : x;
  int s = f2i_trunc(ldexp_flush(a, 6));
  if (s > 255) s = 255;
  const float u = a - ldexp_flush((float)s, -6);
  const float ph = PHI_COEF[s][0] + PHI_COEF[s][1] * u;
  const float phs = a >= 4.0f ? 1.0f : ph;
  const float phx = x < 0 ? 1.0f - phs : phs;
  return x * phx;
}
#else
inline float gelu(float x) {
#pragma HLS INLINE
  // x / 2 by exponent arithmetic: differs from 0.5f * x only for subnormal results, i.e. a
  // signed zero after FP16 rounding (checked over 3.4e8 FP32 inputs: no FP16 value differs)
  return ldexp_flush(x, -1) * (1.0f + erf_pw(x * 0.70710678118654752f));
}
#endif


// ---- FP32 operations with an optional fabric binding (FAB: no DSPs; same results). The v11
// three-tile kernel binds the vector units of the tiles in the DSP-poor SLRs to fabric.
template <bool FAB>
inline float fmul_b(float a, float b) {
#pragma HLS INLINE
  if (FAB) {
    const float t = a * b;
#pragma HLS BIND_OP variable=t op=fmul impl=fabric
    return t;
  }
  return a * b;
}
template <bool FAB>
inline float fadd_b(float a, float b) {
#pragma HLS INLINE
  if (FAB) {
    const float t = a + b;
#pragma HLS BIND_OP variable=t op=fadd impl=fabric
    return t;
  }
  return a + b;
}
template <bool FAB>
inline float fsub_b(float a, float b) {
#pragma HLS INLINE
  if (FAB) {
    const float t = a - b;
#pragma HLS BIND_OP variable=t op=fsub impl=fabric
    return t;
  }
  return a - b;
}

// erf_pw / gelu with the same operations in the same order
template <bool FAB>
inline float erf_pw_b(float x) {
#pragma HLS INLINE
  float a = x < 0 ? -x : x;
  float r;
  if (a >= 4.0f) {
    r = 1.0f;
  } else {
    int s = f2i_trunc(ldexp_flush(a, 4));
    if (s > 63) s = 63;
    float u = fsub_b<FAB>(a, ldexp_flush((float)s, -4));
    r = fadd_b<FAB>(fmul_b<FAB>(fadd_b<FAB>(fmul_b<FAB>(fadd_b<FAB>(fmul_b<FAB>(ERF_COEF[s][3], u), ERF_COEF[s][2]), u),
                                            ERF_COEF[s][1]), u), ERF_COEF[s][0]);
  }
  return x < 0 ? -r : r;
}
template <bool FAB>
inline float gelu_b(float x) {
#pragma HLS INLINE
#ifdef GELU_LIN
  const float a = x < 0 ? -x : x;
  int s = f2i_trunc(ldexp_flush(a, 6));
  if (s > 255) s = 255;
  const float u = fsub_b<FAB>(a, ldexp_flush((float)s, -6));
  const float ph = fadd_b<FAB>(PHI_COEF[s][0], fmul_b<FAB>(PHI_COEF[s][1], u));
  const float phs = a >= 4.0f ? 1.0f : ph;
  const float phx = x < 0 ? fsub_b<FAB>(1.0f, phs) : phs;
  return fmul_b<FAB>(x, phx);
#else
  return fmul_b<FAB>(ldexp_flush(x, -1), fadd_b<FAB>(1.0f, erf_pw_b<FAB>(fmul_b<FAB>(x, 0.70710678118654752f))));
#endif
}
}  // namespace arith
