// Row-pass units: LayerNorm, patch gather, position table, mask-token rows, zero fill.
// All are HBM-bandwidth bound streaming passes, small next to the GEMM and attention work.
#pragma once
#include "arith.h"
#include "config.h"

namespace units {

static const int ROWS_MAX = 8192;
static const int DMAX = 1024;

// ---------------------------------------------------------------- LayerNorm
// x: FP32 blocked [rows, d] (beats 2 (cb * in_ra + r) + h). gb: gamma FP32 [d]; beta FP32 [d]
// at gb + beta_off.
// out16: FP16 blocked [rows, d]. If out32 is set, also FP32 row-major (ld = d) rows.
// Rounding order (mirrored by spec_ops.h layernorm): per 32-column block, the two 16-value
// halves are summed sequentially, the block sum is S(h0) + S(h1), and blocks are added to
// the row sum in column order; the same for the squared deviations. mean = sum / d,
// var = sumsq / d, y = (x - mean) * (1 / sqrt(var + 1e-6)) * gamma + beta.
struct LnParams {
  int rows, d;
  int in_ra, out_ra;    // row strides (rows_alloc) of the blocked input and output
  int write32;          // also write FP32 row-major to out32
  uint32_t beta_off;    // beta's beat offset from gamma (separate tensors in weights.bin)
  int stats;            // v9: mean / variance from g_row_s1 / g_row_s2 rows stat_r0 .. (no passes)
  int stat_r0;
};

inline float sum16(const float* v) {
#pragma HLS INLINE
  float s = v[0];
  for (int k = 1; k < 16; ++k) {
#pragma HLS UNROLL
    s += v[k];
  }
  return s;
}

// Only plain linear loops touch HBM (burst inference): the statistics passes read each
// block column as one run; the output pass is a small dataflow of reader, normaliser and
// writer so the FP16 store (one beat per two input beats) is a linear loop of its own.
static void ln_rd(const beat_t* x, LnParams p, hls::stream<beat_t>& xs) {
  const int CB = p.d / BLK;
  for (int cb = 0; cb < CB; ++cb) {
    const size_t xb = 2 * (size_t)cb * p.in_ra;
    for (int i = 0; i < 2 * p.rows; ++i) {
#pragma HLS PIPELINE II=1
      xs.write(x[xb + i]);
    }
  }
}

static void ln_norm(hls::stream<beat_t>& xs, const float g[DMAX], const float b[DMAX],
                    const float mean[ROWS_MAX], const float inv[ROWS_MAX], LnParams p,
                    hls::stream<beat_t>& os) {
  const int CB = p.d / BLK;
  for (int cb = 0; cb < CB; ++cb) {
    ap_uint<256> prev = 0;
    for (int i = 0; i < 2 * p.rows; ++i) {
#pragma HLS PIPELINE II=1
      const int r = i >> 1, h = i & 1;
      beat_t w = xs.read();
      ap_uint<256> hb;
      for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
        const int c = cb * BLK + 16 * h + k;
        const float v = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
        hb.range(16 * k + 15, 16 * k) = arith::f32_to_f16((v - mean[r]) * inv[r] * g[c] + b[c]);
      }
      if (h == 1) os.write((hb, prev));
      prev = hb;
    }
  }
}

static void ln_wr(beat_t* out16, LnParams p, hls::stream<beat_t>& os) {
  const int CB = p.d / BLK;
  for (int cb = 0; cb < CB; ++cb) {
    const size_t ob = (size_t)cb * p.out_ra;
    for (int r = 0; r < p.rows; ++r) {
#pragma HLS PIPELINE II=1
      out16[ob + r] = os.read();
    }
  }
}

static void ln_out(const beat_t* x, beat_t* out16, const float g[DMAX], const float b[DMAX],
                   const float mean[ROWS_MAX], const float inv[ROWS_MAX], LnParams p) {
#pragma HLS DATAFLOW
  hls::stream<beat_t, 128> xs("ln_xs");
  hls::stream<beat_t, 64> os("ln_os");
  ln_rd(x, p, xs);
  ln_norm(xs, g, b, mean, inv, p, os);
  ln_wr(out16, p, os);
}

// ID: one instance per caller (its own coefficient and row arrays); ST: the stats path
template <int ID = 0, bool ST = true>
static void layernorm(const beat_t* x, const beat_t* gb, beat_t* out16, beat_t* out32, LnParams p) {
  static float g[DMAX], b[DMAX];
#pragma HLS ARRAY_PARTITION variable=g cyclic factor=16
#pragma HLS ARRAY_PARTITION variable=b cyclic factor=16
  static float acc[ROWS_MAX], mean[ROWS_MAX], inv[ROWS_MAX];
  const int CB = p.d / BLK, DB = p.d / 16;
  for (int i = 0; i < DB; ++i) {
#pragma HLS PIPELINE II=1
    beat_t w = gb[i];
    for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
      g[i * 16 + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
    }
  }
  for (int i = 0; i < DB; ++i) {
#pragma HLS PIPELINE II=1
    beat_t w = gb[(size_t)p.beta_off + i];
    for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
      b[i * 16 + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
    }
  }
  // pass 0: sums; pass 1: squared deviations (then ln_out normalises and writes). One
  // 16-value half beat per cycle (16 lanes: a 32-lane two-port version cost ~120k FF and
  // ~240 DSP more for a few percent of the runtime).
  if (ST && p.stats)
    for (int r = 0; r < p.rows; ++r) {
#pragma HLS PIPELINE II=1
      const float m = g_row_s1[p.stat_r0 + r] / (float)p.d;
      float v = g_row_s2[p.stat_r0 + r] / (float)p.d - m * m;
      if (v < 0.0f) v = 0.0f;
      mean[r] = m;
#ifndef __SYNTHESIS__
      inv[r] = 1.0f / std::sqrt(v + 1e-6f);
#else
      inv[r] = 1.0f / hls::sqrt(v + 1e-6f);
#endif
    }
  for (int pass = 0; pass < (ST && p.stats ? 0 : 2); ++pass) {
    for (int cb = 0; cb < CB; ++cb) {
      const size_t xb = 2 * (size_t)cb * p.in_ra;
      float half0 = 0.0f;
      for (int i = 0; i < 2 * p.rows; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter false
        const int r = i >> 1, h = i & 1;
        beat_t w = x[xb + i];
        float t[16];
        for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
          const float v = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
          const float dv = v - mean[r];
          t[k] = pass == 0 ? v : dv * dv;
        }
        float s = sum16(t);
        if (h == 0) half0 = s;
        else {
          float blk = half0 + s;
          acc[r] = (cb == 0 ? 0.0f : acc[r]) + blk;
        }
      }
    }
    if (pass == 0)
      for (int r = 0; r < p.rows; ++r) {
#pragma HLS PIPELINE II=1
        mean[r] = acc[r] / (float)p.d;
      }
    if (pass == 1)
      for (int r = 0; r < p.rows; ++r) {
#pragma HLS PIPELINE II=1
#ifndef __SYNTHESIS__
        inv[r] = 1.0f / std::sqrt(acc[r] / (float)p.d + 1e-6f);
#else
        inv[r] = 1.0f / hls::sqrt(acc[r] / (float)p.d + 1e-6f);
#endif
      }
  }
  ln_out(x, out16, g, b, mean, inv, p);
  // FP32 row-major copy (encoder features, once per inference): its own loop
  if (p.write32)
    for (int cb = 0; cb < CB; ++cb)
      for (int i = 0; i < 2 * p.rows; ++i) {
#pragma HLS PIPELINE II=1
        const int r = i >> 1, h = i & 1;
        beat_t w = x[2 * ((size_t)cb * p.in_ra + r) + h];
        beat_t o32;
        for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
          const int c = cb * BLK + 16 * h + k;
          const float v = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
          o32.range(32 * k + 31, 32 * k) = arith::f2u((v - mean[r]) * inv[r] * g[c] + b[c]);
        }
        out32[((size_t)r * p.d + cb * BLK) / 16 + h] = o32;
      }
}

// ---------------------------------------------------------------- patch gather
// out32: FP32 blocked [nc, 1536] of normalised tubelet vectors (c, dt, dy, dx); block kb
// covers channel kb / 16, frame offset (kb / 8) % 2, rows 2 (kb % 8) .. +1, 16 columns each.
// video: FP32 [T, 3, 256, 256] (beat 0 = first 16 pixels). pos: int32 token indices.
static void patch_gather(const beat_t* video, const beat_t* pos, beat_t* out32, int nc, int out_ra) {
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float istd[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
  beat_t pb = 0;
  for (int r = 0; r < nc; ++r)
    for (int j = 0; j < 96; ++j) {
#pragma HLS PIPELINE II=1
      if (j == 0 && (r & 15) == 0) pb = pos[r >> 4];
      const int idx = (int)(uint32_t)pb.range(32 * (r & 15) + 31, 32 * (r & 15));
      const int t = idx >> 8, hh = (idx >> 4) & 15, ww = idx & 15;
      const int kb = j >> 1, e = j & 1;
      const int c = kb >> 4, dt = (kb >> 3) & 1, dy = (kb & 7) * 2 + e;
      const size_t f = ((size_t)((2 * t + dt) * 3 + c) * 256 + 16 * hh + dy) * 256 + 16 * ww;
      beat_t v = video[f / 16];
      beat_t o;
      for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
        float px = arith::u2f((uint32_t)v.range(32 * k + 31, 32 * k));
        o.range(32 * k + 31, 32 * k) = arith::f2u((px - mean[c]) * istd[c]);
      }
      out32[2 * ((size_t)kb * out_ra + r) + e] = o;
    }
}

// ---------------------------------------------------------------- small passes
// pos[i] = context_index[i] (i < nc), target_index[i - nc] (i < nc + nt), 16 per beat.
// ctx and tgt are 64-byte aligned int32 arrays (beat pointers).
static void build_pos(const beat_t* ctx, const beat_t* tgt, beat_t* pos, int nc, int nt) {
  beat_t ob = 0, ib = 0;
  for (int i = 0; i < nc + nt; ++i) {
#pragma HLS PIPELINE II=1
    const int j = i < nc ? i : i - nc;
    if (i == 0 || i == nc || (j & 15) == 0) ib = i < nc ? ctx[j >> 4] : tgt[j >> 4];
    ob.range(32 * (i & 15) + 31, 32 * (i & 15)) = ib.range(32 * (j & 15) + 31, 32 * (j & 15));
    if ((i & 15) == 15 || i == nc + nt - 1) pos[i >> 4] = ob;
  }
}

// FP32 blocked rows r0 .. r0 + n - 1 of a [*, d] tensor := the vector v (FP32 [d]).
static void fill_rows(const beat_t* v, beat_t* x32, int r0, int n, int d, int ra) {
  beat_t vb[DMAX / 16];
  for (int i = 0; i < d / 16; ++i) {
#pragma HLS PIPELINE II=1
    vb[i] = v[i];
  }
  for (int cb = 0; cb < d / BLK; ++cb)
    for (int i = 0; i < 2 * n; ++i) {
#pragma HLS PIPELINE II=1
      x32[2 * ((size_t)cb * ra + r0) + i] = vb[2 * cb + (i & 1)];
    }
}

static void zero_fill(beat_t* out, size_t beats) {
  for (size_t i = 0; i < beats; ++i) {
#pragma HLS PIPELINE II=1
    out[i] = 0;
  }
}

}  // namespace units
