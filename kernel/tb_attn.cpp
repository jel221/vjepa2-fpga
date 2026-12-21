// C-simulation testbench of the attention engine against spec_ops.h (bit-identical).
#include <cstdio>
#include <random>
#include <vector>

#include "config.h"
#include "spec_ops.h"
#include "attention.h"   // ATTN_P8_HW

extern "C" void attn_top(const beat_t* qkv_k, const beat_t* qkv_v, beat_t* out, int n, int q0, int nq, int d,
                         int hd, int rows_alloc, int out_rows_alloc, int p8, int kv_load);

static int run_case(int n, int d, int hd, int q0, int nq, unsigned seed, int p8 = 0, int chunks = 1) {
  std::mt19937 g(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int rows_alloc = n + 7, out_rows_alloc = nq + 3, C = 3 * d;
  std::vector<float> x((size_t)n * C);                  // [q | k | v], FP16 values
  for (size_t i = 0; i < x.size(); ++i) x[i] = round_f16(nd(g) * ((i % C) < 2 * d ? 2.0f : 1.0f));
  std::vector<beat_t> qkv((size_t)(C / 32) * rows_alloc, 0);
  for (int r = 0; r < n; ++r)
    for (int cb = 0; cb < C / 32; ++cb) {
      beat_t b = 0;
      for (int k = 0; k < 32; ++k) b.range(16 * k + 15, 16 * k) = f32_to_f16(x[(size_t)r * C + cb * 32 + k]);
      qkv[(size_t)cb * rows_alloc + r] = b;
    }
  std::vector<beat_t> out((size_t)(d / 32) * out_rows_alloc, 0);
  const size_t DEPTH = 65536;   // co-simulation copies `depth` beats from every pointer
  if (qkv.size() < DEPTH) qkv.resize(DEPTH, 0);
  if (out.size() < DEPTH) out.resize(DEPTH, 0);
  // chunks > 1: queries in `chunks` calls; the first loads K / V^T, the rest reuse them.
  // Chunk outputs start at their own row of `out` (the out pointer moves with the chunk).
  for (int c = 0, r = 0; c < chunks; ++c) {
    const int cq = c == chunks - 1 ? nq - r : (nq / chunks) / 8 * 8;
    attn_top(qkv.data(), qkv.data(), out.data() + r, n, q0 + r, cq, d, hd, rows_alloc, out_rows_alloc, p8, c == 0);
    r += cq;
  }

  F32 q((size_t)nq * d), k((size_t)n * d), v((size_t)n * d), ref((size_t)nq * d);
  for (int r = 0; r < nq; ++r) for (int c = 0; c < d; ++c) q[(size_t)r * d + c] = x[(size_t)(q0 + r) * C + c];
  for (int r = 0; r < n; ++r) for (int c = 0; c < d; ++c) {
    k[(size_t)r * d + c] = x[(size_t)r * C + d + c];
    v[(size_t)r * d + c] = x[(size_t)r * C + 2 * d + c];
  }
  if (p8) attention8(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
  else attention<16, 32>(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
  int bad = 0;
  for (int r = 0; r < nq; ++r)
    for (int c = 0; c < d; ++c) {
      float want = round_f16(ref[(size_t)r * d + c]);
      float got = f16_to_f32((uint16_t)out[(size_t)(c / 32) * out_rows_alloc + r].range(16 * (c % 32) + 15, 16 * (c % 32)));
      if (f2u(got) != f2u(want)) {
        if (bad < 5) printf("  mismatch r=%d c=%d got %.6g want %.6g\n", r, c, got, want);
        ++bad;
      }
    }
  printf("n=%d d=%d hd=%d q0=%d nq=%d p8=%d chunks=%d: %s (%d mismatches)\n", n, d, hd, q0, nq, p8, chunks, bad ? "FAIL" : "ok", bad);
  return bad;
}

int main() {
  int bad = 0;
  bad += run_case(256, 128, 64, 0, 256, 1);      // encoder-like heads
  bad += run_case(512, 96, 32, 128, 203, 2);     // predictor-like heads, query subset, partial tile
#if ATTN_P8_HW
  bad += run_case(512, 96, 32, 0, 512, 3, 1);    // packed 8-bit predictor mode
#endif
#if ATTN_P8_HW
  bad += run_case(384, 64, 32, 128, 203, 4, 1);  // packed 8-bit, query subset, partial tile
#endif
#if ATTN_P8_HW
  bad += run_case(128, 32, 32, 0, 128, 5, 1);    // packed 8-bit, smallest n
#endif
  bad += run_case(256, 128, 64, 0, 256, 6, 0, 3);    // chunked queries, resident K / V (16-bit)
  bad += run_case(512, 96, 32, 128, 203, 8, 0, 4);   // chunked, predictor-like heads (16-bit)
#if ATTN_P8_HW
  bad += run_case(512, 96, 32, 128, 203, 7, 1, 4);   // chunked queries, resident K / V (packed)
#endif
  printf(bad ? "TEST FAILED\n" : "TEST PASSED\n");
  return bad ? 1 : 0;
}
