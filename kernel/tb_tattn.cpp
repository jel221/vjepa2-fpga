// C-simulation testbench of the unified-tile attention unit against spec_ops.h attention_flash.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "config.h"
#include "spec_ops.h"

extern "C" void tattn_top(const beat_t* qkv, beat_t* out, int n, int q0, int nq, int d, int hd, int p8,
                          int rows_alloc, int out_rows_alloc);

static int run_case(int n, int d, int hd, int q0, int nq, unsigned seed, int p8) {
  std::mt19937 g(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int rows_alloc = n + 7, out_rows_alloc = nq + 3, C = 3 * d;
  std::vector<float> x((size_t)n * C);
  for (size_t i = 0; i < x.size(); ++i) x[i] = round_f16(nd(g) * ((i % C) < 2 * d ? 2.0f : 1.0f));
  std::vector<beat_t> qkv((size_t)(C / 32) * rows_alloc, 0);
  for (int r = 0; r < n; ++r)
    for (int cb = 0; cb < C / 32; ++cb) {
      beat_t b = 0;
      for (int k = 0; k < 32; ++k) b.range(16 * k + 15, 16 * k) = f32_to_f16(x[(size_t)r * C + cb * 32 + k]);
      qkv[(size_t)cb * rows_alloc + r] = b;
    }
  std::vector<beat_t> out((size_t)(d / 32) * out_rows_alloc, 0);
  const size_t DEPTH = 65536;
  if (qkv.size() < DEPTH) qkv.resize(DEPTH, 0);
  if (out.size() < DEPTH) out.resize(DEPTH, 0);
  tattn_top(qkv.data(), out.data(), n, q0, nq, d, hd, p8, rows_alloc, out_rows_alloc);

  F32 q((size_t)nq * d), k((size_t)n * d), v((size_t)n * d), ref((size_t)nq * d);
  for (int r = 0; r < nq; ++r) for (int c = 0; c < d; ++c) q[(size_t)r * d + c] = x[(size_t)(q0 + r) * C + c];
  for (int r = 0; r < n; ++r) for (int c = 0; c < d; ++c) {
    k[(size_t)r * d + c] = x[(size_t)r * C + d + c];
    v[(size_t)r * d + c] = x[(size_t)r * C + 2 * d + c];
  }
#if defined(TB_FX) && defined(TILE_P8M) && TILE_P8M   // x8 tile: packed predictor mode (hd 32, n % 64 == 0)
  if (p8 && hd == 32 && n % 64 == 0) attention_p8m(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
  else attention_flash_fx<16>(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
#elif defined(TB_FX) && defined(TILE_P8) && TILE_P8 == 0   // tile without packed mode: all 16-bit
  attention_flash_fx<16>(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
  (void)p8;
#elif defined(TB_FX)   // the unified tile (tile.h): fixed-point softmax
  if (p8) attention_flash_fx<8>(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
  else attention_flash_fx<16>(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
#else
  if (p8) attention_flash<8>(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
  else attention_flash<16>(q.data(), nq, k.data(), v.data(), n, d, hd, ref.data());
#endif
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
  printf("n=%d d=%d hd=%d q0=%d nq=%d p8=%d: %s (%d mismatches)\n", n, d, hd, q0, nq, p8, bad ? "FAIL" : "ok", bad);
  return bad;
}

int main(int argc, char** argv) {
  int bad = 0;
  if (argc == 8) {   // one case: n d hd q0 nq seed p8
    bad += run_case(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), atoi(argv[7]));
    printf(bad ? "TEST FAILED\n" : "TEST PASSED\n");
    return bad ? 1 : 0;
  }
  bad += run_case(256, 128, 64, 0, 128, 1, 0);    // encoder-like heads
  bad += run_case(512, 64, 64, 64, 100, 2, 0);    // query subset, partial block
  bad += run_case(512, 96, 32, 0, 128, 3, 1);     // packed 8-bit predictor mode
  bad += run_case(384, 64, 32, 128, 203, 4, 1);   // packed 8-bit, query subset, partial block
  bad += run_case(64, 64, 32, 0, 50, 5, 1);       // two key blocks (p8: one)
#if defined(TILE_P8M) && TILE_P8M
  bad += run_case(128, 64, 32, 0, 64, 8, 1);      // x8: two packed steps, one query block
  bad += run_case(192, 32, 32, 5, 70, 9, 1);      // x8: three packed steps, partial second block
  bad += run_case(96, 64, 32, 10, 64, 10, 1);     // x8: n % 64 != 0 -> 16-bit on the packed tile
#endif
#if defined(TILE_P8) && TILE_P8 == 0
  bad += run_case(32, 128, 64, 0, 30, 6, 0);      // one key block: a step without matrix-unit blocks
  bad += run_case(96, 64, 32, 10, 64, 7, 0);      // three key blocks, hd 32
#endif
  printf(bad ? "TEST FAILED\n" : "TEST PASSED\n");
  return bad ? 1 : 0;
}
