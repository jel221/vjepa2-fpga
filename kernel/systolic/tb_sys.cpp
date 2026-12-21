// C simulation of the systolic matrix-unit prototype against the tile's arithmetic
// (gemm::block_dot, FP32 accumulation in block order). Bit-exact comparison.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "../gemm.h"
#include "sys.h"

using namespace sys;

int main(int argc, char** argv) {
  const int kb = argc > 1 ? atoi(argv[1]) : 8, passes = argc > 2 ? atoi(argv[2]) : 2;
  const int rows = passes * SD * STM;
  std::mt19937 rng(12345);
  auto mant = [&](int bits) { int lim = 1 << (bits - 1); return (int)(rng() % (2 * lim)) - lim; };
  // A [rows][kb] blocks, W [STN][kb] blocks; ~5% empty blocks (EXP_NONE, zero mantissas),
  // some full-range mantissas (int16 extremes) to exercise the 37-bit sums.
  std::vector<beat_t> Am(rows * kb), Wm(STN * kb);
  std::vector<int> Ae(rows * kb), We(STN * kb);
  auto fill = [&](beat_t& b, int& e) {
    const int kind = rng() % 20;
    b = 0;
    if (kind == 0) { e = arith::EXP_NONE; return; }
    e = (int)(rng() % 41) - 20;
    for (int k = 0; k < SB; ++k) {
      int v = kind == 1 ? (rng() & 1 ? 32767 : -32768) : mant(kind < 5 ? 16 : 12);
      b.range(16 * k + 15, 16 * k) = (ap_uint<16>)(uint16_t)(int16_t)v;
    }
  };
  for (int i = 0; i < rows * kb; ++i) fill(Am[i], Ae[i]);
  for (int i = 0; i < STN * kb; ++i) fill(Wm[i], We[i]);

  hls::stream<ABeat> a_in("a_in");
  hls::stream<WBeat> w_in("w_in");
  hls::stream<float> out[STN];
  for (int c = 0; c < STN; ++c)
    for (int k = 0; k < kb; ++k) w_in.write(WBeat{Wm[c * kb + k], (ap_int<8>)We[c * kb + k]});
  for (int p = 0; p < passes; ++p)
    for (int k = 0; k < kb; ++k)
      for (int r = 0; r < SD; ++r) {
        ABeat a;
        for (int i = 0; i < STM; ++i) {
          const int row = (p * SD + r) * STM + i;
          a.m[i] = Am[row * kb + k];
          a.e[i] = Ae[row * kb + k];
        }
        a_in.write(a);
      }
  sys_top(a_in, w_in, out, kb, passes);

  long bad = 0, n = 0;
  for (int c = 0; c < STN; ++c)
    for (int p = 0; p < passes; ++p)
      for (int q = 0; q < SD * STM; ++q) {
        const int r = q / STM, i = q % STM, row = (p * SD + r) * STM + i;
        float ref = 0.0f;
        for (int k = 0; k < kb; ++k) {
          const float v = gemm::block_dot(Am[row * kb + k], Wm[c * kb + k], Ae[row * kb + k], We[c * kb + k]);
          ref = (k == 0 ? 0.0f : ref) + v;
        }
        if (out[c].empty()) { printf("missing output c=%d row=%d\n", c, row); return 2; }
        const float got = out[c].read();
        ++n;
        if (arith::f2u(got) != arith::f2u(ref)) {
          if (bad < 5) printf("MISMATCH c=%d row=%d got %a ref %a\n", c, row, got, ref);
          ++bad;
        }
      }
  for (int c = 0; c < STN; ++c) if (!out[c].empty()) { printf("extra output c=%d\n", c); return 2; }
  printf("%s: %ld / %ld outputs bit-identical (kb=%d passes=%d)\n", bad ? "FAIL" : "PASS", n - bad, n, kb, passes);
  return bad ? 1 : 0;
}
