// Test data and reference for the systolic test kernel (shared by the C testbench and the U55C host).
#pragma once
#include <cstdio>
#include <random>
#include <vector>
#include "../gemm.h"
#include "sys.h"

struct SysData {
  int kb, passes, rows;
  std::vector<beat_t> Am, Wm;
  std::vector<int> Ae, We;
  std::vector<ap_uint<512>> A, W;   // kernel buffers
};

inline SysData sys_make(int kb, int passes, unsigned seed) {
  using namespace sys;
  SysData d;
  d.kb = kb; d.passes = passes; d.rows = passes * SD * STM;
  std::mt19937 rng(seed);
  auto fill = [&](beat_t& b, int& e) {
    const int kind = rng() % 20;
    b = 0;
    if (kind == 0) { e = arith::EXP_NONE; return; }
    e = (int)(rng() % 41) - 20;
    for (int k = 0; k < SB; ++k) {
      const int bits = kind < 5 ? 16 : 12, lim = 1 << (bits - 1);
      const int v = kind == 1 ? (rng() & 1 ? 32767 : -32768) : (int)(rng() % (2 * lim)) - lim;
      b.range(16 * k + 15, 16 * k) = (ap_uint<16>)(uint16_t)(int16_t)v;
    }
  };
  d.Am.resize(d.rows * kb); d.Ae.resize(d.rows * kb);
  d.Wm.resize(STN * kb); d.We.resize(STN * kb);
  for (int i = 0; i < d.rows * kb; ++i) fill(d.Am[i], d.Ae[i]);
  for (int i = 0; i < STN * kb; ++i) fill(d.Wm[i], d.We[i]);
  d.W.resize(2 * STN * kb);
  for (int i = 0; i < STN * kb; ++i) { d.W[2 * i] = d.Wm[i]; d.W[2 * i + 1] = (ap_uint<8>)(uint8_t)(int8_t)d.We[i]; }
  d.A.resize(3 * passes * kb * SD);
  int i = 0;
  for (int p = 0; p < passes; ++p)
    for (int k = 0; k < kb; ++k)
      for (int r = 0; r < SD; ++r, ++i) {
        const int r0 = (p * SD + r) * STM, r1 = r0 + 1;
        d.A[3 * i] = d.Am[r0 * kb + k];
        d.A[3 * i + 1] = d.Am[r1 * kb + k];
        ap_uint<512> e = 0;
        e.range(7, 0) = (ap_uint<8>)(uint8_t)(int8_t)d.Ae[r0 * kb + k];
        e.range(15, 8) = (ap_uint<8>)(uint8_t)(int8_t)d.Ae[r1 * kb + k];
        d.A[3 * i + 2] = e;
      }
  return d;
}

// out: 2 beats per output row (pass, r, i); returns the number of mismatches
inline long sys_check(const SysData& d, const ap_uint<512>* out) {
  using namespace sys;
  long bad = 0, n = 0;
  for (int p = 0; p < d.passes; ++p)
    for (int q = 0; q < SD * STM; ++q) {
      const int r = q / STM, i = q % STM, row = (p * SD + r) * STM + i, o = p * SD * STM + q;
      for (int c = 0; c < STN; ++c) {
        float ref = 0.0f;
        for (int k = 0; k < d.kb; ++k) {
          const float v = gemm::block_dot(d.Am[row * d.kb + k], d.Wm[c * d.kb + k], d.Ae[row * d.kb + k], d.We[c * d.kb + k]);
          ref = (k == 0 ? 0.0f : ref) + v;
        }
        const ap_uint<512> b = out[2 * o + c / 16];
        const uint32_t got = (uint32_t)b.range(32 * (c % 16) + 31, 32 * (c % 16));
        ++n;
        if (got != arith::f2u(ref)) {
          if (bad < 5) printf("MISMATCH row=%d col=%d got 0x%08x ref 0x%08x\n", row, c, got, arith::f2u(ref));
          ++bad;
        }
      }
    }
  printf("%s: %ld / %ld outputs bit-identical (kb=%d passes=%d)\n", bad ? "FAIL" : "PASS", n - bad, n, d.kb, d.passes);
  return bad;
}
