#include <cstdlib>
// C-simulation testbench of the GEMM engine against the model arithmetic (arith.h).
// Builds random FP16 activations and FP32 weights, prepares the weight stream exactly as
// prepare_weights.py does, runs gemm_top and requires bit-identical results.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gemm.h"
#include "spec_ops.h"

extern "C" void gemm_top(const beat_t* a16, const beat_t* w, const beat_t* resid, beat_t* out, int rows, int rows_alloc, int K,
                         int N, int mode, int out_rows_alloc, int out_ld, int a_fp32, int d, int hd,
                         int nseg, int seg_stride);


// Weight stream for W [N, K] (row-major FP32) and bias [N]; see config.h.
static std::vector<beat_t> prepare(const std::vector<float>& W, const std::vector<float>& b, int N, int K,
                                   std::vector<int32_t>& wq, std::vector<int>& we) {
  const int KB = K / 32, EB = (KB + 63) / 64;
  wq.assign((size_t)N * K, 0); we.assign((size_t)N * KB, EXP_NONE);
  for (int n = 0; n < N; ++n)
    for (int kb = 0; kb < KB; ++kb)
      we[(size_t)n * KB + kb] = quant_block<16, 32>(&W[(size_t)n * K + kb * 32], 32, &wq[(size_t)n * K + kb * 32]);
  std::vector<beat_t> s;
  for (int t = 0; t < N / 32; ++t) {
    for (int h = 0; h < 2; ++h) {
      beat_t x = 0;
      for (int k = 0; k < 16; ++k) x.range(32 * k + 31, 32 * k) = f2u(b[32 * t + 16 * h + k]);
      s.push_back(x);
    }
    for (int j = 0; j < 32; ++j) {
      int n = 32 * t + j;
      for (int kb = 0; kb < KB; ++kb) {
        beat_t x = 0;
        for (int k = 0; k < 32; ++k) x.range(16 * k + 15, 16 * k) = (ap_int<16>)wq[(size_t)n * K + kb * 32 + k];
        s.push_back(x);
      }
      for (int e = 0; e < EB; ++e) {
        beat_t x = 0;
        for (int k = 0; k < 64 && e * 64 + k < KB; ++k) x.range(8 * k + 7, 8 * k) = (ap_uint<8>)(uint8_t)(int8_t)we[(size_t)n * KB + e * 64 + k];
        s.push_back(x);
      }
    }
  }
  return s;
}

static int run_case(int rows, int K, int N, int mode, unsigned seed, int a_fp32 = 0, int d = 0, int hd = 0) {
  std::mt19937 g(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int KB = K / 32, rows_alloc = rows + 3, out_rows_alloc = rows + 5, out_ld = N;
  // activations: FP16 values with an outlier channel, like the residual stream
  std::vector<float> A((size_t)rows * K);
  for (size_t i = 0; i < A.size(); ++i) { A[i] = nd(g) * ((i % K) == 7 ? 40.0f : 1.0f); if (!a_fp32) A[i] = round_f16(A[i]); }
  std::vector<float> W((size_t)N * K), bias(N);
  for (auto& x : W) x = nd(g) * 0.03f;
  for (auto& x : bias) x = nd(g) * 0.1f;
  std::vector<int32_t> wq; std::vector<int> we;
  prepare(W, bias, N, K, wq, we);                      // reference quantisation (wq, we)
  // standard FP32 layout, split into nseg segments (3 for the fused q/k/v projection)
  const int nseg = mode == EPI_ROPE_F16 ? 3 : 1, Ng = N / nseg;
  const int seg_stride = (Ng * K / 16 + (Ng + 15) / 16 + 63) / 64 * 64;
  std::vector<beat_t> ws((size_t)nseg * seg_stride, 0);
  for (int g = 0; g < nseg; ++g) {
    for (int n = 0; n < Ng; ++n)
      for (int k = 0; k < K; ++k) {
        size_t idx = (size_t)n * K + k;
        ws[(size_t)g * seg_stride + idx / 16].range(32 * (idx % 16) + 31, 32 * (idx % 16)) = f2u(W[(size_t)(g * Ng + n) * K + k]);
      }
    for (int n = 0; n < Ng; ++n)
      ws[(size_t)g * seg_stride + (size_t)Ng * K / 16 + n / 16].range(32 * (n % 16) + 31, 32 * (n % 16)) = f2u(bias[g * Ng + n]);
  }

  std::vector<beat_t> a16((size_t)KB * rows_alloc * (a_fp32 ? 2 : 1), 0);
  for (int r = 0; r < rows; ++r)
    for (int kb = 0; kb < KB; ++kb) {
      if (a_fp32) {
        for (int e = 0; e < 2; ++e) {
          beat_t x = 0;
          for (int k = 0; k < 16; ++k) x.range(32 * k + 31, 32 * k) = f2u(A[(size_t)r * K + kb * 32 + 16 * e + k]);
          a16[2 * ((size_t)kb * rows_alloc + r) + e] = x;
        }
      } else {
        beat_t x = 0;
        for (int k = 0; k < 32; ++k) x.range(16 * k + 15, 16 * k) = f32_to_f16(A[(size_t)r * K + kb * 32 + k]);
        a16[(size_t)kb * rows_alloc + r] = x;
      }
    }
  // positions for RoPE (token indices of a 64-frame clip), int32 packed 16 per beat
  std::vector<int> pos(rows);
  for (int r = 0; r < rows; ++r) pos[r] = (r * 2654435761u) % 8192u;
  std::vector<beat_t> posb((rows + 15) / 16, 0);
  for (int r = 0; r < rows; ++r) posb[r / 16].range(32 * (r % 16) + 31, 32 * (r % 16)) = (uint32_t)pos[r];
  // output buffer; residual mode starts from a known FP32 residual
  size_t out_beats = (mode == EPI_F32_ROWMAJOR) ? (size_t)rows * N / 16
                   : (mode == EPI_RESID || mode == EPI_F32_BLK) ? 2 * (size_t)(N / 32) * out_rows_alloc : (size_t)(N / 32) * out_rows_alloc;
  std::vector<beat_t> out(out_beats, 0);
  std::vector<float> resid((size_t)rows * N);
  for (auto& x : resid) x = nd(g) * 5.0f;
  if (mode == EPI_RESID)
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < N; ++c) {
        size_t bt = 2 * ((size_t)(c / 32) * out_rows_alloc + r) + (c % 32) / 16;
        out[bt].range(32 * (c % 16) + 31, 32 * (c % 16)) = f2u(resid[(size_t)r * N + c]);
      }

  // co-simulation copies `depth` (65536) beats from every pointer: pad the buffers
  const size_t DEPTH = 65536;
  if (a16.size() < DEPTH) a16.resize(DEPTH, 0);
  if (ws.size() < DEPTH) ws.resize(DEPTH, 0);
  if (posb.size() < DEPTH) posb.resize(DEPTH, 0);
  if (out.size() < DEPTH) out.resize(DEPTH, 0);
  gemm_top(a16.data(), ws.data(), mode == EPI_ROPE_F16 ? posb.data() : out.data(), out.data(), rows, rows_alloc, K, N, mode,
           out_rows_alloc, out_ld, a_fp32, d, hd, nseg, seg_stride);

  int bad = 0;
  std::vector<float> Y((size_t)rows * N);
  for (int r = 0; r < rows; ++r) {
    int32_t aq[32]; int ea[128];
    std::vector<int32_t> arow(K);
    for (int kb = 0; kb < KB; ++kb) {
      ea[kb] = quant_block<16, 32>(&A[(size_t)r * K + kb * 32], 32, aq);
      for (int k = 0; k < 32; ++k) arow[kb * 32 + k] = aq[k];
    }
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int kb = 0; kb < KB; ++kb) {
        double s = 0;
        for (int k = 0; k < 32; ++k) s += (double)arow[kb * 32 + k] * wq[(size_t)n * K + kb * 32 + k];
        acc += (float)s * block_scale<16>(ea[kb], we[(size_t)n * KB + kb]);
      }
      Y[(size_t)r * N + n] = acc + bias[n];
    }
  }
  if (mode == EPI_ROPE_F16) {      // q and k column ranges, as the model does
    std::vector<float> qk((size_t)rows * d);
    for (int part = 0; part < 2; ++part) {
      for (int r = 0; r < rows; ++r) for (int c = 0; c < d; ++c) qk[(size_t)r * d + c] = Y[(size_t)r * N + part * d + c];
      rope(qk.data(), rows, d, hd, pos.data());
      for (int r = 0; r < rows; ++r) for (int c = 0; c < d; ++c) Y[(size_t)r * N + part * d + c] = qk[(size_t)r * d + c];
    }
  }
  for (int r = 0; r < rows; ++r)
    for (int n = 0; n < N; ++n) {
      float y = Y[(size_t)r * N + n], got;
      if (mode == EPI_GELU_F16) y = gelu(y);
      if (mode == EPI_F16 || mode == EPI_GELU_F16 || mode == EPI_ROPE_F16) {
        y = round_f16(y);
        got = f16_to_f32((uint16_t)out[(size_t)(n / 32) * out_rows_alloc + r].range(16 * (n % 32) + 15, 16 * (n % 32)));
      } else if (mode == EPI_RESID || mode == EPI_F32_BLK) {
        if (mode == EPI_RESID) y = resid[(size_t)r * N + n] + y;
        size_t bt = 2 * ((size_t)(n / 32) * out_rows_alloc + r) + (n % 32) / 16;
        got = u2f((uint32_t)out[bt].range(32 * (n % 16) + 31, 32 * (n % 16)));
      } else {
        size_t idx = (size_t)r * out_ld + n;
        got = u2f((uint32_t)out[idx / 16].range(32 * (idx % 16) + 31, 32 * (idx % 16)));
      }
      if (f2u(got) != f2u(y)) {
        if (bad < 5) printf("  mismatch r=%d n=%d got %.8g want %.8g\n", r, n, got, y);
        ++bad;
      }
    }
  printf("rows=%d K=%d N=%d mode=%d: %s (%d mismatches)\n", rows, K, N, mode, bad ? "FAIL" : "ok", bad);
  return bad;
}

int main(int argc, char** argv) {
  int bad = 0;
  if (argc == 6) {   // one case: rows K N mode seed (co-simulation)
    bad += run_case(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));
    printf(bad ? "TEST FAILED\n" : "TEST PASSED\n");
    return bad ? 1 : 0;
  }
  bad += run_case(96, 1024, 64, EPI_F16, 1);
  bad += run_case(40, 384, 96, EPI_GELU_F16, 2);
  bad += run_case(1, 384, 32, EPI_RESID, 3);           // single row (predictor layer-0 shortcut)
  bad += run_case(70, 1536, 64, EPI_RESID, 4);
  bad += run_case(300, 4096, 32, EPI_F32_ROWMAJOR, 5);  // two A super-tiles (ms = 256)
  bad += run_case(70, 128, 384, EPI_ROPE_F16, 6, 0, 128, 64);   // qkv with RoPE, encoder heads
  bad += run_case(45, 96, 288, EPI_ROPE_F16, 7, 0, 96, 32);     // qkv with RoPE, predictor heads
  bad += run_case(50, 1536, 64, EPI_F32_BLK, 8, 1);             // patch embedding: FP32 A
  bad += run_case(600, 4096, 64, EPI_RESID, 9);                 // three super-tiles in the v11 tile (ms 256)
  bad += run_case(1500, 1536, 64, EPI_F32_BLK, 10, 1);          // FP32 A, three super-tiles in the tile (ms 682)
  printf(bad ? "TEST FAILED\n" : "TEST PASSED\n");
  return bad ? 1 : 0;
}
