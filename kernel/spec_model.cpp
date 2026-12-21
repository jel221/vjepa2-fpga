// Bit-level C++ model of the accelerator's arithmetic (not the HLS kernel itself).
//
//   spec_model CASE_DIR OUT.bin [--pred8]
//
// Reads CASE_DIR/{weights,input}.{bin,json}, runs V-JEPA 2 with the hardware number
// formats and dataflow order, and writes OUT.bin in the problem's output layout.
// It is the reference the HLS kernel's C simulation is compared against, op by op.
//
// Dataflow decisions mirrored here:
//  - GEMM A operands are loaded from FP16 rows and quantised to BFP on load; weights are
//    BFP prepared on the CPU. Block dot products are exact integers, scaled by
//    2^(ea + eb - 2(M-2)), converted to FP32 and accumulated in FP32 in block order.
//  - The patch embedding's A operand is computed from the FP32 video directly
//    (normalise in FP32, quantise), never stored as FP16.
//  - LayerNorm in FP32, output stored FP16. Residual stream FP32.
//  - q, k, v: GEMM + bias, RoPE in FP32, stored FP16. Attention: online softmax over key
//    with a two-pass softmax (exact row max, then exp2_lut); P and V quantised along keys.
//  - Attention output and GELU output stored FP16.
//  - Predictor layer 0: all target rows equal the mask token, so their LN and Q/K/V
//    projections are computed once. Predictor last layer: only target rows are queried.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "spec_ops.h"

// ---------------------------------------------------------------- tensor files
struct TensorFile {
  std::vector<char> data;
  std::map<std::string, std::pair<size_t, size_t>> dir;   // name -> (offset, bytes)
  void load(const std::string& stem) {
    std::ifstream b(stem + ".bin", std::ios::binary);
    if (!b) { fprintf(stderr, "cannot read %s.bin\n", stem.c_str()); exit(1); }
    data.assign(std::istreambuf_iterator<char>(b), {});
    std::ifstream j(stem + ".json");
    std::stringstream ss; ss << j.rdbuf();
    std::string s = ss.str();
    size_t p = 0;
    while ((p = s.find("\"name\"", p)) != std::string::npos) {
      size_t q1 = s.find('"', s.find(':', p) + 1), q2 = s.find('"', q1 + 1);
      std::string name = s.substr(q1 + 1, q2 - q1 - 1);
      size_t o = s.find("\"offset\"", q2), by = s.find("\"bytes\"", q2);
      size_t off = strtoull(s.c_str() + s.find(':', o) + 1, nullptr, 10);
      size_t nb = strtoull(s.c_str() + s.find(':', by) + 1, nullptr, 10);
      dir[name] = {off, nb};
      p = q2;
    }
  }
  const float* f(const std::string& name) const {
    auto it = dir.find(name);
    if (it == dir.end()) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(1); }
    return (const float*)(data.data() + it->second.first);
  }
  const int32_t* i(const std::string& name) const { return (const int32_t*)f(name); }
};

static void store_f16(float* x, size_t n) {
#pragma omp parallel for
  for (size_t i = 0; i < n; ++i) x[i] = round_f16(x[i]);
}

// Row statistics in the order of the GEMM epilogue (config.h, v9): per 32-column tile four
// 8-lane trees, tile sum (q0 + q1) + (q2 + q3), tiles in column order; sums of z and z * z.
static inline float tree8(const float* v) {
  return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}
// v11 (three tiles, --split3): tile k of 3 owns column tiles [t0_k, t1_k) (the first NT % 3
// tiles get one more) and accumulates its own partial sums in column order; LN adds the
// partials as (P0 + P1) + P2.
static int g_split3 = 0;      // number of parts (tiles with GEMMs); 0: off
// --rowsplit (chunked attention / GEMM overlap): proj, fc1 and fc2 run row-split (one GEMM tile
// computes all columns of its rows and zeroes the other tiles' partial sums), so the statistics
// they leave are unsplit sums; the patch / predictor embedding GEMMs stay column-split.
static bool g_rowsplit = false;
static void row_stats_range(const float* r, int t0, int t1, float& s1, float& s2) {
  s1 = 0.0f; s2 = 0.0f;
  for (int t = t0; t < t1; ++t) {
    float qs[4], qq[4];
    for (int q = 0; q < 4; ++q) {
      float zs[8], zq[8];
      for (int k = 0; k < 8; ++k) { zs[k] = r[32 * t + 8 * q + k]; zq[k] = zs[k] * zs[k]; }
      qs[q] = tree8(zs); qq[q] = tree8(zq);
    }
    const float b1 = (qs[0] + qs[1]) + (qs[2] + qs[3]), b2 = (qq[0] + qq[1]) + (qq[2] + qq[3]);
    s1 = t == t0 ? b1 : s1 + b1;
    s2 = t == t0 ? b2 : s2 + b2;
  }
}
static void row_stats(const float* r, int d, float& s1, float& s2, bool split) {
  if (g_split3 && split) {
    const int P = g_split3, NT = d / 32, base = NT / P, ex = NT % P;
    int t0 = 0;
    for (int k = 0; k < P; ++k) {
      const int t1 = t0 + base + (k < ex ? 1 : 0);
      float a1, a2;
      row_stats_range(r, t0, t1, a1, a2);
      s1 = k == 0 ? a1 : s1 + a1;
      s2 = k == 0 ? a2 : s2 + a2;
      t0 = t1;
    }
    return;
  }
  for (int t = 0; t < d / 32; ++t) {
    float qs[4], qq[4];
    for (int q = 0; q < 4; ++q) {
      float zs[8], zq[8];
      for (int k = 0; k < 8; ++k) { zs[k] = r[32 * t + 8 * q + k]; zq[k] = zs[k] * zs[k]; }
      qs[q] = tree8(zs); qq[q] = tree8(zq);
    }
    const float b1 = (qs[0] + qs[1]) + (qs[2] + qs[3]), b2 = (qq[0] + qq[1]) + (qq[2] + qq[3]);
    s1 = t == 0 ? b1 : s1 + b1;
    s2 = t == 0 ? b2 : s2 + b2;
  }
}

// LayerNorm in the rounding order of units::layernorm. stats (v9): mean and variance from the
// epilogue's row sums (var = s2 / d - mean^2). Otherwise two passes: per 32-column block, two
// sequential 16-value half sums added (S(h0) + S(h1)), blocks accumulated in column order.
static bool g_nostats = false;   // v11 three-tile kernel: two-pass LayerNorm everywhere
static void layernorm(const float* x, int n, int d, const float* g, const float* b, float* out, bool f16,
                      bool stats, bool split = true) {
  if (g_nostats) stats = false;
#pragma omp parallel for
  for (int i = 0; i < n; ++i) {
    const float* r = x + (size_t)i * d;
    auto blocksum = [&](bool sq, float mean) {
      float acc = 0.0f;
      for (int cb = 0; cb < d / 32; ++cb) {
        float h[2];
        for (int hh = 0; hh < 2; ++hh) {
          const float* v = r + cb * 32 + 16 * hh;
          float s = sq ? (v[0] - mean) * (v[0] - mean) : v[0];
          for (int k = 1; k < 16; ++k) s += sq ? (v[k] - mean) * (v[k] - mean) : v[k];
          h[hh] = s;
        }
        float blk = h[0] + h[1];
        acc = cb == 0 ? blk : acc + blk;
      }
      return acc;
    };
    float mean, inv;
    if (stats) {
      float s1, s2;
      row_stats(r, d, s1, s2, split);
      mean = s1 / (float)d;
      float v = s2 / (float)d - mean * mean;
      if (v < 0.0f) v = 0.0f;
      inv = 1.0f / std::sqrt(v + 1e-6f);
    } else {
      mean = blocksum(false, 0.0f) / (float)d;
      inv = 1.0f / std::sqrt(blocksum(true, mean) / (float)d + 1e-6f);
    }
    for (int k = 0; k < d; ++k) {
      float y = (r[k] - mean) * inv * g[k] + b[k];
      out[(size_t)i * d + k] = f16 ? round_f16(y) : y;
    }
  }
}

static int g_mx = 0;   // experiment: predictor attention_mx variant (1-4)
static bool g_flash = false;
static bool g_p8m = false;    // x8: packed 8-bit predictor attention (spec_ops.h attention_p8m)
static bool g_pvfx = false;   // x8 area study: fixed-point P.V accumulation (spec_ops.h PVFX)
static bool g_fx = false;      // v11: fixed-point flash softmax (spec_ops.h attention_flash_fx)   // v11 study: flash-style attention (online softmax) everywhere

// ---------------------------------------------------------------- transformer block
struct Stack { int d, heads, hd, mlp; };

// M, B: GEMM format; AM, AB: attention (QK, PV) format
template <int M, int B, int AM = M, int AB = B>
struct Model {
  const TensorFile& W;
  std::map<std::string, BFP> wq;
  explicit Model(const TensorFile& w) : W(w) {}
  const BFP& weight(const std::string& name, int rows, int K) {
    auto it = wq.find(name);
    if (it == wq.end()) it = wq.emplace(name, quantize<M, B>(W.f(name), rows, K)).first;
    return it->second;
  }
  // out = quant(x16) W^T + b, x16 already FP16-rounded [n, K]
  void linear(const float* x16, int n, int K, const std::string& name, int N, float* out) {
    BFP A = quantize<M, B>(x16, n, K);
    gemm_ref<M>(A, weight(name + ".weight", N, K), W.f(name + ".bias"), out);
  }
  // One pre-norm block on x [n, d] (FP32, updated in place). pos: token index of each row.
  // q_from: first row whose output is needed (rows < q_from skip queries, proj and MLP).
  // same_from: rows >= same_from are identical (predictor layer 0): LN/QKV computed once.
  void block(F32& x, int n, const Stack& s, const std::string& p, const int* pos, int q_from, int same_from,
             bool first) {
    const int d = s.d;
    F32 h((size_t)n * d), q((size_t)n * d), k((size_t)n * d), v((size_t)n * d);
    int nrow = same_from < n ? same_from + 1 : n;           // rows actually computed
    // LN1 statistics come from the previous fc2 / patch GEMM, except in the predictor's first
    // layer (same_from < n: its target rows are mask-token copies)
    layernorm(x.data(), nrow, d, W.f(p + ".norm1.weight"), W.f(p + ".norm1.bias"), h.data(), true, same_from >= n || g_split3,
              !g_rowsplit || first);   // v11 (--split3): the mask-token rows carry statistics too
    linear(h.data(), nrow, d, p + ".attention.query", d, q.data());
    linear(h.data(), nrow, d, p + ".attention.key", d, k.data());
    linear(h.data(), nrow, d, p + ".attention.value", d, v.data());
    for (int i = nrow; i < n; ++i) {                        // replicate the shared row
      memcpy(&q[(size_t)i * d], &q[(size_t)same_from * d], d * 4);
      memcpy(&k[(size_t)i * d], &k[(size_t)same_from * d], d * 4);
      memcpy(&v[(size_t)i * d], &v[(size_t)same_from * d], d * 4);
    }
    rope(q.data(), n, d, s.hd, pos);
    rope(k.data(), n, d, s.hd, pos);
    store_f16(q.data(), q.size()); store_f16(k.data(), k.size()); store_f16(v.data(), v.size());
    const int nq = n - q_from;
    F32 a((size_t)nq * d), o((size_t)nq * d);
    if (g_fx && g_p8m && s.hd == 32 && n % 64 == 0) {
      if (g_pvfx) attention_p8m<true>(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
      else attention_p8m(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
    } else if (g_fx) {
      if (AM == 8) attention_flash_fx<8>(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
      else if (g_pvfx) attention_flash_fx<16, true>(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
      else attention_flash_fx<16>(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
    } else if (g_flash) {
      if (AM == 8) attention_flash<8>(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
      else attention_flash<16>(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
    } else if (g_mx && s.hd == 32) {
      typedef void (*AF)(const float*, int, const float*, const float*, int, int, int, float*);
      static const AF mx[4] = {attention_mx<8, 7, 8, 7>, attention_mx<7, 7, 7, 7>, attention_mx<8, 8, 8, 8>,
                               attention_mx<7, 8, 7, 8>};
      mx[g_mx - 1](q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
    } else if (AM == 8 && s.hd == 32 && n % 64 == 0)
      attention8(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
    else
      attention<AM, AB>(q.data() + (size_t)q_from * d, nq, k.data(), v.data(), n, d, s.hd, a.data());
    store_f16(a.data(), a.size());
    linear(a.data(), nq, d, p + ".attention.proj", d, o.data());
    float* xr = x.data() + (size_t)q_from * d;
    for (size_t i = 0; i < o.size(); ++i) xr[i] += o[i];
    F32 h2((size_t)nq * d), f1((size_t)nq * s.mlp), f2((size_t)nq * d);
    layernorm(xr, nq, d, W.f(p + ".norm2.weight"), W.f(p + ".norm2.bias"), h2.data(), true, true, !g_rowsplit);
    linear(h2.data(), nq, d, p + ".mlp.fc1", s.mlp, f1.data());
#pragma omp parallel for
    for (size_t i = 0; i < f1.size(); ++i) f1[i] = round_f16(gelu(f1[i]));
    linear(f1.data(), nq, s.mlp, p + ".mlp.fc2", d, f2.data());
    for (size_t i = 0; i < f2.size(); ++i) xr[i] += f2[i];
  }
};

// ---------------------------------------------------------------- full model
template <int PM, int PB, int PAM = PM, int PAB = PB>
void run(const TensorFile& W, const TensorFile& I, float* feat_out, float* pred_out, int enc_layers, int pred_layers) {
  const int32_t* hdr = I.i("header");
  const int T = hdr[0], nc = hdr[3], nt = hdr[4];
  const float* video = I.f("video");
  const int32_t* ctx = I.i("context_index");
  const int32_t* tgt = I.i("target_index");
  const Stack enc{1024, 16, 64, 4096}, pred{384, 12, 32, 1536};
  (void)T;

  // patch embedding: tubelet vectors (c, dt, dy, dx), normalised in FP32, never stored FP16
  const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
  F32 pt((size_t)nc * 1536);
#pragma omp parallel for
  for (int i = 0; i < nc; ++i) {
    int idx = ctx[i], t = idx / 256, hh = (idx % 256) / 16, ww = idx % 16;
    for (int c = 0; c < 3; ++c) for (int dt = 0; dt < 2; ++dt) for (int dy = 0; dy < 16; ++dy) for (int dx = 0; dx < 16; ++dx) {
      float px = video[(((size_t)(2 * t + dt) * 3 + c) * 256 + 16 * hh + dy) * 256 + 16 * ww + dx];
      pt[(size_t)i * 1536 + ((c * 2 + dt) * 16 + dy) * 16 + dx] = (px - mean[c]) * (1.0f / stdv[c]);
    }
  }
  Model<16, 32> E(W);
  F32 x((size_t)nc * 1024);
  {
    BFP A = quantize<16, 32>(pt.data(), nc, 1536);
    gemm_ref<16>(A, E.weight("encoder.embeddings.patch_embeddings.proj.weight", 1024, 1536),
             W.f("encoder.embeddings.patch_embeddings.proj.bias"), x.data());
  }
  std::vector<int> cpos(ctx, ctx + nc);
  for (int l = 0; l < enc_layers; ++l) {
    E.block(x, nc, enc, "encoder.layer." + std::to_string(l), cpos.data(), 0, nc, l == 0);
    fprintf(stderr, "encoder layer %d\r", l);
  }
  F32 feat((size_t)nc * 1024);
  layernorm(x.data(), nc, 1024, W.f("encoder.layernorm.weight"), W.f("encoder.layernorm.bias"), feat.data(), false, true, !g_rowsplit || enc_layers == 0);
  memcpy(feat_out, feat.data(), feat.size() * 4);

  // predictor
  Model<PM, PB, PAM, PAB> P(W);
  const int n = nc + nt;
  F32 z((size_t)n * 384);
  {
    F32 f16 = feat;
    store_f16(f16.data(), f16.size());                     // features stored FP16 for the GEMM
    P.linear(f16.data(), nc, 1024, "predictor.embeddings.predictor_embeddings", 384, z.data());
  }
  const float* mask = W.f("predictor.embeddings.mask_tokens") + 384;   // mask_tokens[1]
  for (int i = nc; i < n; ++i) memcpy(&z[(size_t)i * 384], mask, 384 * 4);
  std::vector<int> pos(n);
  for (int i = 0; i < nc; ++i) pos[i] = ctx[i];
  for (int i = 0; i < nt; ++i) pos[nc + i] = tgt[i];
  for (int l = 0; l < pred_layers; ++l) {
    P.block(z, n, pred, "predictor.layer." + std::to_string(l), pos.data(), l == pred_layers - 1 ? nc : 0, l == 0 ? nc : n, l == 0);
    fprintf(stderr, "predictor layer %d\r", l);
  }
  F32 zn((size_t)nt * 384), out((size_t)nt * 1024);
  layernorm(&z[(size_t)nc * 384], nt, 384, W.f("predictor.layernorm.weight"), W.f("predictor.layernorm.bias"), zn.data(), true, pred_layers > 0, !g_rowsplit || pred_layers == 0);
  P.linear(zn.data(), nt, 384, "predictor.proj", 1024, out.data());
  memcpy(pred_out, out.data(), out.size() * 4);
  fprintf(stderr, "\n");
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: spec_model CASE_DIR OUT.bin [--pred8 | --pred8-attn] [--layers ENC PRED]\n"); return 2; }
  bool pred8 = false, pred8a = false, pred832 = false;
  int enc_layers = 24, pred_layers = 12;
  for (int a = 3; a < argc; ++a) {
    if (!strcmp(argv[a], "--pred8")) pred8 = true;
    else if (!strcmp(argv[a], "--pred8-attn")) pred8a = true;
    else if (!strcmp(argv[a], "--mx") && a + 1 < argc) g_mx = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--flash")) g_flash = true;
    else if (!strcmp(argv[a], "--split3")) g_split3 = 3;
    else if (!strcmp(argv[a], "--split2")) g_split3 = 2;
    else if (!strcmp(argv[a], "--rowsplit")) g_rowsplit = true;
    else if (!strcmp(argv[a], "--nostats")) g_nostats = true;
    else if (!strcmp(argv[a], "--fx")) g_fx = true;
    else if (!strcmp(argv[a], "--p8m")) g_p8m = true;
    else if (!strcmp(argv[a], "--pvfx")) g_pvfx = true;
    else if (!strcmp(argv[a], "--pred8-32")) pred832 = true;
    else if (!strcmp(argv[a], "--layers") && a + 2 < argc) { enc_layers = atoi(argv[a + 1]); pred_layers = atoi(argv[a + 2]); a += 2; }
  }
  std::string c = argv[1];
  TensorFile W, I;
  W.load(c + "/weights");
  I.load(c + "/input");
  // output layout: context_features f32[2048, 1024] then predictions f32[6144, 1024]
  std::vector<float> out((size_t)(2048 + 6144) * 1024, 0.0f);
  float *feat = out.data(), *pred = out.data() + (size_t)2048 * 1024;
  if (pred832) run<8, 32>(W, I, feat, pred, enc_layers, pred_layers);   // predictor GEMMs + attention bfp8/32
  else if (pred8) run<8, 16>(W, I, feat, pred, enc_layers, pred_layers);
  else if (pred8a) run<16, 32, 8, 16>(W, I, feat, pred, enc_layers, pred_layers);
  else run<16, 32>(W, I, feat, pred, enc_layers, pred_layers);
  std::ofstream o(argv[2], std::ios::binary);
  o.write((const char*)out.data(), out.size() * 4);
  return 0;
}
