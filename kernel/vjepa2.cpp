// V-JEPA 2 ViT-L (encoder + predictor) on one HLS kernel.
//
// The model runs as a sequence of phases (schedule below); in each phase an attention-side
// process and a GEMM-side process run concurrently. Each engine (GEMM, attention, LayerNorm,
// ...) has exactly one call site and therefore one hardware instance. Engines address HBM
// through AXI masters whose pointer registers are 0; buffer locations come in as
// byte-address registers:
//   gmem0  weights (the standard FP32 weights.bin, quantised on the fly; weight_offsets.h)
//   gmem1  GEMM-side reads (GEMM A operand, LayerNorm input, video)
//   gmem2  GEMM-side writes (scratch tensors and the output buffer)
//   gmem3  GEMM-side second read port (residual, LayerNorm second half, positions, mask token)
//   gmem4  attention Q/K reads, gmem5 attention V reads, gmem6 attention writes
// enc_layers / pred_layers are 24 / 12 in normal use (smaller values are for simulation).
#include "attention.h"

// Predictor attention in the packed 8-bit mode (bfp8, blocks of 16).
#ifndef PRED8_ATTN
#define PRED8_ATTN ATTN_P8_HW
#endif
#include "gemm.h"
#include "units.h"
#include "weight_offsets.h"

static const int R = 8192;                     // rows_alloc of every blocked scratch tensor
// scratch layout (beats from the scratch base)
static const size_t S_X32 = 0;                                 // FP32 residual [R, <=1024]
static const size_t S_H16 = S_X32 + 2 * 32 * (size_t)R;        // FP16 LayerNorm out [R, <=1024]
static const size_t S_QKV = S_H16 + 32 * (size_t)R;            // FP16 qkv [R, <=3072]
static const size_t S_A16 = S_QKV + 96 * (size_t)R;            // FP16 attention out [R, <=1024]
static const size_t S_F16 = S_A16 + 32 * (size_t)R;            // FP16 MLP hidden [R, <=4096]
static const size_t S_P32 = S_F16 + 128 * (size_t)R;           // FP32 patch vectors [R, 1536]
static const size_t S_FEAT = S_P32 + 2 * 48 * (size_t)R;       // FP16 encoder features [R, 1024]
static const size_t S_POS = S_FEAT + 32 * (size_t)R;           // int32 token positions [R]
static const size_t S_END = S_POS + R / 16;

enum Kind { K_POS, K_PATCH, K_GEMM, K_ATTN, K_LN, K_FILL, K_ZERO, K_NONE };

struct Op {
  int kind;
  size_t a, w, r, o, o2;          // beat addresses for the read, weight, second-read, write ports
  gemm::Params g;
  attn::Params at;
  units::LnParams ln;
  int n0, n1;                     // small-op sizes
  int wait;                       // GEMM side: wait for an attention chunk token first
};

// GEMM parameters; weights w (FP32 [N, K]) and bias b are beat offsets in weights.bin.
static gemm::Params gp(int rows, int K, int N, int mode, uint32_t w, uint32_t b, int a_fp32 = 0, int d = 0,
                       int hd = 0, int out_ld = 0) {
  gemm::Params g;
  g.rows = rows; g.rows_alloc = R; g.K = K; g.N = N; g.mode = mode; g.out_rows_alloc = R;
  g.out_ld = out_ld; g.a_fp32 = a_fp32; g.d = d; g.hd = hd;
  g.wseg[0] = g.wseg[1] = g.wseg[2] = w;
  g.bseg[0] = g.bseg[1] = g.bseg[2] = b;
  g.seg_tiles = N / 32;
  g.seg_n[0] = g.seg_n[1] = g.seg_n[2] = N / 32;
  g.oseg[0] = 0; g.oseg[1] = N / 32; g.oseg[2] = 2 * (N / 32);
  g.a_keep = 0;
  g.stat_r0 = 0;
  g.a_cap = 0;
  return g;
}

// fused q/k/v projection of one layer: three segments of d / 32 tiles each
static gemm::Params gp_qkv(int rows, int d, int hd, const uint32_t* L) {
  gemm::Params g = gp(rows, d, 3 * d, EPI_ROPE_F16, L[wofs::L_Q_W], L[wofs::L_Q_B], 0, d, hd);
  g.wseg[1] = L[wofs::L_K_W]; g.bseg[1] = L[wofs::L_K_B];
  g.wseg[2] = L[wofs::L_V_W]; g.bseg[2] = L[wofs::L_V_B];
  g.seg_tiles = d / 32;
  g.seg_n[0] = g.seg_n[1] = g.seg_n[2] = d / 32;
  g.oseg[0] = 0; g.oseg[1] = d / 32; g.oseg[2] = 2 * (d / 32);
  return g;
}

// stats: take the row statistics the GEMM epilogue left for rows stat_r0 .. (v9)
static units::LnParams lp(int rows, int d, uint32_t gamma, uint32_t beta, int write32 = 0, int stats = 0,
                          int stat_r0 = 0) {
  units::LnParams l;
  l.rows = rows; l.d = d; l.in_ra = R; l.out_ra = R; l.write32 = write32; l.beta_off = beta - gamma;
  l.stats = stats; l.stat_r0 = stat_r0;
  return l;
}

// ---------------------------------------------------------------- schedule
// The model runs as E + P + 1 phases (E encoder, P predictor layers). Each phase is a
// dataflow region of two processes that run concurrently:
//   attention side  the attention engine (ports gmem4-6)
//   GEMM side       GEMM, LayerNorm and the small passes (ports gmem0-3)
// Phase 0: patch embedding, LN1 and q/k/v of layer 0. Phase l + 1: the attention side
// computes layer l in query chunks (K / V^T of all heads loaded once, kept on chip) and posts
// a token after each chunk; the GEMM side runs the rest of layer l (proj + residual, LN2,
// fc1, fc2 + residual) on each chunk as soon as its token arrives, so attention of chunk
// c + 1 overlaps the GEMMs of chunk c; then LN1 and q/k/v of the next layer (or the
// encoder/predictor transitions and the output). Tokens only go attention -> GEMM within a
// phase, and every engine is called from one process (one hardware instance each).
struct Ctx {
  size_t W, IN, OUT, S;
  int T, nc, nt, E, P;
  int ct;          // query chunk target rows (skip_mask bits 8-15, x 32); 0: the v7 rule
};

// Query chunks of a layer with `rows` rows. Each chunk re-reads the GEMM weights, so a chunk
// must stay compute-bound (>= 256 rows at TM 4 by the cycle model); smaller chunks expose less
// of the first attention chunk and of the last tail. v7 rule: 1, 2 or 4 chunks of >= 512 rows.
static const int MAX_CHUNKS = 32;
static int chunk_rows(int rows, int ct) {
#pragma HLS INLINE off
  int n = rows >= 2048 ? 4 : rows >= 1024 ? 2 : 1;
  if (ct > 0) {
    n = (rows + ct / 2) / ct;
    if (n < 1) n = 1;
    if (n > MAX_CHUNKS) n = MAX_CHUNKS;
  }
  return ((rows + n - 1) / n + 7) / 8 * 8;
}
static int n_chunks(int rows, int ct) {
  const int cs = chunk_rows(rows, ct);
  return (rows + cs - 1) / cs;
}

static Op op_none() {
  Op op;
  op.kind = K_NONE;
  op.a = op.w = op.r = op.o = op.o2 = 0;
  op.n0 = op.n1 = 0;
  op.wait = 0;
  op.g = gp(0, 32, 32, EPI_F16, 0, 0);
  op.at.n = 0; op.at.q0 = 0; op.at.nq = 0; op.at.d = 32; op.at.hd = 32; op.at.rows_alloc = R;
  op.at.out_rows_alloc = R; op.at.p8 = 0; op.at.h0 = 0; op.at.h1 = 0; op.at.kv_load = 0;
  op.ln = lp(0, 32, 0, 0);
  return op;
}

// patch embedding prologue: positions, tubelet gather, patch GEMM
static Op op_pre(int j, const Ctx& c) {
  Op op = op_none();
  const size_t ctx = c.IN + 1 + (size_t)c.T * 3 * 256 * 256 / 16, tgt = ctx + (c.nc + 15) / 16;
  if (j == 0) { op.kind = K_POS; op.a = ctx; op.r = tgt; op.o = c.S + S_POS; op.n0 = c.nc; op.n1 = c.nt; }
  if (j == 1) { op.kind = K_PATCH; op.a = c.IN + 1; op.r = c.S + S_POS; op.o = c.S + S_P32; op.n0 = c.nc; }
  if (j == 2) {
    op.kind = K_GEMM; op.a = c.S + S_P32; op.w = c.W; op.o = c.S + S_X32;
    op.g = gp(c.nc, 1536, 1024, EPI_F32_BLK, wofs::PATCH_W, wofs::PATCH_B, 1);
  }
  return op;
}

// One transformer layer's geometry: stack (0 encoder, 1 predictor), weights L, width d,
// head dim, rows n (keys), query rows q0 .. q0 + nq - 1 (the predictor's last layer only
// updates the target rows).
struct Lay {
  int pred, l, d, hd, mlp, n, q0, nq;
  const uint32_t* L;
};

static Lay lay_of(int pred, int l, const Ctx& c) {
  Lay y;
  y.pred = pred;
  y.l = l;
  if (!pred) { y.d = 1024; y.hd = 64; y.mlp = 4096; y.n = c.nc; y.q0 = 0; y.nq = c.nc; y.L = wofs::ENC[l]; }
  else {
    const bool last = (l == c.P - 1);
    y.d = 384; y.hd = 32; y.mlp = 1536; y.n = c.nc + c.nt; y.q0 = last ? c.nc : 0; y.nq = last ? c.nt : y.n;
    y.L = wofs::PRED[l];
  }
  return y;
}

// LN1 (j = 0) and the fused q/k/v projection (j = 1) of a layer, all rows
static Op op_head(const Lay& y, int j, const Ctx& c) {
  Op op = op_none();
  const uint32_t* L = y.L;
  if (j == 0) {
    op.kind = K_LN; op.a = c.S + S_X32; op.w = c.W + L[wofs::L_LN1_W]; op.o = c.S + S_H16;
    // statistics from the previous fc2 (or the patch GEMM); not for the predictor's first
    // layer, whose target rows are mask-token copies
    op.ln = lp(y.n, y.d, L[wofs::L_LN1_W], L[wofs::L_LN1_B], 0, !(y.pred && y.l == 0), 0);
  } else {
    op.kind = K_GEMM; op.a = c.S + S_H16; op.w = c.W; op.r = c.S + S_POS; op.o = c.S + S_QKV;
    op.g = gp_qkv(y.n, y.d, y.hd, L);
  }
  return op;
}

// attention of query chunk k (rows r0 .. r0 + cr - 1 of the layer's queries); the first chunk
// loads K / V^T of all heads
static Op op_attn_chunk(const Lay& y, int k, const Ctx& c) {
  Op op = op_none();
  const int cs = chunk_rows(y.nq, c.ct), r0 = k * cs, cr = y.nq - r0 < cs ? y.nq - r0 : cs;
  op.kind = K_ATTN; op.a = c.S + S_QKV; op.r = c.S + S_QKV; op.o = c.S + S_A16 + r0;
  op.at.n = y.n; op.at.q0 = y.q0 + r0; op.at.nq = cr; op.at.d = y.d; op.at.hd = y.hd;
  op.at.h0 = 0; op.at.h1 = y.d / y.hd; op.at.kv_load = k == 0;
  op.at.rows_alloc = R; op.at.out_rows_alloc = R; op.at.p8 = y.pred ? PRED8_ATTN : 0;
  return op;
}

// rest of the layer on query chunk k: s = 0 proj + residual, 1 LN2, 2 fc1 (GELU), 3 fc2 +
// residual. Row-relative tensors (A16, H16, F16) use the chunk's rows; the residual stream
// X32 uses absolute rows q0 + r0.
static Op op_tail_chunk(const Lay& y, int k, int s, const Ctx& c) {
  Op op = op_none();
  const uint32_t* L = y.L;
  const size_t S = c.S, W = c.W;
  const int cs = chunk_rows(y.nq, c.ct), r0 = k * cs, cr = y.nq - r0 < cs ? y.nq - r0 : cs;
  const size_t x = S + S_X32 + 2 * (size_t)(y.q0 + r0);
  switch (s) {
    case 0: op.kind = K_GEMM; op.a = S + S_A16 + r0; op.w = W; op.r = x; op.o = x;
            op.g = gp(cr, y.d, y.d, EPI_RESID, L[wofs::L_PROJ_W], L[wofs::L_PROJ_B]);
            op.g.stat_r0 = y.q0 + r0; break;
    case 1: op.kind = K_LN; op.a = x; op.w = W + L[wofs::L_LN2_W]; op.o = S + S_H16 + r0;
            op.ln = lp(cr, y.d, L[wofs::L_LN2_W], L[wofs::L_LN2_B], 0, 1, y.q0 + r0); break;
    case 2: op.kind = K_GEMM; op.a = S + S_H16 + r0; op.w = W; op.o = S + S_F16 + r0;
            op.g = gp(cr, y.d, y.mlp, EPI_GELU_F16, L[wofs::L_FC1_W], L[wofs::L_FC1_B]); break;
    default: op.kind = K_GEMM; op.a = S + S_F16 + r0; op.w = W; op.r = x; op.o = x;
            op.g = gp(cr, y.mlp, y.d, EPI_RESID, L[wofs::L_FC2_W], L[wofs::L_FC2_B]);
            op.g.stat_r0 = y.q0 + r0; break;
  }
  return op;
}

// encoder final LayerNorm (FP16 features + FP32 output rows), predictor embedding, mask rows
static Op op_mid(int j, const Ctx& c) {
  Op op = op_none();
  if (j == 0) {
    op.kind = K_LN; op.a = c.S + S_X32; op.w = c.W + wofs::ENC_LN_W; op.o = c.S + S_FEAT; op.o2 = c.OUT;
    op.ln = lp(c.nc, 1024, wofs::ENC_LN_W, wofs::ENC_LN_B, 1, 1, 0);
  }
  if (j == 1) {
    op.kind = K_GEMM; op.a = c.S + S_FEAT; op.w = c.W; op.o = c.S + S_X32;
    op.g = gp(c.nc, 1024, 384, EPI_F32_BLK, wofs::PEMB_W, wofs::PEMB_B);
  }
  if (j == 2) {   // mask_tokens[1]: 384 FP32 = 24 beats after mask_tokens[0]
    op.kind = K_FILL; op.r = c.W + wofs::MASK_TOKENS + 24; op.o = c.S + S_X32; op.n0 = c.nc; op.n1 = c.nt;
  }
  return op;
}

// predictor final LayerNorm, output projection, zero padding of both outputs
static Op op_out(int j, const Ctx& c) {
  Op op = op_none();
  const int nc = c.nc, nt = c.nt;
  if (j == 0) {
    op.kind = K_LN; op.a = c.S + S_X32 + 2 * nc; op.w = c.W + wofs::PRED_LN_W; op.o = c.S + S_H16;
    op.ln = lp(nt, 384, wofs::PRED_LN_W, wofs::PRED_LN_B, 0, c.P > 0, nc);
  }
  if (j == 1) {   // predictions: FP32 row-major at output byte 8388608
    op.kind = K_GEMM; op.a = c.S + S_H16; op.w = c.W; op.o = c.OUT + 8388608 / 64;
    op.g = gp(nt, 384, 1024, EPI_F32_ROWMAJOR, wofs::PROJ_W, wofs::PROJ_B, 0, 0, 0, 1024);
  }
  if (j == 2) { op.kind = K_ZERO; op.o = c.OUT + (size_t)nc * 64; op.n0 = (2048 - nc) * 64; }
  if (j == 3) { op.kind = K_ZERO; op.o = c.OUT + 8388608 / 64 + (size_t)nt * 64; op.n0 = (6144 - nt) * 64; }
  return op;
}

// layer attended in phase p (p >= 1): encoder layer p - 1, then predictor layers
static Lay lay_of_phase(int p, const Ctx& c) {
  return p - 1 < c.E ? lay_of(0, p - 1, c) : lay_of(1, p - 1 - c.E, c);
}

// GEMM-side operation j of phase p (K_NONE: end of phase); op.wait: wait for a token first
static Op gdecode(int p, int j, const Ctx& c) {
#pragma HLS INLINE off
  if (p == 0) {
    if (j < 3) return op_pre(j, c);
    j -= 3;
    return j < 2 ? op_head(lay_of(0, 0, c), j, c) : op_none();
  }
  const Lay y = lay_of_phase(p, c);
  const int nch = n_chunks(y.nq, c.ct);
  if (j < 4 * nch) {
    Op op = op_tail_chunk(y, j >> 2, j & 3, c);
    op.wait = (j & 3) == 0;
    return op;
  }
  j -= 4 * nch;
  const int l = p - 1;                     // global layer index of this phase
  if (l < c.E - 1) return j < 2 ? op_head(lay_of(0, l + 1, c), j, c) : op_none();
  if (l == c.E - 1) {
    if (j < 3) return op_mid(j, c);
    j -= 3;
    return j < 2 ? op_head(lay_of(1, 0, c), j, c) : op_none();
  }
  if (l < c.E + c.P - 1) return j < 2 ? op_head(lay_of(1, l - c.E + 1, c), j, c) : op_none();
  return j < 4 ? op_out(j, c) : op_none();
}

// attention-side operation j of phase p; posts a token after each
static Op adecode(int p, int j, const Ctx& c) {
#pragma HLS INLINE off
  if (p == 0) return op_none();
  const Lay y = lay_of_phase(p, c);
  return j < n_chunks(y.nq, c.ct) ? op_attn_chunk(y, j, c) : op_none();
}

static int op_class(int kind) {
  return kind == K_GEMM ? 0 : kind == K_ATTN ? 1 : kind == K_LN ? 2 : 3;
}

static void attn_side(int p, Ctx c, const beat_t* hbm4, const beat_t* hbm5, beat_t* hbm6, hls::stream<int>& tok,
                      int skip_mask) {
  for (int j = 0; j < MAX_CHUNKS; ++j) {
    Op op = adecode(p, j, c);
    if (op.kind == K_NONE) break;
    if (!((skip_mask >> 1) & 1)) attn::run(hbm4 + op.a, hbm5 + op.r, hbm6 + op.o, op.at);
    tok.write(j);
  }
}

static void gemm_side(int p, Ctx c, const beat_t* hbm0, const beat_t* hbm1, beat_t* hbm2, const beat_t* hbm3,
                      hls::stream<int>& tok, int skip_mask) {
  for (int j = 0; j < 4 * MAX_CHUNKS + 8; ++j) {
    Op op = gdecode(p, j, c);
    if (op.kind == K_NONE) break;
    if (op.wait) (void)tok.read();
    // Profiling only (outputs are then wrong): skip_mask bit 0 GEMM, 1 attention, 2 LayerNorm,
    // 3 the small row passes. 0 in normal operation (abi.json).
    if (!((skip_mask >> op_class(op.kind)) & 1)) {
      switch (op.kind) {
        case K_GEMM: gemm::run(hbm1 + op.a, hbm0 + op.w, hbm3 + op.r, hbm2 + op.o, op.g); break;
        case K_LN: units::layernorm(hbm1 + op.a, hbm0 + op.w, hbm2 + op.o, hbm2 + op.o2, op.ln); break;
        case K_PATCH: units::patch_gather(hbm1 + op.a, hbm3 + op.r, hbm2 + op.o, op.n0, R); break;
        case K_POS: units::build_pos(hbm1 + op.a, hbm1 + op.r, hbm2 + op.o, op.n0, op.n1); break;
        case K_FILL: units::fill_rows(hbm3 + op.r, hbm2 + op.o, op.n0, op.n1, 384, R); break;
        case K_ZERO: units::zero_fill(hbm2 + op.o, (size_t)op.n0); break;
        default: break;
      }
    }
  }
}

static void phase(int p, Ctx c, const beat_t* hbm0, const beat_t* hbm1, beat_t* hbm2, const beat_t* hbm3,
                  const beat_t* hbm4, const beat_t* hbm5, beat_t* hbm6, int skip_mask) {
#pragma HLS DATAFLOW
  hls::stream<int, 8> tok("tok");
  attn_side(p, c, hbm4, hbm5, hbm6, tok, skip_mask);
  gemm_side(p, c, hbm0, hbm1, hbm2, hbm3, tok, skip_mask);
}

extern "C" void vjepa2(const beat_t* hbm0, const beat_t* hbm1, beat_t* hbm2, const beat_t* hbm3,
                       const beat_t* hbm4, const beat_t* hbm5, beat_t* hbm6, uint64_t w_addr,
                       uint64_t in_addr, uint64_t out_addr, uint64_t scr_addr, int enc_layers, int pred_layers,
                       int skip_mask) {
#pragma HLS INTERFACE m_axi port=hbm0 bundle=gmem0 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=hbm1 bundle=gmem1 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=hbm2 bundle=gmem2 offset=slave depth=1 max_write_burst_length=64 num_write_outstanding=32
#pragma HLS INTERFACE m_axi port=hbm3 bundle=gmem3 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=hbm4 bundle=gmem4 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=hbm5 bundle=gmem5 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=hbm6 bundle=gmem6 offset=slave depth=1 max_write_burst_length=64 num_write_outstanding=32
#pragma HLS INTERFACE s_axilite port=hbm0 bundle=control
#pragma HLS INTERFACE s_axilite port=hbm1 bundle=control
#pragma HLS INTERFACE s_axilite port=hbm2 bundle=control
#pragma HLS INTERFACE s_axilite port=hbm3 bundle=control
#pragma HLS INTERFACE s_axilite port=hbm4 bundle=control
#pragma HLS INTERFACE s_axilite port=hbm5 bundle=control
#pragma HLS INTERFACE s_axilite port=hbm6 bundle=control
#pragma HLS INTERFACE s_axilite port=w_addr bundle=control
#pragma HLS INTERFACE s_axilite port=in_addr bundle=control
#pragma HLS INTERFACE s_axilite port=out_addr bundle=control
#pragma HLS INTERFACE s_axilite port=scr_addr bundle=control
#pragma HLS INTERFACE s_axilite port=enc_layers bundle=control
#pragma HLS INTERFACE s_axilite port=pred_layers bundle=control
#pragma HLS INTERFACE s_axilite port=skip_mask bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
  Ctx c;
  c.W = w_addr / 64; c.IN = in_addr / 64; c.OUT = out_addr / 64; c.S = scr_addr / 64;
  const beat_t hdr = hbm1[c.IN];
  c.T = (int)(uint32_t)hdr.range(31, 0);
  c.nc = (int)(uint32_t)hdr.range(32 * 3 + 31, 32 * 3);
  c.nt = (int)(uint32_t)hdr.range(32 * 4 + 31, 32 * 4);
  c.E = enc_layers; c.P = pred_layers;
  c.ct = 32 * ((skip_mask >> 8) & 255);
  for (int p = 0; p < enc_layers + pred_layers + 1; ++p)
    phase(p, c, hbm0, hbm1, hbm2, hbm3, hbm4, hbm5, hbm6, skip_mask);
}
