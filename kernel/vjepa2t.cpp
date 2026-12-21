// V-JEPA 2 ViT-L (encoder + predictor) on three unified tiles.
//
// The model runs as one sequential list of operations. Each operation is a dataflow region
// of three tile processes (tile_op<0..2>), one per SLR, each with its own four AXI masters
// and its own matrix unit (tile.h); the region ends when all three are done, which is the
// barrier between dependent operations. Work split per operation:
//   GEMM       output column tiles (N / 32 split 11 / 11 / 10 etc.); the fused q/k/v
//              projection gives tile k segment k (q, k, v)
//   attention  heads (16 -> 6 / 5 / 5, 12 -> 4 / 4 / 4), all queries
//   LayerNorm  rows, in multiples of 8 (one pass: the statistics come from the residual GEMMs'
//              epilogues, each tile's partial sums of its columns in HBM; spec_model --split3)
//   small ops  (positions, patch gather, mask rows, zero padding) tile 0
// Ports of tile k: gmem(4k) A / q-k-v / LN input reads, gmem(4k+1) weights and LN gamma/beta,
// gmem(4k+2) residual / positions reads, gmem(4k+3) writes. Every pointer register is 0
// (buffer locations come in as byte addresses), as in vjepa2.cpp.
#ifndef GEMM_TM
#define GEMM_TM 2
#endif
// Target configuration: no packed 8-bit attention; attention hardware in
// tile 2 only (TILE_ATT_MASK bit k: tile k has attention; SLR2 holds the full 2 x 32 tile), tiles
// 0 and 1 GEMM-only with fabric FP32 vector units (TILE_FAB_MASK).
#ifndef TILE_P8
#define TILE_P8 0
#endif
#ifdef TILE1_ATT
#define TILE_ATT_MASK (TILE1_ATT ? 7 : 5)
#endif
#ifndef TILE_ATT_MASK
#define TILE_ATT_MASK 4
#endif
#ifndef TILE_FAB_MASK
#define TILE_FAB_MASK 3
#endif
// TILE_GEM_MASK bit k: tile k has GEMM hardware (column tiles split over these tiles; their
// epilogues hold the LayerNorm statistics, spec_model --split<number of GEMM tiles>)
#ifndef TILE_GEM_MASK
#define TILE_GEM_MASK 7
#endif
// TILE_FABE_MASK bit k: fabric FP32 in tile k's GEMM epilogue (default: as TILE_FAB_MASK, which
// then covers the matrix unit only). TILE_LN_MASK bit k: tile k has a LayerNorm unit (~88k LUT
// each with fabric FP32); LayerNorm rows are split over these tiles.
#ifndef TILE_FABE_MASK
#define TILE_FABE_MASK TILE_FAB_MASK
#endif
#ifndef TILE_LN_MASK
#define TILE_LN_MASK 7
#endif
// TILE_FABL_MASK bit k: fabric FP32 in tile k's LayerNorm unit (default: as TILE_FAB_MASK)
#ifndef TILE_FABL_MASK
#define TILE_FABL_MASK TILE_FAB_MASK
#endif
#include "tile.h"
#include "units.h"
#include "weight_offsets.h"

// attention heads split over the tiles with attention hardware (TILE_ATT_MASK)
static const int NATT = ((TILE_ATT_MASK >> 0) & 1) + ((TILE_ATT_MASK >> 1) & 1) + ((TILE_ATT_MASK >> 2) & 1);
static const int NGEM = ((TILE_GEM_MASK >> 0) & 1) + ((TILE_GEM_MASK >> 1) & 1) + ((TILE_GEM_MASK >> 2) & 1);
static const int NLN = ((TILE_LN_MASK >> 0) & 1) + ((TILE_LN_MASK >> 1) & 1) + ((TILE_LN_MASK >> 2) & 1);
// TILE_FAB_MASK bit k: tile k's vector units (epilogue, LayerNorm, softmax scale, output) use fabric
// FP32 operators (no DSPs)

static const int R = 8192;                     // rows_alloc of every blocked scratch tensor
// scratch layout (beats from the scratch base), as vjepa2.cpp
static const size_t S_X32 = 0;                                 // FP32 residual [R, <=1024]
static const size_t S_H16 = S_X32 + 2 * 32 * (size_t)R;        // FP16 LayerNorm out [R, <=1024]
static const size_t S_QKV = S_H16 + 32 * (size_t)R;            // FP16 qkv [R, <=3072]
static const size_t S_A16 = S_QKV + 96 * (size_t)R;            // FP16 attention out [R, <=1024]
static const size_t S_F16 = S_A16 + 32 * (size_t)R;            // FP16 MLP hidden [R, <=4096]
static const size_t S_P32 = S_F16 + 128 * (size_t)R;           // FP32 patch vectors [R, 1536]
static const size_t S_FEAT = S_P32 + 2 * 48 * (size_t)R;       // FP16 encoder features [R, 1024]
static const size_t S_POS = S_FEAT + 32 * (size_t)R;           // int32 token positions [R]
static const size_t S_STAT = S_POS + R / 16;                   // row statistics, 3 x [R] x (s1, s2)

enum Kind { K_POS, K_PATCH, K_GEMM, K_ATTN, K_LN, K_FILL, K_ZERO, K_NONE };

struct Op {
  int kind;
  size_t a, w, r, o, o2;          // beat addresses for the read, weight, second-read, write ports
  gemm::Params g;
  tile::AParams at;
  units::LnParams ln;
  int n0, n1;                     // small-op sizes
  int rsplit;                     // GEMM: split rows (not column tiles) over the GEMM tiles
};

struct Ctx {
  size_t W, IN, OUT, S;
  int T, nc, nt, E, P;
  int cmE, cmP, cmC;                 // minimum chunk rows (encoder / predictor), chunk count
};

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
  g.a_cap = tile::A_CAP;
  return g;
}

static gemm::Params gp_qkv(int rows, int d, int hd, const uint32_t* L) {
  gemm::Params g = gp(rows, d, 3 * d, EPI_ROPE_F16, L[wofs::L_Q_W], L[wofs::L_Q_B], 0, d, hd);
  g.wseg[1] = L[wofs::L_K_W]; g.bseg[1] = L[wofs::L_K_B];
  g.wseg[2] = L[wofs::L_V_W]; g.bseg[2] = L[wofs::L_V_B];
  g.seg_tiles = d / 32;
  g.seg_n[0] = g.seg_n[1] = g.seg_n[2] = d / 32;
  g.oseg[0] = 0; g.oseg[1] = d / 32; g.oseg[2] = 2 * (d / 32);
  return g;
}

static units::LnParams lp(int rows, int d, uint32_t gamma, uint32_t beta, int write32 = 0) {
  units::LnParams l;
  l.rows = rows; l.d = d; l.in_ra = R; l.out_ra = R; l.write32 = write32; l.beta_off = beta - gamma;
  l.stats = 1; l.stat_r0 = 0;
  return l;
}

static Op op_none() {
  Op op;
  op.kind = K_NONE;
  op.a = op.w = op.r = op.o = op.o2 = 0;
  op.n0 = op.n1 = 0;
  op.rsplit = 0;
  op.g = gp(0, 32, 96, EPI_F16, 0, 0);
  op.at.n = 0; op.at.q0 = 0; op.at.nq = 0; op.at.d = 32; op.at.hd = 32; op.at.p8 = 0;
  op.at.rows_alloc = R; op.at.out_rows_alloc = R; op.at.h0 = 0; op.at.h1 = 0;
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

// operation s of a layer: 0 LN1, 1 q/k/v, 2 attention, 3 proj + residual, 4 LN2, 5 fc1 (GELU),
// 6 fc2 + residual
static Op op_layer(const Lay& y, int s, const Ctx& c) {
  Op op = op_none();
  const uint32_t* L = y.L;
  const size_t S = c.S, W = c.W;
  const size_t x = S + S_X32 + 2 * (size_t)y.q0;
  switch (s) {
    case 0: op.kind = K_LN; op.a = S + S_X32; op.w = W + L[wofs::L_LN1_W]; op.o = S + S_H16;
            op.ln = lp(y.n, y.d, L[wofs::L_LN1_W], L[wofs::L_LN1_B]); break;
    case 1: op.kind = K_GEMM; op.a = S + S_H16; op.w = W; op.r = S + S_POS; op.o = S + S_QKV;
            op.g = gp_qkv(y.n, y.d, y.hd, L); break;
    case 2: op.kind = K_ATTN; op.a = S + S_QKV; op.o = S + S_A16;
            op.at.n = y.n; op.at.q0 = y.q0; op.at.nq = y.nq; op.at.d = y.d; op.at.hd = y.hd; op.at.p8 = (tile::P8 || tile::PM) ? (y.pred && y.hd == 32 && y.n % 64 == 0) : 0;
            op.at.h0 = 0; op.at.h1 = y.d / y.hd; break;
    case 3: op.kind = K_GEMM; op.a = S + S_A16; op.w = W; op.r = x; op.o = x;
            op.g = gp(y.nq, y.d, y.d, EPI_RESID, L[wofs::L_PROJ_W], L[wofs::L_PROJ_B]); op.g.stat_r0 = y.q0; break;
    case 4: op.kind = K_LN; op.a = x; op.w = W + L[wofs::L_LN2_W]; op.o = S + S_H16;
            op.ln = lp(y.nq, y.d, L[wofs::L_LN2_W], L[wofs::L_LN2_B]); op.ln.stat_r0 = y.q0; break;
    case 5: op.kind = K_GEMM; op.a = S + S_H16; op.w = W; op.o = S + S_F16;
            op.g = gp(y.nq, y.d, y.mlp, EPI_GELU_F16, L[wofs::L_FC1_W], L[wofs::L_FC1_B]); break;
    default: op.kind = K_GEMM; op.a = S + S_F16; op.w = W; op.r = x; op.o = x;
            op.g = gp(y.nq, y.mlp, y.d, EPI_RESID, L[wofs::L_FC2_W], L[wofs::L_FC2_B]); op.g.stat_r0 = y.q0; break;
  }
  return op;
}

// encoder final LayerNorm (FP16 features + FP32 output rows), predictor embedding, mask rows
static Op op_mid(int j, const Ctx& c) {
  Op op = op_none();
  if (j == 0) {
    op.kind = K_LN; op.a = c.S + S_X32; op.w = c.W + wofs::ENC_LN_W; op.o = c.S + S_FEAT; op.o2 = c.OUT;
    op.ln = lp(c.nc, 1024, wofs::ENC_LN_W, wofs::ENC_LN_B, 1);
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
    op.ln = lp(nt, 384, wofs::PRED_LN_W, wofs::PRED_LN_B);
    op.ln.stat_r0 = nc;
  }
  if (j == 1) {   // predictions: FP32 row-major at output byte 8388608
    op.kind = K_GEMM; op.a = c.S + S_H16; op.w = c.W; op.o = c.OUT + 8388608 / 64;
    op.g = gp(nt, 384, 1024, EPI_F32_ROWMAJOR, wofs::PROJ_W, wofs::PROJ_B, 0, 0, 0, 1024);
  }
  if (j == 2) { op.kind = K_ZERO; op.o = c.OUT + (size_t)nc * 64; op.n0 = (2048 - nc) * 64; }
  if (j == 3) { op.kind = K_ZERO; op.o = c.OUT + 8388608 / 64 + (size_t)nt * 64; op.n0 = (6144 - nt) * 64; }
  return op;
}

// ---------------------------------------------------------------- schedule
// TILE_CHUNKS = C > 0: attention / GEMM overlap. After LN1 and q/k/v (all rows), the layer's
// query rows run in C chunks (64-row multiples) through two kinds of steps, c = 0 .. C + 1:
//   S1(c): attention(c) | fc1(c - 2), fc2(c - 2), proj(c - 1)     (tile 1 | tiles 0 and 2)
//   S2(c): LN2(c - 1)
// Every op after attention is row-local, so this is exact. The chunk GEMMs split rows (one tile
// computes all columns of its rows: fc2 then needs only its own fc1 rows), so their statistics
// are whole-row sums (spec_model --rowsplit). A step has four op slots (K_NONE when unused);
// each tile runs the slots in order and skips ops it has no hardware for.
#ifndef TILE_CHUNKS
#define TILE_CHUNKS 0
#endif
static const int NCH = TILE_CHUNKS;
#if TILE_CHUNKS > 0
static_assert(NGEM <= 2, "row-split chunk GEMMs zero one other statistics region");
#endif
static const int SL = NCH > 0 ? 2 * NCH + 6 : 7;     // steps per layer

// Chunk size: nq / C rounded up to 64 rows, but at least cmE / cmP rows; a layer that would get
// fewer than cmC chunks runs as one. Every chunk GEMM streams the layer's whole weight matrix
// again (weight-bound below about 128 rows), and a chunk's MLP runs two steps after its attention,
// so only (C - 2) / C of it can overlap: 2 chunks hide no MLP work. U55C (C = 4): small encoder
// 4 x 128 rows +61%, 1 chunk best; large encoder 4 x 512 -16%, 2 x 1024 hides almost nothing.
// skip_mask bits 16-19 / 20-23 = v > 0 override cmE / cmP with 64 << (v - 1) (8 or more: one
// chunk) and bits 24-27 = v > 0 override cmC with v, for hardware sweeps.
#ifndef TILE_CHMIN_E
#define TILE_CHMIN_E 256
#endif
#ifndef TILE_CHMIN_P
#define TILE_CHMIN_P 512
#endif
#ifndef TILE_CHMIN_CNT
#define TILE_CHMIN_CNT 3
#endif
static int chmin(int skip_mask, int sh, int dflt) {
  const int v = (skip_mask >> sh) & 15;
  return v == 0 ? dflt : v >= 8 ? 8192 : 64 << (v - 1);
}

static void chunk_rows(const Lay& y, int c, int& c0, int& cn, const Ctx& cx) {
  const int per0 = ((y.nq + NCH - 1) / NCH + 63) / 64 * 64;
  const int mn = y.pred ? cx.cmP : cx.cmE;
  int per = per0 > mn ? per0 : mn;
  if (y.nq <= (cx.cmC - 1) * per) per = (y.nq + 63) / 64 * 64;     // fewer than cmC chunks: one
  c0 = c * per;
  cn = y.nq - c0 < per ? (y.nq - c0 > 0 ? y.nq - c0 : 0) : per;
}

// op s (0 LN1 .. 6 fc2) of the layer; chunk c >= 0 (s >= 2): only query rows [c0, c0 + cn) of
// chunk c (relative to q0, like the attention output rows)
static Op op_chunk(const Lay& y, int s, int c, const Ctx& cx) {
  int c0 = 0, cn = 0;
  if (c >= 0) {
    chunk_rows(y, c, c0, cn, cx);
    if (cn == 0) return op_none();
  }
  Op op = op_layer(y, s, cx);
  if (c < 0) return op;
  switch (s) {
    case 2: op.at.q0 = y.q0 + c0; op.at.nq = cn; op.o += c0; break;
    case 4: op.ln.rows = cn; op.a += 2 * c0; op.o += c0; op.ln.stat_r0 = y.q0 + c0; break;
    case 5: op.g.rows = cn; op.a += c0; op.o += c0; op.rsplit = 1; break;
    default: op.g.rows = cn; op.a += c0; op.r += 2 * c0; op.o += 2 * c0; op.g.stat_r0 = y.q0 + c0; op.rsplit = 1; break;
  }
  return op;
}

static int n_steps(const Ctx& c) { return 3 + SL * c.E + 3 + SL * c.P + 4; }

// op slot i (0 .. 3) of schedule step j. Chunk steps of a layer (ls >= 2, u = ls - 2, c = u / 2):
//   u even: slot 0 attention(c), 1 fc1(c - 2), 2 fc2(c - 2), 3 proj(c - 1);  u odd: slot 0 LN2(c - 1)
// Slot 0 is the only one that is not a GEMM. One instance of each op generator: the caller loops
// over the slots.
static Op slot_op(int j, int i, const Ctx& c) {
#pragma HLS INLINE off
  int ph, k = j;                     // phase: 0 pre, 1 encoder, 2 mid, 3 predictor, 4 out
  if (k < 3) ph = 0;
  else if ((k -= 3) < SL * c.E) ph = 1;
  else if ((k -= SL * c.E) < 3) ph = 2;
  else if ((k -= 3) < SL * c.P) ph = 3;
  else { k -= SL * c.P; ph = 4; }
  if (ph == 0) return i == 0 ? op_pre(k, c) : op_none();
  if (ph == 2) return i == 0 ? op_mid(k, c) : op_none();
  if (ph == 4) return i == 0 && k < 4 ? op_out(k, c) : op_none();
  const int l = k / SL, ls = k % SL;
  int s, ch = -1;
  if (NCH == 0 || ls < 2) {
    if (i != 0) return op_none();
    s = ls;
  } else {
    const int u = ls - 2, cc = u / 2;
    if ((u & 1) == 0) { s = i == 0 ? 2 : i == 1 ? 5 : i == 2 ? 6 : 3; ch = i == 0 ? cc : i == 3 ? cc - 1 : cc - 2; }
    else { if (i != 0) return op_none(); s = 4; ch = cc - 1; }
    if (ch < 0 || ch >= NCH) return op_none();
  }
  return op_chunk(lay_of(ph == 3, l, c), s, ch, c);
}

static void decode_step(int j, const Ctx& c, Op o[4]) {
  for (int i = 0; i < 4; ++i) {
#pragma HLS PIPELINE off
    o[i] = slot_op(j, i, c);
  }
}

static int op_class(int kind) {
  return kind == K_GEMM ? 0 : kind == K_ATTN ? 1 : kind == K_LN ? 2 : 3;
}

// rows of a LayerNorm for LayerNorm tile k (of NLN): whole 8-row statistics beats
static void split8(int n, int k, int& first, int& count) {
#pragma HLS INLINE
  const int per = (n + 8 * NLN - 1) / (8 * NLN) * 8;
  first = k * per;
  count = n - first < per ? (n - first > 0 ? n - first : 0) : per;
}

// share k of n items split 3 ways (the first n % 3 shares one larger): [first, first + count)
static void split3(int n, int k, int& first, int& count) {
#pragma HLS INLINE
  const int base = n / 3, ex = n % 3;
  first = k * base + (k < ex ? k : ex);
  count = base + (k < ex ? 1 : 0);
}

// GEMM slice of GEMM tile kg (of NGEM): an even share of all output column tiles (the first NT %
// NGEM shares one larger), across the up to three segments (the fused q / k / v projection);
// roff: offset of the tile's residual (EPI_RESID reads tile-relative)
static gemm::Params gslice(const gemm::Params& g, int kg, size_t& roff) {
#pragma HLS INLINE
  gemm::Params s = g;
  const int nseg = g.mode == EPI_ROPE_F16 ? 3 : 1;
  const int T = nseg * g.seg_tiles;
  const int base = T / NGEM, ex = T % NGEM;
  const int t0 = kg * base + (kg < ex ? kg : ex), t1 = t0 + base + (kg < ex ? 1 : 0);
  int ns = 0, cum = 0;
  for (int q = 0; q < 3; ++q) {
    const int lo = t0 > cum ? t0 : cum, hi = t1 < cum + g.seg_tiles ? t1 : cum + g.seg_tiles;
    if (q < nseg && hi > lo) {
      const int off = lo - cum;
      s.wseg[ns] = g.wseg[q] + (uint32_t)(off * 32 * (g.K / 16));
      s.bseg[ns] = g.bseg[q] + (uint32_t)(2 * off);
      s.oseg[ns] = g.oseg[q] + off;
      s.seg_n[ns] = hi - lo;
      ++ns;
    }
    cum += g.seg_tiles;
  }
  for (int q = ns; q < 3; ++q) { s.wseg[q] = s.wseg[0]; s.bseg[q] = s.bseg[0]; s.oseg[q] = s.oseg[0]; s.seg_n[q] = 1; }
  s.N = 32 * (t1 - t0);
  s.seg_tiles = t1 - t0;
  roff = g.mode == EPI_RESID ? 2 * (size_t)t0 * g.out_rows_alloc : 0;
  return s;
}

template <int K>
static void tile_op(Op op, const beat_t* ga, const beat_t* gw, const beat_t* gr, beat_t* go, size_t st, int skip_mask) {
  if ((skip_mask >> op_class(op.kind)) & 1) return;
  switch (op.kind) {
    case K_GEMM: {
      if (((TILE_GEM_MASK >> K) & 1) == 0) break;
      const int kg = (K > 0 ? (TILE_GEM_MASK & 1) : 0) + (K > 1 ? ((TILE_GEM_MASK >> 1) & 1) : 0);
      tile::Params pp;
      size_t roff = 0, aoff = 0, ooff = 0;
      pp.op = tile::OP_GEMM;
      pp.a = op.at;
      pp.sto = 1;
      pp.zoff = 0;
      if (op.rsplit) {
        // row split (chunked overlap): GEMM tile kg computes all columns of rows [r0, r0 + nr)
        // (16-row multiples); its statistics are whole-row sums, and it zeroes the other GEMM
        // tile's partial sums of these rows (NGEM <= 2)
        const int per = (op.g.rows + 16 * NGEM - 1) / (16 * NGEM) * 16;
        const int r0 = kg * per, nr = op.g.rows - r0 < per ? (op.g.rows - r0 > 0 ? op.g.rows - r0 : 0) : per;
        if (nr == 0) break;
        constexpr int om = TILE_GEM_MASK & ~(1 << K);
        constexpr int zk = (om & 1) ? 0 : (om & 2) ? 1 : 2;
        pp.g = op.g;
        pp.g.rows = nr;
        pp.g.stat_r0 = op.g.stat_r0 + r0;
        aoff = r0;
        roff = 2 * (size_t)r0;
        ooff = (op.g.mode == EPI_RESID || op.g.mode == EPI_F32_BLK) ? 2 * (size_t)r0 : (size_t)r0;
        pp.zoff = NGEM == 2 ? (zk - K) * tile::R_STAT : 0;
      } else {
        pp.g = gslice(op.g, kg, roff);
      }
      tile::run<K, ((TILE_ATT_MASK >> K) & 1) != 0, ((TILE_FAB_MASK >> K) & 1) != 0, ((TILE_GEM_MASK >> K) & 1) != 0, ((TILE_FABE_MASK >> K) & 1) != 0>(
          ga + op.a + aoff, gw + op.w, gr + op.r + roff, go + op.o + ooff, go + st + (size_t)K * tile::R_STAT, pp);
      break;
    }
    case K_ATTN: {
      tile::Params pp;
      pp.op = tile::OP_ATTN;
      pp.g = op.g;
      pp.a = op.at;
      if (((TILE_ATT_MASK >> K) & 1) == 0) break;
      // heads over the attention tiles (in tile order) by speed: a head costs a step length per step
      // (hd 32: TILE_HB1_STEP on attention-only tiles, TILE_HB1_STEP_AG on attention + GEMM tiles;
      // hd 64: 128 on both), heads go greedily to the tile that would finish it first
      const int H = op.at.d / op.at.hd;
      int cnt[3] = {0, 0, 0};
      for (int h = 0; h < H; ++h) {
        int best = -1, bt = 0;
        for (int k2 = 0; k2 < 3; ++k2) {
          if (((TILE_ATT_MASK >> k2) & 1) == 0) continue;
          const int L = op.at.hd == 32 ? ((((TILE_GEM_MASK >> k2) & 1) != 0) ? TILE_HB1_STEP_AG : TILE_HB1_STEP) : 128;
          const int tt = (cnt[k2] + 1) * L;
          if (best < 0 || tt < bt) { best = k2; bt = tt; }
        }
        ++cnt[best];
      }
      const int h0 = (K > 0 ? cnt[0] : 0) + (K > 1 ? cnt[1] : 0), nh = cnt[K];
      if (nh == 0) break;
      pp.a.h0 = h0;
      pp.a.h1 = h0 + nh;
      pp.sto = 0;
      tile::run<K, ((TILE_ATT_MASK >> K) & 1) != 0, ((TILE_FAB_MASK >> K) & 1) != 0, ((TILE_GEM_MASK >> K) & 1) != 0, ((TILE_FABE_MASK >> K) & 1) != 0>(
          ga + op.a, gw, gr, go + op.o, go, pp);
      break;
    }
    case K_LN: {
      if (((TILE_LN_MASK >> K) & 1) == 0) break;
      const int kl = (K > 0 ? (TILE_LN_MASK & 1) : 0) + (K > 1 ? ((TILE_LN_MASK >> 1) & 1) : 0);
      units::LnParams l = op.ln;
      int r0, nr;
      split8(l.rows, kl, r0, nr);
      l.rows = nr;
      l.stat_r0 = op.ln.stat_r0 + r0;
      if (nr > 0)
        tile::layernorm<K, ((TILE_FABL_MASK >> K) & 1) != 0, TILE_GEM_MASK>(ga + op.a + 2 * (size_t)r0, gw + op.w, go + op.o + r0, go + op.o2 + (size_t)r0 * (l.d / 16),
                           gr + st, l);
      break;
    }
    case K_PATCH: if (K == 0) units::patch_gather(ga + op.a, gr + op.r, go + op.o, op.n0, R); break;
    case K_POS: if (K == 0) units::build_pos(ga + op.a, ga + op.r, go + op.o, op.n0, op.n1); break;
    case K_FILL:
      if (K == 0) {
        units::fill_rows(gr + op.r, go + op.o, op.n0, op.n1, 384, R);
        tile::fill_stats<TILE_GEM_MASK>(gr + op.r, go + st, op.n0, op.n1);
      }
      break;
    case K_ZERO: if (K == 0) units::zero_fill(go + op.o, (size_t)op.n0); break;
    default: break;
  }
}

// the step's four op slots in order, through one tile_op instance
template <int K>
static void tile_seq(Op p0, Op p1, Op p2, Op p3, const beat_t* ga, const beat_t* gw, const beat_t* gr, beat_t* go,
                     size_t st, int skip_mask) {
  constexpr int NS = ((TILE_GEM_MASK >> K) & 1) ? 4 : 1;   // slots 1 .. 3 are GEMMs
  for (int i = 0; i < NS; ++i) {
    const Op op = i == 0 ? p0 : i == 1 ? p1 : i == 2 ? p2 : p3;
    if (op.kind != K_NONE) tile_op<K>(op, ga, gw, gr, go, st, skip_mask);
  }
}

static void step(Op p0, Op p1, Op p2, Op p3, const beat_t* a0, const beat_t* w0, const beat_t* r0, beat_t* o0,
                 const beat_t* a1, const beat_t* w1, const beat_t* r1, beat_t* o1, const beat_t* a2,
                 const beat_t* w2, const beat_t* r2, beat_t* o2, size_t st, int skip_mask) {
#pragma HLS DATAFLOW
  tile_seq<0>(p0, p1, p2, p3, a0, w0, r0, o0, st, skip_mask);
  tile_seq<1>(p0, p1, p2, p3, a1, w1, r1, o1, st, skip_mask);
  tile_seq<2>(p0, p1, p2, p3, a2, w2, r2, o2, st, skip_mask);
}

extern "C" void vjepa2t(const beat_t* a0, const beat_t* w0, const beat_t* r0, beat_t* o0,
                        const beat_t* a1, const beat_t* w1, const beat_t* r1, beat_t* o1,
                        const beat_t* a2, const beat_t* w2, const beat_t* r2, beat_t* o2,
                        uint64_t w_addr, uint64_t in_addr, uint64_t out_addr, uint64_t scr_addr, int enc_layers,
                        int pred_layers, int skip_mask) {
#pragma HLS INTERFACE m_axi port=a0 bundle=gmem0 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=w0 bundle=gmem1 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=r0 bundle=gmem2 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=o0 bundle=gmem3 offset=slave depth=1 max_write_burst_length=64 num_write_outstanding=32
#pragma HLS INTERFACE m_axi port=a1 bundle=gmem4 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=w1 bundle=gmem5 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=r1 bundle=gmem6 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=o1 bundle=gmem7 offset=slave depth=1 max_write_burst_length=64 num_write_outstanding=32
#pragma HLS INTERFACE m_axi port=a2 bundle=gmem8 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=w2 bundle=gmem9 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=r2 bundle=gmem10 offset=slave depth=1 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=o2 bundle=gmem11 offset=slave depth=1 max_write_burst_length=64 num_write_outstanding=32
#pragma HLS INTERFACE s_axilite port=a0 bundle=control
#pragma HLS INTERFACE s_axilite port=w0 bundle=control
#pragma HLS INTERFACE s_axilite port=r0 bundle=control
#pragma HLS INTERFACE s_axilite port=o0 bundle=control
#pragma HLS INTERFACE s_axilite port=a1 bundle=control
#pragma HLS INTERFACE s_axilite port=w1 bundle=control
#pragma HLS INTERFACE s_axilite port=r1 bundle=control
#pragma HLS INTERFACE s_axilite port=o1 bundle=control
#pragma HLS INTERFACE s_axilite port=a2 bundle=control
#pragma HLS INTERFACE s_axilite port=w2 bundle=control
#pragma HLS INTERFACE s_axilite port=r2 bundle=control
#pragma HLS INTERFACE s_axilite port=o2 bundle=control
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
  const beat_t hdr = a0[c.IN];
  c.T = (int)(uint32_t)hdr.range(31, 0);
  c.nc = (int)(uint32_t)hdr.range(32 * 3 + 31, 32 * 3);
  c.nt = (int)(uint32_t)hdr.range(32 * 4 + 31, 32 * 4);
  c.E = enc_layers; c.P = pred_layers;
  c.cmE = chmin(skip_mask, 16, TILE_CHMIN_E); c.cmP = chmin(skip_mask, 20, TILE_CHMIN_P);
  c.cmC = (skip_mask >> 24) & 15 ? (skip_mask >> 24) & 15 : TILE_CHMIN_CNT;
  const int nst = n_steps(c);
  for (int j = 0; j < nst; ++j) {
    Op o[4];
#pragma HLS ARRAY_PARTITION variable=o complete
    decode_step(j, c, o);
    step(o[0], o[1], o[2], o[3], a0, w0, r0, o0, a1, w1, r1, o1, a2, w2, r2, o2, c.S + S_STAT, skip_mask);
  }
}
