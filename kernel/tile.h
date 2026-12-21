// Unified tile (v11): one TTM x TC matrix unit for both the linear layers and attention.
//
// HLS shares hardware only within one loop, so every matrix-unit pass, a GEMM column tile or
// an attention step, runs through the same pipelined loop in mu_step(), which has a single
// call site in the tile core's job loop (a non-inlined mu_step shared through ALLOCATION
// crashed HLS 2025.2 in 'eliminate dead arguments').
//
// GEMM: drop-in for gemm::compute (the same stream protocol and numerics: the weight stream of
//   gemm::w_reader, the A stream of gemm::a_fetch, per-row results to gemm::epi_math), so the
//   rest of the GEMM pipeline is reused unchanged and the result is bit-identical.
// Attention: tile_attn.h (flash attention, fused online softmax with an integer running max,
//   packed p8 for hd 32), bit-exact vs spec_ops.h attention_flash<M>.
//
// Accumulators: acc[i][c][bank][idx], two banks per PE (address a -> bank a & 1, index a >> 1);
// the p8 PV mapping updates two accumulators of a PE per cycle, one in each bank.
//   GEMM:      a = mg (row group of the A super-tile), mg < MS_MAX / TTM
//   QK:        a = SACC0 + mg
//   PV 16-bit: a = OACC0 + ct * TQG + mg;   PV p8: a = OACC0 + 2 mg' + q
#pragma once
#ifndef GEMM_TM
#define GEMM_TM 2
#endif
#include "attention.h"
#include "gemm.h"
#include "units.h"
#include <cassert>

namespace tile {
using namespace attn;

static_assert(TM == 2, "the tile matrix unit has two rows (GEMM_TM = 2)");
static const int TTM = TM;             // matrix-unit rows
static const int TC = TN;              // matrix-unit columns (32)
static const int QB = 64;              // queries per attention block
static const int TQG = QB / TTM;       // row groups per query block
// W-side entries per column bank. GEMM: two ping-pong halves of KB_MAX. Attention: K blocks
// (n / 32 x HB) at WK0, V^T blocks at WV0; the predictor's large case has n = 8192 keys
// (256 entries each for K and V at hd 32), so attention needs 4 x KB_MAX (with 2 x KB_MAX,
// the U55C board run of the large case returned wrong predictions: K overran V, V the bank).
static const int WD = 4 * KB_MAX;
static const int WK0 = 0, WV0 = 2 * KB_MAX;
static const int AD = A_BEATS / TTM;   // A-side entries per row bank
static const int AQ0 = 0, AV0 = 64;    // attention: Q rows, p8 V^T
static const int ACCD = MS_MAX / TTM;  // accumulators per PE
// TILE_P8 = 0 attention at hd 32 (HB 1): iterations per step (2 x TQG used, the rest idle), > the
// softmax state's read-to-write span in the matrix-unit loop (see mu_step, MS)
#ifndef TILE_HB1_STEP
#define TILE_HB1_STEP 96
#endif
#ifndef TILE_HB1_STEP_AG
#define TILE_HB1_STEP_AG 96
#endif
// GEMM W refill register tree: WTREE_G column-group registers, WTREE_LAT extra iterations
static const int WTREE_G = 4, WTREE_LAT = 2;
// TILE_P8 = 0: column-skewed (systolic) A distribution. The 32 PE columns form SKG groups of SKC;
// group g computes iteration t - g from a register chain (A operand and the PE control), so each A
// register drives SKC columns' DSPs instead of all 32 (a lane register reached the DSPs of every
// column across the SLR: 6.7 ns of route at 0 logic levels in the X6 proxy), and the copies hold
// different iterations, so synthesis cannot merge them. Group g swaps in its next W block g
// cycles late (the refill writes column c no earlier than c cycles into a block, so a swap
// never misses it); GEMM rows are de-skewed before the output; the loop runs SKG - 1 extra
// iterations to drain the chain.
#ifndef TILE_SKG
#define TILE_SKG 4
#endif
static const int SKG = TILE_SKG, SKC = 32 / TILE_SKG;
struct SkCtl {
  beat_t av[TM];
  int ea[TM], shv[TM];
  bool rv[TM];
  int gkb, a1, sa;
  bool first, resc, act, swp, wres, sw;
  // TILE_P8M: the A operand of columns 16-31 (packed P.V: the second 32-key P half), P.V flag
  beat_t av2[TM];
  int ea2[TM];
  bool pvf;
};
static const int AH = AD / 2;          // GEMM: two A super-tile halves (load s + 1 during s)
static const int A_CAP = AH * TTM;     // super-tile capacity in beats (gemm::Params a_cap)
static const int SACC0 = 0, OACC0 = 64;
// TILE_P8 = 0: no packed 8-bit attention (the predictor's attention runs in 16-bit): one
// accumulator adder per PE, a 32-lane softmax, no packed operands (a smaller tile)
#ifndef TILE_P8
#define TILE_P8 1
#endif
static const bool P8 = TILE_P8 != 0;
// TILE_P8M (x8, needs TILE_P8 = 0): packed 8-bit predictor attention (hd 32) on the attention
// tiles, inside the stall-free all-steps loop. One step covers 64 keys in the same 2 x TQG
// iterations: QK packs keys (c, c + 32) into column c (two scores per PE), P.V packs V^T dims
// (2c', 2c' + 1) and splits the two 32-key P halves over columns c' and c' + 16 (one
// accumulator per field: acc1 / acc1b); the output adds the two halves. The DSP W operand is
// pre-formed per lane (27 bits: y16 sign-extended, or y2' 2^19 + y1) when a column is refilled.
// Numerics: spec_ops.h attention_p8m.
#ifndef TILE_P8M
#define TILE_P8M 0
#endif
#ifndef TILE_SM_DSP
#define TILE_SM_DSP 0
#endif
// TILE_ACC_DSP (attention tiles, stall-free loop): the matrix-unit accumulator adds on DSPs
// (fulldsp, 2 DSP each) instead of fabric (~340 LUT each): 1 = the packed second field's acc1b
// adds (64), 2 = also acc1's (64 more). Same IEEE adds, same latency 8: results are unchanged.
#ifndef TILE_ACC_DSP
#define TILE_ACC_DSP 0
#endif
// TILE_RB_UNCOND: the W-refill stage B registers (rb_j / rb_d / rb_e, 512 bits per column group) load
// every cycle; stage C uses them only when rb_v marks a hit, so results are unchanged. Their clock
// enable is then the pipeline's own stage enable, not (enable & hit): the x8h F2 build's worst
// paths were these 512-fanout (enable & hit) nets.
#ifndef TILE_RB_UNCOND
#define TILE_RB_UNCOND 0
#endif
// TILE_GACC_DSP: the matrix-unit accumulator adds of the GEMM-only fabric tiles (FAB, not ATT: tile 0
// in x8) on DSPs (fulldsp, 2 DSP each) instead of fabric (~340 LUT each); same IEEE adds and
// latency, results unchanged. Tile 2 (DSP vector units) keeps fabric adders: its SLR was at 94% DSP.
#ifndef TILE_GACC_DSP
#define TILE_GACC_DSP 0
#endif
// TILE_AQ_REG: the GEMM A loader in the matrix-unit loop absorbs the beat it read one iteration
// later, from a register pair (as.pv, as.pin): the A-state registers' clock enables (512 bits of
// as.x / as.xf) then come from a flip-flop, not from the fq FIFO's empty flag (x6l proxy: the worst
// paths were that ~530-load net, 97% route). Same beats in the same order: results unchanged.
#ifndef TILE_AQ_REG
#define TILE_AQ_REG 0
#endif
// TILE_OUT_DSP: the attention output's 32 normalising multipliers (O / l) on DSPs (3 each)
// even on a fabric tile (~800 LUT each on fabric)
#ifndef TILE_OUT_DSP
#define TILE_OUT_DSP 0
#endif
static const bool PM = TILE_P8M != 0 && !P8;
static_assert(!(TILE_P8M && TILE_P8), "TILE_P8M replaces TILE_P8");
// W operand register of one matrix-unit column: 32 lanes of 16 bits, or (packed tiles) 27
template <bool PK> struct WcT { typedef ap_uint<PK ? 32 * 27 : 512> t; };
// per-tile memory depths. A tile without attention needs only the two GEMM W ping-pong halves
// (2 KB_MAX per column, not the 4 KB_MAX of K and V at n = 8192). A tile without GEMM reads only
// the Q rows from the A memory when there is no packed 8-bit attention (TQG row groups x HB <= 2):
// at full GEMM depth that array is about 128 URAMs spread over the SLR, and its far blocks set
// the attention tile's critical path (U55C proxy of X6 at 6.9 ns: 6.8 ns of route to av).
constexpr int wd_of(bool att) { return att ? WD : 2 * KB_MAX; }
constexpr int ad_of(bool gem) { return (gem || P8) ? AD : 2 * TQG; }
static const int NL = (P8 || PM) ? 64 : 32;     // softmax lanes (keys per softmax block)

enum { OP_GEMM = 0, OP_ATTN = 1 };
enum { M_GEMM = 0, M_ATTN = 1 };

struct AParams {
  int n;              // keys (multiple of 32; p8: of 64)
  int q0, nq;         // query rows
  int d, hd;          // width, head dim (64 or 32)
  int p8;             // packed 8-bit (hd 32)
  int rows_alloc, out_rows_alloc;
  int h0, h1;
};

struct Params {
  int op;
  gemm::Params g;
  AParams a;
  int sto;            // GEMM EPI_RESID / EPI_F32_BLK: write this tile's partial row statistics
  int zoff = 0;       // row-split GEMM (vjepa2t chunked overlap): also zero the statistics of these
                      // rows in the other GEMM tile's region, at sto + zoff (LN then adds full + 0)
};

// one matrix-unit pass
struct Step {
  int mode;
  int len;
  // GEMM column tile
  int KB, mg_n, rows, cur, tb;
  int pre;            // prefetch the next weight tile during this one
  int ahalf;          // Am half of this super-tile
  int a_fp32;         // A is FP32 (two beats per block)
  // attention step s of a query block
  int s, nsb, HB, nkb, qk_len;
  int nst;            // TILE_P8 = 0 attention: steps of the query block run in this call (all of them)
  int m8;
  float c64;          // 64 log2(e) / sqrt(hd)
  int prolog;         // attention (no TILE_P8): load the first W block before the step
};

inline int ceil_i(float x) {
#pragma HLS INLINE
  const int t = arith::f2i_trunc(x);
  return x > (float)t ? t + 1 : t;
}

typedef float acc_t[TTM][TC][2][ACCD / 2];
typedef float acc1_t[TTM][TC][ACCD];     // TILE_P8 = 0: one bank per PE (one read, one write per cycle)

// attn::scaled / scaled20 without the empty-block and zero tests: an empty block (exponent
// EXP_NONE) always has zero mantissas, so its dot is 0, and ldexp_fast(0) is 0 (same results)
// TILE_I2F: i2f_scaled instead of sitofp + ldexp_fast (bit-identical results). The dot of 32
// int16 x int16 products is below 2^35 in magnitude, so 37 bits hold it (the generic sitofp is
// 64 bits wide). 1: the tiles without packed attention (PMT) only; 2: every tile; 3: every tile, the
// PMT tile's 37-bit dot through an overflow guard on its top bits (see scaled_t). On the PMT
// tile the 37-bit cast lets HLS narrow the packed dot sums, whose adders then leave the DSP
// cascades as ~260 extra DSPs (x8f), and a 48-bit i2f is larger than sitofp.
#ifndef TILE_I2F
#define TILE_I2F 0
#endif
// exact ldexp_fast((float)s, k) for an N-bit signed s (round to nearest even, as sitofp), with
// ldexp_fast's flush (e <= 0 -> +0) and saturation (e >= 255 -> 254, mantissa kept)
template <int N>
inline float i2f_scaled(ap_int<N> s, int k) {
#pragma HLS INLINE
  const int W = N < 26 ? 26 : N;
  const bool neg = s < 0;
  const ap_int<N + 1> sx = s;
  const ap_uint<W> m = (ap_uint<W>)(neg ? (ap_int<N + 1>)(-sx) : sx);
  const int lz = m.countLeadingZeros();
  const ap_uint<W> nm = m << lz;
  const ap_uint<24> mt = nm.range(W - 1, W - 24);
  const bool g = nm[W - 25];
  const bool st = nm.range(W - 26, 0) != 0;
  const bool rup = g && (st || mt[0]);
  const ap_uint<25> mr = (ap_uint<25>)mt + rup;
  const int e = 127 + (W - 1 - lz) + (int)mr[24] + k;
  const ap_uint<23> fr = mr[24] ? (ap_uint<23>)0 : (ap_uint<23>)mr.range(22, 0);
  const int ec = e >= 255 ? 254 : e;
  const uint32_t u = ((uint32_t)neg << 31) | ((uint32_t)(ec & 0xff) << 23) | (uint32_t)fr;
  return (m == 0 || e <= 0) ? 0.0f : arith::u2f(u);
}
template <bool PK>
inline float scaled_t(ap_int<48> s, int ea, int eb, int sh) {
#pragma HLS INLINE
  if (PK && TILE_I2F >= 3) {
    // TILE_I2F 3 (packed tile): the top 12 bits are only sign extension (|s| < 2^35), but reading
    // them keeps HLS from narrowing the packed dot sums (x8f: ~260 DSPs left the MAC cascades).
    // ovf is never true, so the result equals ldexp_fast((float)s, k).
#ifndef __SYNTHESIS__
    assert(s == (ap_int<48>)(ap_int<37>)s);
#endif
    const ap_int<12> hi = s >> 36;
    const bool ovf = !(hi == 0 || hi == -1);
    return i2f_scaled<37>((ap_int<37>)s, ea + eb - sh + (ovf ? 1 : 0));
  }
  if (TILE_I2F >= (PK ? 2 : 1)) {
#ifndef __SYNTHESIS__
    assert(s == (ap_int<48>)(ap_int<37>)s);
#endif
    return i2f_scaled<37>((ap_int<37>)s, ea + eb - sh);
  }
  return gemm::ldexp_fast((float)(long long)s, ea + eb - sh);
}
template <bool PK>
inline float scaled20_t(ap_int<21> s, int ea, int eb, int sh) {
#pragma HLS INLINE
  if (TILE_I2F >= (PK ? 2 : 1)) return i2f_scaled<21>(s, ea + eb - sh);
  return gemm::ldexp_fast((float)(int)s, ea + eb - sh);
}

// TILE_P8M: a W beat (32 lanes of 16 bits) -> the 27-bit DSP operand of each lane: the
// sign-extended lane (16-bit), or y2 2^19 + y1 for a packed lane (y1 low byte, y2 high byte;
// attention.h pack_bytes). One converter: a column is refilled per cycle.
template <int W27>
inline ap_uint<W27> form27(beat_t b, bool pk) {
#pragma HLS INLINE
  ap_uint<W27> r = 0;
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    const ap_uint<16> x = b.range(16 * k + 15, 16 * k);
    const ap_int<8> y2 = (ap_int<8>)x.range(15, 8), y1 = (ap_int<8>)x.range(7, 0);
    const ap_int<27> y = pk ? (ap_int<27>)((((ap_int<27>)y2) << 19) + (ap_int<27>)y1) : (ap_int<27>)(ap_int<16>)x;
    r.range(27 * k + 26, 27 * k) = (ap_uint<27>)y;
  }
  return r;
}
// the W column register's contents from a beat: as is, or (packed tiles) form27
template <bool PK> struct WForm {
  static ap_uint<512> f(beat_t b, bool) {
#pragma HLS INLINE
    return b;
  }
};
template <> struct WForm<true> {
  static ap_uint<32 * 27> f(beat_t b, bool pk) {
#pragma HLS INLINE
    return form27<32 * 27>(b, pk);
  }
};
// fx_qmant<8> or fx_qmant<16> in one datapath: the same rounded shift, 8 bits further
inline int32_t fx_qmant_m(uint32_t t, int ip, int eb, bool m8) {
#pragma HLS INLINE
  const int32_t lim = m8 ? 127 : 32767;
  const int sh = (eb - ip) + (m8 ? 9 : 1);
  const int32_t v = sh > 24 ? 0 : (int32_t)((t + (1u << (sh - 1))) >> sh);
  return v > lim ? lim : v;
}
// slot_dot with pre-formed 27-bit W lanes: lo / hi = sums over lanes 0-15 / 16-31 of a * y
template <int W27>
inline void slot_dot_y(beat_t a, ap_uint<W27> b, ap_int<48>& lo, ap_int<48>& hi) {
#pragma HLS INLINE
  ap_int<48> sl = 0, sh = 0;
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    const ap_int<16> x = a.range(16 * k + 15, 16 * k);
    const ap_int<27> yy = (ap_int<27>)b.range(27 * k + 26, 27 * k);
    const ap_int<43> pr = x * yy;
    if (k < 16) sl += pr; else sh += pr;
  }
  lo = sl;
  hi = sh;
}

// One pending write to the W side (Wm / We, or Wx for GEMM weight exponents): every column
// bank takes at most one write per matrix-unit cycle (GEMM weight prefetch, p8 P halves).
struct WSlot {
  bool v, x, e;        // valid, Wx target, also write We
  ap_uint<TC> sel;     // column (one-hot)
  int col;             // column (index)
  int a;
  beat_t d;
  ap_uint<16> ed;
};

// TILE_P8 = 0: the W operand of the matrix unit comes from per-column registers Wc (Ec: the
// exponents), refilled one column per cycle from one URAM memory Wu (WeU) during the previous
// block: GEMM blocks are the K / 32 block columns (mg_n >= 32 cycles each), attention blocks the
// HB QK and HB PV blocks of a step (32 cycles each).
// The accumulator's read-modify-write spans ~38 pipeline stages (read at stage 1-3, write at
// 39-40 in the v11 builds), so one accumulator address must not recur within ACC_GAP
// iterations: a step with QK interleaves its blocks QK 0, PV 0, QK 1, PV 1, ... (the two halves
// of an hd 64 score 64 iterations apart; a QK-only step pads the PV slots between QK blocks
// with idle blocks). C simulation cannot see such a hazard (RTL co-simulation did: hd 64 failed
// with QK 0, QK 1 back to back, 32 apart). W block bi of attention step s:
inline int att_blk(int s, int bi, int nsb, int HB, int nkb) {
#pragma HLS INLINE
  const int sv = s - 2 < 0 ? 0 : s - 2;
  if (s >= nsb) return WV0 + bi * nkb + sv;                     // PV only
  const int b = bi >> 1;
  if ((bi & 1) == 0) return WK0 + s * HB + b;                   // QK block b
  return s >= 2 ? WV0 + b * nkb + sv : WK0 + s * HB + b + 1;    // PV block b, or an idle pad
}
// TILE_P8 = 0, all steps of a query block in one loop: every step has the uniform layout
// QK 0, PV 0, QK 1, PV 1, ... (2 HB blocks; QK slots idle for s >= nsb, PV slots for s < 2), so
// every accumulator / ring address recurs exactly one step (>= 64 iterations) apart.
inline int att_blk_u(int s, int bi, int nsb, int HB, int nkb) {
#pragma HLS INLINE
  const int b = bi >> 1;
  if ((bi & 1) == 0) return s < nsb ? WK0 + s * HB + b : 0;
  return s >= 2 ? WV0 + b * nkb + (s - 2) : 0;
}
inline int att_nblk(int s, int nsb, int HB) {
#pragma HLS INLINE
  return s < nsb ? (s >= 2 ? 2 * HB : 2 * HB - 1) : (s >= 2 ? HB : 0);
}

// max of 32 integers as a balanced tree
inline int imax32(const int* v) {
#pragma HLS INLINE
  int t[32];
#pragma HLS ARRAY_PARTITION variable=t complete
  for (int k = 0; k < 32; ++k) {
#pragma HLS UNROLL
    t[k] = v[k];
  }
  for (int w = 16; w >= 1; w >>= 1) {
#pragma HLS UNROLL
    for (int k = 0; k < w; ++k) {
#pragma HLS UNROLL
      t[k] = t[2 * k] > t[2 * k + 1] ? t[2 * k] : t[2 * k + 1];
    }
  }
  return t[0];
}

// GEMM A super-tile load in the order of gemm::compute (block column kb outer, row elements
// inner; rows past `rows` repeat the last beat): one step per call. The load of super-tile
// s + 1 runs inside the matrix-unit loop of super-tile s (when its beats are available), the
// rest in a drain loop before s + 1 starts.
struct AState {
  int kb, re;         // position: block column, row element (row, or row x FP32 half)
  int rows, mgn;      // the super-tile's rows and row groups
  int rlim;           // rows x (1, or 2 for FP32 A): elements re < rlim read a beat
  int half;           // Am half
  bool left;          // beats still to absorb
  beat_t x;           // last beat read
  float xf[BLK];
  bool pv;            // TILE_AQ_REG: a beat (or a padding step) read last iteration, absorbed this one
  beat_t pin;
};

inline void a_init(AState& as, const gemm::Params& g, int s, int ms, int nsup) {
#pragma HLS INLINE
  const int r0 = s * ms;
  as.rows = (g.rows - r0) < ms ? (g.rows - r0) : ms;
  // >= the accumulator read-modify-write span in row groups (~38 stages in the v11 builds, see
  // att_blk; RTL co-simulation of GEMMs with fewer rows reads stale partial sums), >= 32 for
  // TILE_P8 = 0 (one W block column refilled per cycle)
  const int ACC_DIST = 48;
  as.mgn = (as.rows + TTM - 1) / TTM < ACC_DIST ? ACC_DIST : (as.rows + TTM - 1) / TTM;
  as.half = s & 1;
  as.kb = 0;
  as.re = 0;
  as.left = s < nsup;
  as.rlim = g.a_fp32 ? 2 * as.rows : as.rows;
}

inline bool a_need(const AState& as, int a_fp32) {
#pragma HLS INLINE
  return as.re < as.rlim;      // (a_fp32 ? re >> 1 : re) < rows
}

template <int ADT>
inline void a_step(AState& as, beat_t in, int a_fp32, int KB, beat_t Am[TTM][ADT], int8_t Ae[TTM][ADT]) {
#pragma HLS INLINE
  const int per = a_fp32 ? 2 : 1;
  const int r = a_fp32 ? (as.re >> 1) : as.re, e = a_fp32 ? (as.re & 1) : 0;
  if (r < as.rows) as.x = in;
  for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
    if (a_fp32) {
      if ((k >> 4) == e) as.xf[k] = arith::u2f((uint32_t)as.x.range(32 * (k & 15) + 31, 32 * (k & 15)));
    } else {
      as.xf[k] = arith::f16_to_f32((uint16_t)as.x.range(16 * k + 15, 16 * k));
    }
  }
  if (e == per - 1) {
    int32_t qv[BLK];
    const int ex = arith::quant_block<MBITS, BLK>(as.xf, BLK, qv);
    beat_t q = 0;
    for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
      q.range(16 * k + 15, 16 * k) = (ap_int<16>)qv[k];
    }
    const int a = as.half * AH + (r / TTM) * KB + as.kb;
    Am[r % TTM][a] = q;
    Ae[r % TTM][a] = (int8_t)ex;
  }
  if (++as.re == as.mgn * TTM * per) {
    as.re = 0;
    if (++as.kb == KB) as.left = false;
  }
}

// TILE_P8 = 0 GEMM results: the matrix unit writes them into pend (core's own FIFO, two jobs deep)
// without blocking: core counts its rows (occ) and makes room for a job's rows before the job, so
// pend is never full. Each iteration moves one row per lane pend -> holding register -> res with
// non-blocking operations, so the matrix-unit loop has no blocking I/O (no pipeline stall).
static const int PEND = 2 * MS_MAX / TM;
static inline void rq_step(hls::stream<row32f> pend[TTM], hls::stream<row32f> res[TTM], int occ[TTM], bool hv[TTM],
                           row32f hreg[TTM]) {
#pragma HLS INLINE
  for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
    if (hv[i] && res[i].write_nb(hreg[i])) hv[i] = false;
    if (!hv[i]) {
      row32f x;
      if (pend[i].read_nb(x)) { hreg[i] = x; hv[i] = true; --occ[i]; }
    }
  }
}
// outside the pipelined loops: until every lane's pend holds at most lim rows (lim 0: all sent)
static void rq_drain(hls::stream<row32f> pend[TTM], hls::stream<row32f> res[TTM], int occ[TTM], bool hv[TTM],
                     row32f hreg[TTM], int lim) {
  for (;;) {
#pragma HLS PIPELINE II=1
    bool ok = true;
    for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
      if (occ[i] > lim || (lim == 0 && hv[i])) ok = false;
    }
    if (ok) break;
    rq_step(pend, res, occ, hv, hreg);
  }
}

// ATT = false: a GEMM-only tile (every attention path is constant false and removed)
template <bool ATT, bool GEM, bool FAB>
static inline void mu_step(Step st, beat_t Wm[TC][WD], ap_uint<16> We[TC][WD], beat_t Wx[TC][2 * EB_MAX],
                    float Wbias[2][32], beat_t Am[TTM][ad_of(GEM)], int8_t Ae[TTM][ad_of(GEM)], beat_t Pa[TTM][3 * TQG],
                    int8_t Pae[TTM][3 * TQG], beat_t Pb[TTM][3 * TQG], int8_t Pbe[TTM][3 * TQG],
                    float S[TTM][NL][2 * TQG], int Mx[QB], float Lr[QB], int dsh[3][QB], ap_int<16> dshm[TTM][3 * TQG],
                    acc_t acc, acc1_t acc1, acc1_t acc1b, hls::stream<beat_t>& ws, hls::stream<row32f> res[TTM],
                    hls::stream<beat_t>& fq, AState& as, beat_t Wu[TC * wd_of(ATT)], ap_uint<16> WeU[TC * wd_of(ATT)],
                    typename WcT<ATT && PM>::t Wc[TC], typename WcT<ATT && PM>::t Wn[TC], ap_uint<16> Ec[TC], ap_uint<16> En[TC],
                    hls::stream<row32f> pend[TTM], int occ[TTM], bool hv[TTM], row32f hreg[TTM]) {
#pragma HLS INLINE
  const bool gm = GEM && (!ATT || st.mode == M_GEMM);
  constexpr int WDT = wd_of(ATT);
  constexpr bool PMT = ATT && PM;        // this tile has the packed 8-bit attention mode
  typedef typename WcT<PMT>::t wc_t;
  const bool m8 = P8 && st.m8 != 0;
  const bool pm = PMT && !gm && st.m8 != 0;   // packed step (TILE_P8M)
  const int HB = st.HB, nkb = st.nkb, s0 = st.s, nsb = st.nsb, qk_len = st.qk_len;
  // MS (TILE_P8 = 0 attention): all st.nst steps of a query block in this one pipelined loop, so
  // the 63-stage matrix-unit pipeline is not drained between steps (RTL co-simulation: the drains
  // made attention 1.6-2.2x its cycle model); step layout att_blk_u, LST iterations per step
  const bool MS = !P8 && !gm;
  // step length: 2 HB blocks of TQG, padded (idle blocks) so that one row's softmax state (Mx, Lr:
  // read at stage 1-2, written at ~67 / ~80 of the ~80-stage loop) recurs only one step later
  // (TILE_HB1_STEP: attention-only tiles, ~60-stage loop; TILE_HB1_STEP_AG: attention + GEMM tiles,
  // ~80-stage loop with DSP FP32, softmax span 79: co-simulated at 96)
  const int LST = HB == 2 ? 2 * 2 * TQG : (GEM ? TILE_HB1_STEP_AG : TILE_HB1_STEP);
  const bool do_qk0 = !gm && s0 < nsb, do_sm0 = !gm && s0 >= 1 && s0 - 1 < nsb, do_pv0 = !gm && s0 >= 2;
  const bool ilv0 = !P8 && do_qk0;
  const int len_mu0 = gm ? st.len
                   : ilv0 ? (do_pv0 ? 2 * HB * TQG : (2 * HB - 1) * TQG)
                          : (do_qk0 ? qk_len : 0) + (do_pv0 ? (m8 ? TQG : HB * TQG) : 0);
  const int len = gm ? st.len : MS ? st.nst * LST : (do_sm0 && len_mu0 < QB ? QB : len_mu0);
  int stc = s0, wc = 0, m3 = 0;       // MS: step, position in the step, step mod 3 (carried)
  // GEMM W refill register tree: stage A (the URAM beat), stage B (one register per column group)
  bool ra_v = false; int ra_j = 0; beat_t ra_d = 0; ap_uint<16> ra_e = 0;
  bool rb_v[WTREE_G]; int rb_j[WTREE_G]; beat_t rb_d[WTREE_G]; ap_uint<16> rb_e[WTREE_G];
#pragma HLS ARRAY_PARTITION variable=rb_v complete
#pragma HLS ARRAY_PARTITION variable=rb_j complete
#pragma HLS ARRAY_PARTITION variable=rb_d complete
#pragma HLS ARRAY_PARTITION variable=rb_e complete
  for (int g = 0; g < WTREE_G; ++g) {
#pragma HLS UNROLL
    rb_v[g] = false; rb_j[g] = 0; rb_d[g] = 0; rb_e[g] = 0;
  }
  const int KB = st.KB, cur = st.cur, nxt = cur ^ 1;
  const int SB = (m8 || pm) ? 64 : 32;

  // GEMM weight prefetch (gemm::compute): the beat read in one iteration is written in the next
  int c_in = 0, wr = 0, wo = 0;
  ap_uint<TC> wsel = 1;
  WSlot w1, w2;                      // writes for the next two cycles
  w1.v = false; w1.x = false; w1.e = false; w1.sel = 0; w1.col = 0; w1.a = 0; w1.d = 0; w1.ed = 0;
  w2 = w1;
  int gk = 0, gmg = 0;               // GEMM (kb, mg) counters
  // per-lane copies of the 2^(f / 64) table: a small LUT ROM each (one read per lane per cycle)
  static const uint16_t T16[64][64] = {FX_T16_R64};
#pragma HLS ARRAY_PARTITION variable=T16 dim=1 complete
#pragma HLS BIND_STORAGE variable=T16 type=rom_1p impl=lutram
  ap_uint<1024> ppend = 0;           // p8 softmax: quantised P bytes of the even row
  ap_uint<16> epend = 0;
  // TILE_P8 = 0: W block schedule (see att_blk); a prologue loads block 0 when it was not
  // preloaded by the previous job (GEMM column tiles, the first step after a K / V load)
  // GEMM: the W refill goes through a 2-stage register tree (WTREE: one group register per 8
  // columns), so the prologue loads block 0 two iterations longer
  const int pro = (!P8 && (gm || st.prolog)) ? TC + (gm ? WTREE_LAT : 0) : 0;
  const int blk0 = gm ? cur * KB_MAX : MS ? att_blk_u(s0, 0, nsb, HB, nkb) : att_blk(s0, 0, nsb, HB, nkb);

  const int SKW = P8 ? 0 : SKG - 1;   // skew drain iterations
  SkCtl qd[SKG];                      // the chain: qd[g - 1] = group g's control (iteration t - g)
#pragma HLS ARRAY_PARTITION variable=qd complete
  for (int g = 0; g < SKG; ++g) {
#pragma HLS UNROLL
    for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
      qd[g].av[i] = 0; qd[g].ea[i] = 0; qd[g].shv[i] = 0; qd[g].rv[i] = false;
      qd[g].av2[i] = 0; qd[g].ea2[i] = 0;
    }
    qd[g].pvf = false;
    qd[g].gkb = 0; qd[g].a1 = 0; qd[g].sa = 0;
    qd[g].first = false; qd[g].resc = false; qd[g].act = false; qd[g].swp = false; qd[g].wres = false; qd[g].sw = false;
  }
  float dk[TTM][TC][SKG];             // GEMM output de-skew (group g: SKG - 1 - g stages)
#pragma HLS ARRAY_PARTITION variable=dk complete dim=0

  for (int t = 0; t < pro + len + SKW; ++t) {
    // free-running: no global stall enable on the ~10^5 pipeline registers (that net's fanout
    // set the clock: WNS -13.7 ns at 4 ns in the first SLR2 place and route)
#pragma HLS PIPELINE II=1 style=frp
#pragma HLS DEPENDENCE variable=acc type=inter false
#pragma HLS DEPENDENCE variable=acc1 type=inter false
#pragma HLS DEPENDENCE variable=acc1b type=inter false
#pragma HLS DEPENDENCE variable=Wm type=inter false
#pragma HLS DEPENDENCE variable=Wx type=inter false
#pragma HLS DEPENDENCE variable=Wbias type=inter false
#pragma HLS DEPENDENCE variable=S type=inter false
// within an iteration the score writes (QK of block s, buffer s & 1, or the skew chain's tail of
// block s - 1 in a step's first SKG - 1 iterations) and the softmax read (block s - 1, row it)
// never meet: without this, HLS orders the read after the writes, which pushed the softmax state
// write late in the loop (x9 GEMM + attention tile: stage 85 -> 27; RTL co-simulation passes)
#pragma HLS DEPENDENCE variable=S type=intra false
#pragma HLS DEPENDENCE variable=Lr type=inter false
#pragma HLS DEPENDENCE variable=Mx type=inter false
#pragma HLS DEPENDENCE variable=Pa type=inter false
#pragma HLS DEPENDENCE variable=We type=inter false
#pragma HLS DEPENDENCE variable=Wu type=inter false
#pragma HLS DEPENDENCE variable=WeU type=inter false
#pragma HLS DEPENDENCE variable=Pae type=inter false
#pragma HLS DEPENDENCE variable=Pb type=inter false
#pragma HLS DEPENDENCE variable=Pbe type=inter false
#pragma HLS DEPENDENCE variable=Am type=inter false
#pragma HLS DEPENDENCE variable=Ae type=inter false
#pragma HLS DEPENDENCE variable=dshm type=inter false
    const int it0 = t - pro;           // matrix-unit iteration (< 0: prologue)
    const bool live = t >= pro && t < pro + len;   // (t >= pro + len: skew drain)
    // per-iteration step state (MS: from the carried counters; else this call's single step)
    const int it = MS && live ? wc : it0;               // position in the step
    const int s = MS ? stc : s0;
    const bool do_qk = !gm && s < nsb, do_sm = !gm && s >= 1 && s - 1 < nsb, do_pv = !gm && s >= 2;
    const bool ilv = MS || (!P8 && do_qk);
    const int len_mu = MS ? LST : len_mu0;
    const int sp = s - 2, sbuf = s & 1, rbuf = (s - 1) & 1;
    const int sm1 = MS ? (m3 == 0 ? 2 : m3 - 1) : (s - 1) % 3;       // (s - 1) mod 3: P ring slot written
    const int sp3m = MS ? (m3 == 2 ? 0 : m3 + 1) : 0;                 // (s - 2) mod 3 (MS)
    const int nblk = MS ? 2 * HB : att_nblk(s, nsb, HB);
    const int s1 = MS ? (s + 1 == st.nst ? 0 : s + 1) : (s + 1 == nsb + 2 ? 0 : s + 1);
    const int nxt0 = MS ? att_blk_u(s1, 0, nsb, HB, nkb) : att_blk(s1, 0, nsb, HB, nkb);
    // ================= W side: this cycle's write; GEMM: read the next prefetch beat
    if (!P8 && w1.v && !w1.x) Wu[w1.col * WDT + w1.a] = w1.d;
    for (int j = 0; j < TC; ++j) {
#pragma HLS UNROLL
      if (w1.v && w1.sel[j]) {
        if (w1.x) Wx[j][w1.a] = w1.d;
        else if (P8) {
          Wm[j][w1.a] = w1.d;
          if (w1.e) We[j][w1.a] = w1.ed;
        }
      }
    }
    w1 = w2;
    w2.v = false;
    beat_t w;
    if (gm && st.pre && c_in < st.tb && ws.read_nb(w)) {
      if (c_in < 2) {
        for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
          Wbias[nxt][16 * c_in + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
        }
      } else {
        w1.v = true;
        w1.x = wo >= KB;
        w1.e = false;
        w1.a = wo < KB ? nxt * KB_MAX + wo : nxt * EB_MAX + wo - KB;
        w1.sel = wsel;
        w1.col = wr;
        w1.d = w;
        if (++wo == KB + (KB + 63) / 64) { wo = 0; ++wr; wsel = wsel << 1; }
      }
      ++c_in;
    }

    // ================= GEMM: absorb one beat of the next A super-tile, if available
    if (TILE_AQ_REG) {
      // stage 2: absorb last iteration's beat (clock enables from the as.pv register, not from fq's
      // empty flag); stage 1: read the next one. No read in the last iteration, so nothing is
      // pending when the loop ends (the loads before the next job count beats from as.re).
      if (as.pv) a_step(as, as.pin, st.a_fp32, KB, Am, Ae);
      bool go = false;
      // no "= 0": a failed read_nb then leaves in undefined, so HLS takes fq's data as is instead of
      // a 512-bit select on the empty flag (that select had the same fanout as the enables). in is
      // used only after a successful read: a padding step (go without a read) has r >= rows, where
      // a_step does not take in.
      beat_t in;
      if (gm && as.left && t + 1 < pro + len + SKW) {
        const bool need = a_need(as, st.a_fp32);
        go = !need || fq.read_nb(in);
      }
      as.pv = go;
      as.pin = in;
    } else if (gm && as.left) {
      const bool need = a_need(as, st.a_fp32);
      beat_t in = 0;
      const bool ok = !need || fq.read_nb(in);
      if (ok) {
        a_step(as, in, st.a_fp32, KB, Am, Ae);
      }
    }

    // ================= matrix unit
    const bool gml = gm && live;
    const int iq = live ? it : 0, ip = iq - (do_qk ? qk_len : 0);
    const int seg = iq / TQG, sw = iq % TQG;      // interleaved: block seg = 2 b + (0: QK, 1: PV)
    const bool qk = ilv ? (live && do_qk && it < len_mu && seg < 2 * HB && (seg & 1) == 0) : (live && do_qk && it < qk_len);
    const bool pv = ilv ? (live && do_pv && it < len_mu && seg < 2 * HB && (seg & 1) == 1)
                        : (live && do_pv && it >= (do_qk ? qk_len : 0) && it < len_mu);
    const int qkb = ilv ? (seg >> 1) : iq / TQG, qmg = ilv ? sw : iq % TQG;
    // (idle / padding iterations also form addresses: keep them in range)
    const int pv_hi = ilv ? ((seg >> 1) & 1) : (m8 ? ip / (TQG / 2) : ip / TQG) & 1;
    const int pv_lo = ilv ? sw : m8 ? ip % (TQG / 2) : ip % TQG;
    const int spa = sp < 0 ? 0 : sp, sp3 = MS ? (sp < 0 ? 0 : sp3m) : spa % 3;
    const int gkb = gk, gmm = gmg;
    beat_t av[TTM];
    int ea[TTM];
    for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
      if (gm) {
        const int a = st.ahalf * AH + gmm * KB + gkb;
        av[i] = Am[i][a];
        ea[i] = Ae[i][a];
      } else if (qk) {
        const int a = AQ0 + qmg * HB + qkb;
        av[i] = Am[i][a];
        ea[i] = Ae[i][a];
      } else if (m8) {        // PV p8: V^T column 2 mg' + i, 32-key block 2 sp + kk
        const int a = AV0 + pv_lo * nkb + 2 * spa + pv_hi;
        av[i] = Am[i][a];
        ea[i] = Ae[i][a];
      } else {                // PV 16-bit: P row 2 mg + i
        const int a = sp3 * TQG + pv_lo;
        av[i] = Pa[i][a];
        ea[i] = Pae[i][a];
      }
    }
    // TILE_P8M: columns 16-31's A operand (packed P.V: the P row's second 32-key half)
    beat_t av2[TTM];
    int ea2[TTM];
    for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
      av2[i] = av[i];
      ea2[i] = ea[i];
      if (PMT && pm && !qk) {
        const int a = sp3 * TQG + pv_lo;
        av2[i] = Pb[i][a];
        ea2[i] = Pbe[i][a];
      }
    }
    float sc[TTM][NL];
#pragma HLS ARRAY_PARTITION variable=sc complete dim=0
    row32f gout[TTM];
    const bool bstart = gml ? gmm == 0 : (live && it < len_mu && (it % TQG) == 0);
    // TILE_P8 = 0: this iteration's PE control (group 0) and the skewed groups' (from the chain)
    SkCtl q[SKG];
#pragma HLS ARRAY_PARTITION variable=q complete
    for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
      q[0].av[i] = av[i];
      q[0].ea[i] = ea[i];
      q[0].shv[i] = P8 ? 0 : (int)dshm[i][sp3 * TQG + pv_lo];
      q[0].rv[i] = gmm * TTM + i < st.rows;
      q[0].av2[i] = av2[i];
      q[0].ea2[i] = ea2[i];
    }
    q[0].pvf = pv;
    q[0].gkb = gkb;
    q[0].a1 = gm ? gmm : qk ? SACC0 + qmg : OACC0 + pv_hi * TQG + pv_lo;
    q[0].sa = sbuf * TQG + qmg;
    q[0].first = gm ? gkb == 0 : qk ? qkb == 0 : sp == 0;
    q[0].resc = !gm && !qk && sp != 0;
    q[0].act = gml || qk || pv;
    q[0].swp = bstart;
    q[0].wres = gml && gkb == KB - 1;
    q[0].sw = qk && qkb == HB - 1;
    for (int g = 1; g < SKG; ++g) {
#pragma HLS UNROLL
      q[g] = qd[g - 1];
    }
    // TILE_P8 = 0: block start -> swap in the preloaded block; then preload one column of the
    // next block (GEMM: the next block column; attention: the next block of the step, or the
    // next step's first block)
    if (!P8) {
      for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
        if (q[c / SKC].swp) {          // group c / SKC: its block start (skewed)
          Wc[c] = Wn[c];
          Ec[c] = En[c];
        }
      }
      bool pl = false;
      int pj = 0, pa = 0;
      if (t < pro) { pl = t < TC; pj = t < TC ? t : 0; pa = blk0; }
      else if (!live) { }
      else if (gm) { pl = gmm < TC && gkb + 1 < KB; pj = gmm; pa = cur * KB_MAX + gkb + 1; }
      else if (nblk == 0) { pl = it < TC; pj = it; pa = nxt0; }
      else if (it < len_mu) {
        const int bi = it / TQG;
        pl = true; pj = it % TQG;
        pa = bi + 1 < nblk ? (MS ? att_blk_u(s, bi + 1, nsb, HB, nkb) : att_blk(s, bi + 1, nsb, HB, nkb)) : nxt0;
      }
      if (gm) {
        // stage C: each column group's register writes its own columns
        for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
          const int g = c / (TC / WTREE_G);
          if (rb_v[g] && rb_j[g] == c % (TC / WTREE_G)) { Wn[c] = WForm<PMT>::f(rb_d[g], false); En[c] = rb_e[g]; }
        }
        // stage B: the beat into its column group's register
        for (int g = 0; g < WTREE_G; ++g) {
#pragma HLS UNROLL
          // per-group load enable: the group registers differ, so synthesis cannot merge them
          const bool hit = ra_v && ra_j / (TC / WTREE_G) == g;
          rb_v[g] = hit;
          if (TILE_RB_UNCOND || hit) { rb_j[g] = ra_j % (TC / WTREE_G); rb_d[g] = ra_d; rb_e[g] = ra_e; }
        }
        // stage A: this iteration's URAM beat
        ra_v = pl;
        ra_j = pj;
        // (read every cycle; the address of a cycle without a refill is out of range, so mask it
        // to the array: free in hardware, which drops the high bits anyway)
        const int wua = (pj * WDT + pa) & (TC * WDT - 1);
        ra_d = Wu[wua];
        ra_e = WeU[wua];
      } else if (pl) {
        const beat_t wq = Wu[pj * WDT + pa];
        const ap_uint<16> eq = WeU[pj * WDT + pa];
        const wc_t wf = WForm<PMT>::f(wq, pm);    // one lane converter for the refilled column
        for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
          if (c == pj) { Wn[c] = wf; En[c] = eq; }
        }
      }
    }
    if (!P8) {
      // ---- skewed matrix unit: column c runs group c / SKC's control (iteration t - c / SKC)
      float vo[TTM][TC];
#pragma HLS ARRAY_PARTITION variable=vo complete dim=0
      for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
        const int g = c / SKC;
        const wc_t wv = Wc[c];
        int ew0, ew1 = 0;
        if (gm) {
          const beat_t eb = Wx[c][cur * EB_MAX + q[g].gkb / 64];
          ew0 = (int)(ap_int<8>)eb.range(8 * (q[g].gkb % 64) + 7, 8 * (q[g].gkb % 64));
        } else {
          ew0 = (int)(ap_int<8>)Ec[c].range(7, 0);
          ew1 = (int)(ap_int<8>)Ec[c].range(15, 8);
        }
        for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
          // TILE_P8M: columns 16-31 take the second A operand (the same as av except packed P.V)
          const bool hi2 = PMT && c >= TC / 2;
          const beat_t A = hi2 ? q[g].av2[i] : q[g].av[i];
          const int eA = hi2 ? q[g].ea2[i] : q[g].ea[i];
          ap_int<48> lo, hi;
          if (PMT) slot_dot_y<32 * 27>(A, (ap_uint<32 * 27>)wv, lo, hi);
          else slot_dot(A, (beat_t)wv, false, lo, hi);
          ap_int<21> d1 = 0, d2 = 0;
          if (PMT) unpack_dots(lo, hi, d1, d2);
          const ap_int<48> s0 = pm ? (ap_int<48>)d1 : (ap_int<48>)(lo + hi);
          const float x0 = scaled_t<PMT>(s0, eA, ew0, pm ? SH8 : SH16);
          const int a1 = q[g].a1;
          const float o = acc1[i][c][a1];
          const float base = q[g].first ? 0.0f : q[g].resc ? arith::ldexp_flush(o, q[g].shv[i]) : o;
          float v;
          if ((ATT && TILE_ACC_DSP >= 2) || (!ATT && FAB && TILE_GACC_DSP)) {
            const float vd = base + x0;
#pragma HLS BIND_OP variable=vd op=fadd impl=fulldsp latency=8
            v = vd;
          } else {
            const float vf = base + x0;
#pragma HLS BIND_OP variable=vf op=fadd impl=fabric latency=8
            v = vf;
          }
          if (q[g].act) acc1[i][c][a1] = v;
          vo[i][c] = v;
          if (q[g].sw) S[i][c][q[g].sa] = v;          // scores: lane c (packed: key c of 64)
          if (PMT) {
            // packed: the second field -- QK: the score of key c + 32; P.V: dim 2c' + 1
            const float x1 = scaled20_t<PMT>(d2, eA, ew1, SH8);
            if (pm && q[g].sw) S[i][(c + 32) % NL][q[g].sa] = x1;
            const float ob = acc1b[i][c][a1];
            const float bb = q[g].first ? 0.0f : q[g].resc ? arith::ldexp_flush(ob, q[g].shv[i]) : ob;
            float vb;
            if (TILE_ACC_DSP >= 1) {
              const float vbd = bb + x1;
#pragma HLS BIND_OP variable=vbd op=fadd impl=fulldsp latency=8
              vb = vbd;
            } else {
              const float vbf = bb + x1;
#pragma HLS BIND_OP variable=vbf op=fadd impl=fabric latency=8
              vb = vbf;
            }
            if (pm && q[g].act && q[g].pvf) acc1b[i][c][a1] = vb;
          }
        }
      }
      // GEMM rows: group g's value is iteration t - g's; the row of iteration t - (SKG - 1) is
      // complete once group g's is delayed SKG - 1 - g more cycles
      row32f go[TTM];
      for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
        for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
          const int L = SKG - 1 - c / SKC;
          go[i].v[c] = L == 0 ? vo[i][c] : dk[i][c][L - 1];
          for (int k = SKG - 2; k >= 1; --k) {
#pragma HLS UNROLL
            if (k < L) dk[i][c][k] = dk[i][c][k - 1];
          }
          if (L > 0) dk[i][c][0] = vo[i][c];
        }
      }
      if (q[SKG - 1].wres)
        for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
          // into pend: never full (see rq_step), so non-blocking
          if (q[SKG - 1].rv[i]) { (void)pend[i].write_nb(go[i]); ++occ[i]; }
        }
      if (GEM) rq_step(pend, res, occ, hv, hreg);
      // advance the chain
      for (int g = SKG - 1; g >= 1; --g) {
#pragma HLS UNROLL
        qd[g - 1] = q[g - 1];
      }
    } else
    for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
      beat_t wv;
      int ew0, ew1;
      if (!P8) {
        wv = Wc[c];
        if (gm) {
          const beat_t eb = Wx[c][cur * EB_MAX + gkb / 64];
          ew0 = (int)(ap_int<8>)eb.range(8 * (gkb % 64) + 7, 8 * (gkb % 64));
          ew1 = 0;
        } else {
          ew0 = (int)(ap_int<8>)Ec[c].range(7, 0);
          ew1 = qk ? (int)(ap_int<8>)Ec[c].range(15, 8) : 0;
        }
      } else if (gm) {
        wv = Wm[c][cur * KB_MAX + gkb];
        const beat_t eb = Wx[c][cur * EB_MAX + gkb / 64];
        ew0 = (int)(ap_int<8>)eb.range(8 * (gkb % 64) + 7, 8 * (gkb % 64));
        ew1 = 0;
      } else if (qk) {
        const int a = m8 ? WK0 + s : WK0 + s * HB + qkb;
        wv = Wm[c][a];
        ew0 = (int)(ap_int<8>)We[c][a].range(7, 0);
        ew1 = (int)(ap_int<8>)We[c][a].range(15, 8);
      } else if (m8) {               // p8 P (rows 2c, 2c + 1) of stage sp3, key half pv_hi
        const int a = WV0 + 2 * sp3 + pv_hi;
        wv = Wm[c][a];
        ew0 = (int)(ap_int<8>)We[c][a].range(7, 0);
        ew1 = (int)(ap_int<8>)We[c][a].range(15, 8);
      } else {
        const int a = WV0 + pv_hi * nkb + spa;
        wv = Wm[c][a];
        ew0 = (int)(ap_int<8>)We[c][a].range(7, 0);
        ew1 = 0;
      }
      for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
        ap_int<48> lo, hi;
        slot_dot(av[i], wv, m8 && !gm, lo, hi);
        ap_int<21> d1, d2;
        unpack_dots(lo, hi, d1, d2);
        const bool pk = m8 && !gm;
        const float x0 = scaled_t<true>(pk ? (ap_int<48>)d1 : (ap_int<48>)(lo + hi), ea[i], ew0, pk ? SH8 : SH16);
        const float x1 = scaled20_t<true>(d2, ea[i], ew1, SH8);
        // accumulator update: one address (bank a & 1) or, for p8 PV, one in each bank
        const bool pv8 = pv && m8;
        int a1 = 0;
        bool first = false, resc = false;
        int shv = 0;
        // (address from gm, not gml: one address expression, so HLS keeps a single read of the
        // bank; the prologue's write is disabled by act)
        if (gm) { a1 = gmm; first = gkb == 0; }
        else if (qk) { a1 = SACC0 + qmg; first = qkb == 0; }
        else {
          a1 = OACC0 + pv_hi * TQG + pv_lo; first = sp == 0; resc = sp != 0;
          // the rescale shift of row 2 pv_lo + i: a register array (read by all p8 lanes) or,
          // without p8, a LUTRAM bank per row parity (a register array would carry the
          // softmax's whole dependence chain into the initiation interval)
          shv = P8 ? dsh[sp3][2 * pv_lo + i] : (int)dshm[i][sp3 * TQG + pv_lo];
        }
        const bool act = gml || qk || pv;
        float vs;
        if (P8) {
          float nv[2];
          for (int q = 0; q < 2; ++q) {
#pragma HLS UNROLL
            const int idx = pv8 ? (OACC0 >> 1) + pv_lo : a1 >> 1;
            const bool on = act && (pv8 || (a1 & 1) == q);
            const bool zero = pv8 ? (pv_hi == 0 && sp == 0) : first;
            const bool rs = pv8 ? (pv_hi == 0 && sp != 0) : resc;
            const int sh = pv8 ? dsh[sp3][2 * c + q] : shv;
            const float add = pv8 && q ? x1 : x0;
            const float o = acc[i][c][q][idx];
            const float base = zero ? 0.0f : rs ? arith::ldexp_flush(o, sh) : o;
            const float v = base + add;
#pragma HLS BIND_OP variable=v op=fadd impl=fabric latency=8
            if (on) acc[i][c][q][idx] = v;
            nv[q] = v;
          }
          vs = nv[a1 & 1];
        } else {                     // one address per PE and cycle: one adder, one bank
          const float o = acc1[i][c][a1];
          const float base = first ? 0.0f : resc ? arith::ldexp_flush(o, shv) : o;
          const float v = base + x0;
#pragma HLS BIND_OP variable=v op=fadd impl=fabric latency=8
          if (act) acc1[i][c][a1] = v;
          vs = v;
        }
        gout[i].v[c] = vs;
        if (m8) { sc[i][2 * c] = vs; sc[i][(2 * c + 1) % NL] = x1; }   // x1 is never -0
        else { sc[i][c] = vs; if (NL > 32) sc[i][(c + 32) % NL] = -3.0e38f; }
      }
    }
    if (P8 && gml && gkb == KB - 1)
      for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
        if (gmm * TTM + i < st.rows) res[i].write(gout[i]);
      }
    if (gml) {
      if (++gmg == st.mg_n) { gmg = 0; ++gk; }
    }
    if (P8 && qk && qkb == HB - 1) {
      for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
        for (int k = 0; k < NL; ++k) {
#pragma HLS UNROLL
          S[i][k][sbuf * TQG + qmg] = sc[i][k];
        }
      }
    }

    // ================= softmax of block s - 1, row r = it
    if (live && do_sm && it < QB) {
      const int r = it, i = r & 1, mg = r >> 1;
      const bool first = (s - 1) == 0;
      // fixed-point softmax (spec_ops.h attention_flash_fx): K = rnd(64 c s), integer running
      // max, p = FX_T16[fr] 2^(ip - 15), integer block sum, P mantissas by rounded shifts
      int Kv[64];
#pragma HLS ARRAY_PARTITION variable=Kv complete
      for (int k = NL; k < 64; ++k) {
#pragma HLS UNROLL
        Kv[k] = -(1 << 30);
      }
      for (int k = 0; k < NL; ++k) {
#pragma HLS UNROLL
        // TILE_SM_DSP: the 64 score-scale multipliers on DSPs (~45k LUT on fabric) even on a fabric tile
        const int kv_ = arith::fx_rnd(arith::fmul_b<FAB && !TILE_SM_DSP>(S[i][k][rbuf * TQG + mg], st.c64));
        // TILE_P8M 16-bit steps: lanes 32-63 hold no scores
        Kv[k] = (PMT && k >= 32 && !pm) ? -(1 << 30) : kv_;
      }
      // per 32-key half max (16-bit mode: keys 32..63 are -3e38, K = -2^30)
      const int kh[2] = {imax32(Kv), NL > 32 ? imax32(Kv + 32) : -(1 << 30)};
      const int Kmax = kh[0] > kh[1] ? kh[0] : kh[1];
      const int cb = (Kmax + 63) >> 6;
      const int mold = Mx[r];
      const int mb = (first || cb > mold) ? cb : mold;
      const int dd = first ? 0 : mold - mb;
      const int E = (Kmax - 64 * mb) >> 6;
      int ip[64], fr[64];
      uint32_t tv[64];
#pragma HLS ARRAY_PARTITION variable=ip complete
#pragma HLS ARRAY_PARTITION variable=fr complete
#pragma HLS ARRAY_PARTITION variable=tv complete
      for (int k = 0; k < NL; ++k) {
#pragma HLS UNROLL
        const int kk = Kv[k] - 64 * mb;
        ip[k] = kk >> 6;
        fr[k] = kk & 63;
      }
      int si = 0;
      for (int k = 0; k < NL; ++k) {
#pragma HLS UNROLL
        const int sh = E - ip[k];
        tv[k] = T16[k][fr[k]];
        si += (k < SB && sh < 16) ? ((int)tv[k] >> sh) : 0;
      }
      const float ps = E < -64 ? 0.0f : arith::ldexp_flush((float)si, E - 15);
      Lr[r] = (first ? 0.0f : arith::ldexp_flush(Lr[r], dd)) + ps;
      Mx[r] = mb;
      if (P8) dsh[sm1][r] = dd;
      else dshm[i][sm1 * TQG + mg] = (ap_int<16>)dd;
      if (m8) {
        ap_uint<1024> pb = 0;
        ap_uint<16> eb = 0;
        for (int hh = 0; hh < 2; ++hh) {
#pragma HLS UNROLL
          const int Eb = (kh[hh] - 64 * mb) >> 6;
          const bool z = Eb < -64;                     // below 2^-64: zero block
          eb.range(8 * hh + 7, 8 * hh) = (ap_uint<8>)(z ? arith::EXP_NONE : Eb);
          for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
            const int32_t q = z ? 0 : arith::fx_qmant<8>(tv[BLK * hh + k], ip[BLK * hh + k], Eb);
            pb.range(512 * hh + 16 * k + 7, 512 * hh + 16 * k) = (ap_uint<8>)(ap_int<8>)q;
          }
        }
        if (i == 0) {
          ppend = pb;
          epend = eb;
        } else {
          ap_uint<1024> w = ppend;
          for (int hh = 0; hh < 2; ++hh)
            for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
              w.range(512 * hh + 16 * k + 15, 512 * hh + 16 * k + 8) = pb.range(512 * hh + 16 * k + 7, 512 * hh + 16 * k);
            }
          // the two 512-bit halves (key blocks kk = 0, 1) go to Wm / We of column mg over the
          // next two cycles (odd rows only, so the slots are free)
          const ap_uint<TC> cs = (ap_uint<TC>)1 << mg;
          const int a0 = WV0 + 2 * sm1;
          w1.v = true; w1.x = false; w1.e = true; w1.sel = cs; w1.col = mg; w1.a = a0;
          w1.d = (beat_t)w.range(511, 0);
          w1.ed = (ap_uint<16>)((eb.range(7, 0), epend.range(7, 0)));
          w2.v = true; w2.x = false; w2.e = true; w2.sel = cs; w2.col = mg; w2.a = a0 + 1;
          w2.d = (beat_t)w.range(1023, 512);
          w2.ed = (ap_uint<16>)((eb.range(15, 8), epend.range(15, 8)));
        }
      } else if (PMT) {
        // lanes 0-31 (16-bit, or the packed first 32-key half): exponent of the first half's max
        // (= E when lanes 32-63 are masked); lanes 32-63 (packed only): the second half's
        const int E0 = (kh[0] - 64 * mb) >> 6, E1 = (kh[1] - 64 * mb) >> 6;
        const bool z0 = E0 < -64, z1 = E1 < -64;
        beat_t pb0, pb1;
        for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
          pb0.range(16 * k + 15, 16 * k) = (ap_int<16>)(z0 ? 0 : fx_qmant_m(tv[k], ip[k], E0, pm));
          pb1.range(16 * k + 15, 16 * k) = (ap_int<16>)(z1 ? 0 : arith::fx_qmant<8>(tv[BLK + k], ip[BLK + k], E1));
        }
        Pa[i][sm1 * TQG + mg] = pb0;
        Pae[i][sm1 * TQG + mg] = (int8_t)(z0 ? arith::EXP_NONE : E0);
        Pb[i][sm1 * TQG + mg] = pb1;
        Pbe[i][sm1 * TQG + mg] = (int8_t)(z1 ? arith::EXP_NONE : E1);
      } else {
        const bool z = E < -64;
        const int e = z ? arith::EXP_NONE : E;
        beat_t pb;
        for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
          pb.range(16 * k + 15, 16 * k) = (ap_int<16>)(z ? 0 : arith::fx_qmant<16>(tv[k], ip[k], E));
        }
        Pa[i][sm1 * TQG + mg] = pb;
        Pae[i][sm1 * TQG + mg] = (int8_t)e;
      }
    }
    // MS: advance the carried step counters
    if (MS && live) {
      if (wc == LST - 1) { wc = 0; ++stc; m3 = m3 == 2 ? 0 : m3 + 1; }
      else ++wc;
    }
  }

  // pending W writes (the last prefetched beat; the last p8 P halves); then finish absorbing
  // the next weight tile if the compute was shorter than its load
  for (int f = 0; f < 2; ++f) {
    const WSlot w0 = f == 0 ? w1 : w2;
    if (!P8 && w0.v && !w0.x) Wu[w0.col * WDT + w0.a] = w0.d;
    for (int j = 0; j < TC; ++j) {
#pragma HLS UNROLL
      if (w0.v && w0.sel[j]) {
        if (w0.x) Wx[j][w0.a] = w0.d;
        else if (P8) {
          Wm[j][w0.a] = w0.d;
          if (w0.e) We[j][w0.a] = w0.ed;
        }
      }
    }
  }
  if (gm && st.pre)
    for (; c_in < st.tb; ++c_in) {
#pragma HLS PIPELINE II=1
      beat_t w = ws.read();
      if (c_in < 2) {
        for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
          Wbias[nxt][16 * c_in + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
        }
      } else {
        if (wo < KB) {
          if (P8) Wm[wr][nxt * KB_MAX + wo] = w;
          else Wu[wr * WDT + nxt * KB_MAX + wo] = w;
        } else {
          Wx[wr][nxt * EB_MAX + wo - KB] = w;
        }
        if (++wo == KB + (KB + 63) / 64) { wo = 0; ++wr; }
      }
    }
}

// ---------------------------------------------------------------- tile core
// One flat loop over matrix-unit passes (jobs): GEMM column tiles (super-tile, tile) or
// attention steps (head, query block, step). The loads and outputs between passes are their
// own loops inside the job loop; the matrix unit (mu_step, inlined) has exactly one call site,
// so it is one piece of hardware for both operations.
// ID: one instance (own memories) per tile of the three-tile kernel
// GEM = false: an attention-only tile (every GEMM path is constant false and removed)
template <int ID, bool ATT, bool GEM, bool FAB>
static void core(hls::stream<beat_t>& fq, hls::stream<beat_t>& ws, Params pp, hls::stream<row32f> res[TTM],
                 hls::stream<row32f>& bias_s, hls::stream<beat_t>& ow) {
  static beat_t Wm[TC][WD];
#pragma HLS ARRAY_PARTITION variable=Wm dim=1 complete
#pragma HLS BIND_STORAGE variable=Wm type=ram_t2p impl=bram
  static ap_uint<16> We[TC][WD];
#pragma HLS ARRAY_PARTITION variable=We dim=1 complete
  // TILE_P8 = 0: the W operand memory as one URAM array plus per-column registers (mu_step)
  constexpr int WDT = wd_of(ATT), ADT = ad_of(GEM);
  static beat_t Wu[TC * WDT];
#pragma HLS BIND_STORAGE variable=Wu type=ram_t2p impl=uram
  static ap_uint<16> WeU[TC * WDT];
#pragma HLS BIND_STORAGE variable=WeU type=ram_t2p impl=bram
  constexpr bool PMT = ATT && PM;
  static typename WcT<PMT>::t Wc[TC], Wn[TC];
#pragma HLS ARRAY_PARTITION variable=Wc complete
#pragma HLS ARRAY_PARTITION variable=Wn complete
  static ap_uint<16> Ec[TC], En[TC];
#pragma HLS ARRAY_PARTITION variable=Ec complete
#pragma HLS ARRAY_PARTITION variable=En complete
  static beat_t Wx[TC][2 * EB_MAX];
#pragma HLS ARRAY_PARTITION variable=Wx dim=1 complete
  static float Wbias[2][32];
#pragma HLS ARRAY_PARTITION variable=Wbias dim=0 complete
  static beat_t Am[TTM][ADT];
#pragma HLS ARRAY_PARTITION variable=Am dim=1 complete
#pragma HLS BIND_STORAGE variable=Am type=ram_t2p impl=uram
  static int8_t Ae[TTM][ADT];
#pragma HLS ARRAY_PARTITION variable=Ae dim=1 complete
  static beat_t Pa[TTM][3 * TQG];
#pragma HLS ARRAY_PARTITION variable=Pa dim=1 complete
  static int8_t Pae[TTM][3 * TQG];
#pragma HLS ARRAY_PARTITION variable=Pae dim=1 complete
  // TILE_P8M: the second 32-key half of each packed P row
  static beat_t Pb[TTM][3 * TQG];
#pragma HLS ARRAY_PARTITION variable=Pb dim=1 complete
  static int8_t Pbe[TTM][3 * TQG];
#pragma HLS ARRAY_PARTITION variable=Pbe dim=1 complete
  // raw scores of one key block (double buffered): per row bank i and lane k a small LUTRAM
  // addressed by (buffer, row group), so the softmax reads one address for all 64 lanes
  static float S[TTM][NL][2 * TQG];
#pragma HLS ARRAY_PARTITION variable=S dim=1 complete
#pragma HLS ARRAY_PARTITION variable=S dim=2 complete
#pragma HLS BIND_STORAGE variable=S type=ram_s2p impl=lutram
  static int Mx[QB];
  static float Lr[QB];
  static int dsh[3][QB];
#pragma HLS ARRAY_PARTITION variable=dsh complete dim=0
  static ap_int<16> dshm[TTM][3 * TQG];
#pragma HLS ARRAY_PARTITION variable=dshm dim=1 complete
#pragma HLS BIND_STORAGE variable=dshm type=ram_s2p impl=lutram
  static acc_t acc;
#pragma HLS ARRAY_PARTITION variable=acc dim=1 complete
#pragma HLS ARRAY_PARTITION variable=acc dim=2 complete
#pragma HLS ARRAY_PARTITION variable=acc dim=3 complete
#pragma HLS BIND_STORAGE variable=acc type=ram_s2p impl=bram
  hls::stream<row32f, GEM ? PEND : 2> pend[TTM];
#pragma HLS BIND_STORAGE variable=pend type=fifo impl=uram
  int occ[TTM];
  bool hv[TTM];
  row32f hreg[TTM];
#pragma HLS ARRAY_PARTITION variable=occ complete
#pragma HLS ARRAY_PARTITION variable=hv complete
#pragma HLS ARRAY_PARTITION variable=hreg complete
  for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
    occ[i] = 0; hv[i] = false;
  }
  static acc1_t acc1;
#pragma HLS ARRAY_PARTITION variable=acc1 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=acc1 dim=2 complete
#pragma HLS BIND_STORAGE variable=acc1 type=ram_s2p impl=bram
  // TILE_P8M: the packed P.V's second field (dim 2c' + 1)
  static acc1_t acc1b;
#pragma HLS ARRAY_PARTITION variable=acc1b dim=1 complete
#pragma HLS ARRAY_PARTITION variable=acc1b dim=2 complete
#pragma HLS BIND_STORAGE variable=acc1b type=ram_s2p impl=bram

  const bool gop = GEM && (!ATT || pp.op == OP_GEMM);
  const gemm::Params g = pp.g;
  const AParams p = pp.a;
  // GEMM geometry (gemm::compute)
  const int KB = g.K / BLK, EB = (KB + 63) / 64, NT = g.N / TN, tb = tile_beats(KB);
  const int ms = gop ? gemm::super_rows(g) : 1, nsup = gop ? (g.rows + ms - 1) / ms : 0;
  // attention geometry (tile_attn.h)
  // packed 8-bit attention: TILE_P8 (m8o, the old per-step path) or TILE_P8M (pmc)
  const bool m8 = (P8 || PMT) && !gop && p.p8 != 0 && (!PMT || (p.hd == 32 && p.n % 64 == 0));
  const bool m8o = P8 && m8, pmc = PMT && m8;
  const int HB = p.hd / BLK, nkb = p.n / BLK;
  const int nsb = m8 ? p.n / 64 : p.n / 32;
  const int nqb = (p.nq + QB - 1) / QB;
  const int njobs = gop ? nsup * NT : (p.h1 - p.h0) * nqb * (P8 ? nsb + 2 : 1);   // !P8: a job per query block

  Step st;
  st.mode = gop ? M_GEMM : M_ATTN; st.len = 0; st.KB = KB; st.mg_n = 16; st.rows = 0; st.cur = 0; st.tb = tb;
  st.nst = P8 ? 1 : nsb + 2;
  st.prolog = 0; st.pre = 0; st.ahalf = 0; st.a_fp32 = g.a_fp32; st.s = 0; st.nsb = nsb; st.HB = HB; st.nkb = nkb; st.qk_len = HB * TQG; st.m8 = m8;
  st.c64 = softmax_scale(p.hd) * 64.0f;

  if (gop) {   // first weight tile: blocking load
    int wr = 0, wo = 0;
    for (int c = 0; c < tb; ++c) {
#pragma HLS PIPELINE II=1
      beat_t w = ws.read();
      if (c < 2) {
        for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
          Wbias[0][16 * c + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
        }
      } else {
        if (wo < KB) {
          if (P8) Wm[wr][wo] = w;
          else Wu[wr * WDT + wo] = w;
        } else {
          Wx[wr][wo - KB] = w;
        }
        if (++wo == KB + EB) { wo = 0; ++wr; }
      }
    }
  }

  int cur = 0, js = 0, jt = 0;              // GEMM: buffer half, super-tile, column tile
  int rows = 0, mg_n = 16, ahalf = 0;
  int jh = p.h0, jq = 0, jst = 0;           // attention: head, query block, step
  AState as;
  as.x = 0;
  as.pv = false;
  as.pin = 0;
  if (gop) a_init(as, g, 0, ms, nsup);
  else as.left = false;
  for (int j = 0; j < njobs; ++j) {
    // ---- loads before this job, in one loop with one input converter and one quantiser:
    // GEMM (first column tile of a super-tile): the rest of A super-tile js; attention: K and
    // V^T of the head (first step of its first query block), Q rows of the block (first step)
    const int per = g.a_fp32 ? 2 : 1;
    const int nA = (gop && jt == 0 && as.left) ? (KB - as.kb) * (as.mgn * TTM * per) - as.re : 0;
    const bool kv = !gop && jq == 0 && jst == 0;
    const int nK = kv ? HB * p.n : 0;
    const int nV = kv ? HB * nkb * 2 * BLK : 0;
    const int nQ = (!gop && jst == 0) ? HB * QB : 0;
    const int nvq = (p.nq - jq * QB) < QB ? (p.nq - jq * QB) : QB;
    {
      int kb_ = 0, ki = 0;                    // K: block column, key
      int vb = 0, vkb = 0, vst = 0;           // V: block column, key block, step (32 in, 32 out)
      int qb_ = 0, qr = 0;                    // Q: block column, row
      beat_t kprev = 0;
      int pe0 = 0;
      // TILE_P8M: the first 32 keys of each 64 (low bytes), paired with keys + 32; V^T: dim 2c'
      ap_uint<256> kbuf[32];
      ap_uint<8> kbe[32];
#pragma HLS BIND_STORAGE variable=kbuf type=ram_s2p impl=lutram
#pragma HLS BIND_STORAGE variable=kbe type=ram_s2p impl=lutram
#pragma HLS DEPENDENCE variable=kbuf type=inter false
#pragma HLS DEPENDENCE variable=kbe type=inter false
      ap_uint<16> sr[BLK][BLK];               // V transposer: sr[column][key]
#pragma HLS ARRAY_PARTITION variable=sr dim=0 complete
      for (int t = 0; t < nA + nK + nV + nQ; ++t) {
#pragma HLS PIPELINE II=1 style=frp
        const int md = t < nA ? 0 : t < nA + nK ? 1 : t < nA + nK + nV ? 2 : 3;
        const int ar = g.a_fp32 ? (as.re >> 1) : as.re, ae = g.a_fp32 ? (as.re & 1) : 0;
        bool rd;
        if (md == 0) rd = ar < as.rows;
        else if (md == 1) rd = true;
        else if (md == 2) rd = vst < BLK;
        else rd = qr < nvq;
        beat_t in = 0;
        if (rd) in = fq.read();
        // V transposer: 32 key beats in, then 32 column beats out
        beat_t col16;
        for (int i = 0; i < BLK; ++i) {
#pragma HLS UNROLL
          col16.range(16 * i + 15, 16 * i) = sr[0][i];
        }
        if (md == 2) {
          if (vst < BLK) {
            for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
              for (int i = 0; i < BLK - 1; ++i) {
#pragma HLS UNROLL
                sr[k][i] = sr[k][i + 1];
              }
              sr[k][BLK - 1] = (uint16_t)in.range(16 * k + 15, 16 * k);
            }
          } else {
            for (int r = 0; r < BLK - 1; ++r) {
#pragma HLS UNROLL
              for (int i = 0; i < BLK; ++i) {
#pragma HLS UNROLL
                sr[r][i] = sr[r + 1][i];
              }
            }
          }
        }
        // FP32 values of the block to quantise
        if (md == 0 && ar < as.rows) as.x = in;
        const beat_t src = md == 2 ? col16 : md == 0 ? as.x : in;
        float x[BLK];
#pragma HLS ARRAY_PARTITION variable=x complete
        for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
          const float h = arith::f16_to_f32((uint16_t)src.range(16 * k + 15, 16 * k));
          if (md == 0 && g.a_fp32) {
            if ((k >> 4) == ae) as.xf[k] = arith::u2f((uint32_t)as.x.range(32 * (k & 15) + 31, 32 * (k & 15)));
            x[k] = as.xf[k];
          } else {
            x[k] = h;
          }
        }
        // the shared quantiser: 8-bit for the packed attention operands, else MBITS
        const bool q8 = md != 0 && m8;
        uint32_t amax = 0;
        for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
          const uint32_t av_ = arith::f2u(x[k]) & 0x7fffffffu;
          if (av_ > amax) amax = av_;
        }
        const int ex = arith::ilog2(arith::u2f(amax));
        beat_t qv;
        for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
          qv.range(16 * k + 15, 16 * k) = (ap_int<16>)(q8 ? arith::quant_mant<8>(x[k], ex) : arith::quant_mant<MBITS>(x[k], ex));
        }
        // destinations and counters
        if (md == 0) {
          if (ae == per - 1) {
            const int a = as.half * AH + (ar / TTM) * KB + as.kb;
            Am[ar % TTM][a] = qv;
            Ae[ar % TTM][a] = (int8_t)ex;
          }
          if (++as.re == as.mgn * TTM * per) { as.re = 0; if (++as.kb == KB) as.left = false; }
        } else if (md == 1) {
          if (pmc) {
            const int c = ki & 31, a = WK0 + (ki >> 6);
            ap_uint<256> lb = 0;
            for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
              lb.range(8 * k + 7, 8 * k) = qv.range(16 * k + 7, 16 * k);
            }
            if ((ki & 32) == 0) {
              kbuf[c] = lb;
              kbe[c] = (ap_uint<8>)ex;
            } else {
              const ap_uint<256> l0 = kbuf[c];
              beat_t pk;
              for (int k = 0; k < BLK; ++k) {
#pragma HLS UNROLL
                pk.range(16 * k + 7, 16 * k) = l0.range(8 * k + 7, 8 * k);
                pk.range(16 * k + 15, 16 * k + 8) = qv.range(16 * k + 7, 16 * k);
              }
              Wu[c * WDT + a] = pk;
              WeU[c * WDT + a] = (ap_uint<16>)(((ap_uint<16>)(ap_uint<8>)ex << 8) | kbe[c]);
            }
          } else if (m8o) {
            if (ki & 1) {
              const int c = (ki & 63) >> 1, a = WK0 + (ki >> 6);
              Wm[c][a] = pack_bytes(kprev, qv);
              We[c][a] = (ap_uint<16>)(((ap_uint<16>)(ap_uint<8>)ex << 8) | (ap_uint<8>)pe0);
            }
            kprev = qv;
            pe0 = ex;
          } else {
            const int c = ki & 31, a = WK0 + (ki >> 5) * HB + kb_;
            if (P8) {
              Wm[c][a] = qv;
              We[c][a] = (ap_uint<16>)(ap_uint<8>)ex;
            } else {
              Wu[c * WDT + a] = qv;
              WeU[c * WDT + a] = (ap_uint<16>)(ap_uint<8>)ex;
            }
          }
          if (++ki == p.n) { ki = 0; ++kb_; }
        } else if (md == 2) {
          if (vst >= BLK) {
            const int col = vb * BLK + (vst - BLK);
            if (pmc) {
              // dims (2c', 2c' + 1) of 32-key block vkb -> column c' + 16 (vkb & 1), step vkb / 2
              if ((col & 1) == 0) {
                kprev = qv;
                pe0 = ex;
              } else {
                const int c = (col >> 1) + 16 * (vkb & 1), a = WV0 + (vkb >> 1);
                Wu[c * WDT + a] = pack_bytes(kprev, qv);
                WeU[c * WDT + a] = (ap_uint<16>)(((ap_uint<16>)(ap_uint<8>)ex << 8) | (ap_uint<8>)pe0);
              }
            } else if (m8o) {
              const int a = AV0 + (col >> 1) * nkb + vkb;
              Am[col & 1][a] = qv;
              Ae[col & 1][a] = (int8_t)ex;
            } else {
              const int a = WV0 + (col >> 5) * nkb + vkb;
              if (P8) {
                Wm[col & 31][a] = qv;
                We[col & 31][a] = (ap_uint<16>)(ap_uint<8>)ex;
              } else {
                Wu[(col & 31) * WDT + a] = qv;
                WeU[(col & 31) * WDT + a] = (ap_uint<16>)(ap_uint<8>)ex;
              }
            }
          }
          if (++vst == 2 * BLK) { vst = 0; if (++vkb == nkb) { vkb = 0; ++vb; } }
        } else {
          const int a = AQ0 + (qr >> 1) * HB + qb_;
          const bool ok = qr < nvq;
          Am[qr & 1][a] = ok ? qv : (beat_t)0;
          Ae[qr & 1][a] = (int8_t)(ok ? ex : arith::EXP_NONE);
          if (++qr == QB) { qr = 0; ++qb_; }
        }
      }
    }
    if (gop) {
      if (jt == 0) {
        rows = as.rows;
        mg_n = as.mgn;
        ahalf = as.half;
        a_init(as, g, js + 1, ms, nsup);
      }
      row32f bias;
      for (int k = 0; k < 32; ++k) {
#pragma HLS UNROLL
        bias.v[k] = Wbias[cur][k];
      }
      bias_s.write(bias);
      st.len = KB * mg_n; st.mg_n = mg_n; st.rows = rows; st.cur = cur; st.ahalf = ahalf;
      st.pre = !((js == nsup - 1) && (jt == NT - 1));
      // room in pend for this job's rows (normally there already is: the epilogue is faster)
      if (!P8) rq_drain(pend, res, occ, hv, hreg, PEND - (rows + 1) / 2);
    } else {
      st.s = jst;
      st.prolog = jq == 0 && jst == 0;     // K / V of a new head: W block 0 not preloaded
    }

    mu_step<ATT, GEM, FAB>(st, Wm, We, Wx, Wbias, Am, Ae, Pa, Pae, Pb, Pbe, S, Mx, Lr, dsh, dshm, acc, acc1, acc1b, ws, res, fq, as, Wu,
                           WeU, Wc, Wn, Ec, En, pend, occ, hv, hreg);

    if (!gop && (!P8 || jst == nsb + 1)) {
      // ---- output of query block jq: O * (1 / l), FP16 row beats
      const int nv = (p.nq - jq * QB) < QB ? (p.nq - jq * QB) : QB;
      // 1 / l per row. TILE_P8 = 0 reads one row per cycle: a LUTRAM (a fully partitioned
      // array indexed by the row became a 64-way multiplexer register with 48 unroutable pins
      // in the U55C proxy place and route); p8 reads 64 rows at once (registers).
      // TILE_P8 = 0: ILG LUTRAM copies, one per group of TC / ILG lanes. With one copy, synthesis
      // merged the 32 lanes' equal multiplier input registers into one register driving all 32
      // fabric multipliers across the tile (the worst X6u path).
      static const int ILG = 8;
      float il[QB];
      float ilg[ILG][QB];
#if TILE_P8
#pragma HLS ARRAY_PARTITION variable=il complete
#else
#pragma HLS ARRAY_PARTITION variable=ilg complete dim=1
#pragma HLS BIND_STORAGE variable=ilg type=ram_s2p impl=lutram
#endif
      for (int r = 0; r < QB; ++r) {
#pragma HLS PIPELINE II=1
        const float v = 1.0f / Lr[r];
        if (P8) il[r] = v;
        else
          for (int g = 0; g < ILG; ++g) {
#pragma HLS UNROLL
            ilg[g][r] = v;
          }
      }
      // One loop, 64 multiplier lanes (i, c). 16-bit: HB x nv row beats, lane (r & 1, c) gives
      // column 32 ct + c of row r. p8: acc[i][c][q][OACC0 / 2 + mg'] = O(query 2c + q, column
      // 2 mg' + i): TQG fill steps shift two columns into each row register of parity q (no
      // wide multiplexers), then the rows are shifted out one per cycle.
      ap_uint<512> tr[QB];
#pragma HLS ARRAY_PARTITION variable=tr complete
      const int nfill = m8o ? TQG : 0;
      const int nout = m8o ? nv : HB * nv;
      int ct = 0, ro = 0;
      for (int t = 0; t < nfill + nout; ++t) {
#pragma HLS PIPELINE II=1 style=frp
        const bool fill = t < nfill;
        const int mgp = t >> 1, q = t & 1;
        const int i16 = ro & 1, a16 = OACC0 + ct * TQG + (ro >> 1);
        ap_uint<16> h[TTM][TC];
#pragma HLS ARRAY_PARTITION variable=h complete dim=0
        if (P8) {
          for (int c = 0; c < TC; ++c)
            for (int i = 0; i < TTM; ++i) {
#pragma HLS UNROLL
              const float o = m8o ? acc[i][c][q][(OACC0 >> 1) + mgp] : acc[i][c][a16 & 1][a16 >> 1];
              const float sc = m8o ? il[2 * c + q] : il[ro];
              h[i][c] = arith::f32_to_f16(arith::fmul_b<FAB>(o, sc));
            }
        } else {                     // 16-bit only: 32 lanes (the PE row of row ro)
          for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
            float o = acc1[i16][c][a16];
            if (PMT) {
              // packed: dim c = 2c' + f is field f of columns c' (first 32-key half) and c' + 16
              const int cp = c >> 1;
              const float f0 = (c & 1) ? acc1b[i16][cp][a16] : acc1[i16][cp][a16];
              const float f1 = (c & 1) ? acc1b[i16][cp + 16][a16] : acc1[i16][cp + 16][a16];
              const float sum = arith::fadd_b<false>(f0, f1);
              if (pmc) o = sum;
            }
            h[i16][c] = arith::f32_to_f16(arith::fmul_b<FAB && !TILE_OUT_DSP>(o, ilg[c / (TC / ILG)][ro]));
          }
        }
        if (m8o && fill) {
          for (int rr = 0; rr < QB; ++rr) {
#pragma HLS UNROLL
            if ((rr & 1) == q) tr[rr] = (h[1][rr >> 1], h[0][rr >> 1], (ap_uint<480>)tr[rr].range(511, 32));
          }
        } else if (m8o) {
          ow.write(tr[0]);
          for (int rr = 0; rr < QB - 1; ++rr) {
#pragma HLS UNROLL
            tr[rr] = tr[rr + 1];
          }
        } else {
          beat_t o;
          for (int c = 0; c < TC; ++c) {
#pragma HLS UNROLL
            o.range(16 * c + 15, 16 * c) = h[i16][c];
          }
          ow.write(o);
          if (++ro == nv) { ro = 0; ++ct; }
        }
      }
    }

    if (gop) {
      cur ^= 1;
      if (++jt == NT) { jt = 0; ++js; }
    } else {
      if (!P8 || ++jst == nsb + 2) { jst = 0; if (++jq == nqb) { jq = 0; ++jh; } }
    }
  }
  if (GEM && !P8) rq_drain(pend, res, occ, hv, hreg, 0);   // the remaining results
}

// ---------------------------------------------------------------- HBM side
// A operand: the GEMM A super-tiles (gemm::a_fetch), or per head the K and V blocks and per
// query block its Q rows (tile_attn.h fetch)
template <bool GEM>
static void a_fetch(const beat_t* A, Params pp, hls::stream<beat_t>& fq) {
  if (GEM && pp.op == OP_GEMM) {
    gemm::a_fetch(A, pp.g, fq);
    return;
  }
  const AParams p = pp.a;
  const int HB = p.hd / BLK, cbk = p.d / BLK, cbv = 2 * p.d / BLK;
  const int nqb = (p.nq + QB - 1) / QB;
  for (int h = p.h0; h < p.h1; ++h) {
    for (int b = 0; b < HB; ++b)
      for (int j = 0; j < p.n; ++j) {
#pragma HLS PIPELINE II=1
        fq.write(A[(size_t)(cbk + h * HB + b) * p.rows_alloc + j]);
      }
    for (int b = 0; b < HB; ++b)
      for (int j = 0; j < p.n; ++j) {
#pragma HLS PIPELINE II=1
        fq.write(A[(size_t)(cbv + h * HB + b) * p.rows_alloc + j]);
      }
    for (int qb = 0; qb < nqb; ++qb)
      for (int b = 0; b < HB; ++b) {
        const int nv = (p.nq - qb * QB) < QB ? (p.nq - qb * QB) : QB;
        const size_t base = (size_t)(h * HB + b) * p.rows_alloc + p.q0 + qb * QB;
        for (int r = 0; r < nv; ++r) {
#pragma HLS PIPELINE II=1
          fq.write(A[base + r]);
        }
      }
  }
}

template <bool GEM>
static void w_fetch(const beat_t* W, Params pp, hls::stream<beat_t>& wraw) {
  if (GEM && pp.op == OP_GEMM) gemm::w_fetch(W, pp.g, wraw);
}
template <bool GEM>
static void w_reader(hls::stream<beat_t>& wraw, Params pp, hls::stream<beat_t>& ws) {
  if (GEM && pp.op == OP_GEMM) gemm::w_reader(wraw, pp.g, ws);
}
template <bool GEM>
static void r_reader(const beat_t* resid, Params pp, hls::stream<beat_t>& oldq, hls::stream<int>& posq) {
  if (GEM && pp.op == OP_GEMM) gemm::r_reader(resid, pp.g, oldq, posq);
}
template <bool FAB>
inline float tree8_b(const float* v) {
#pragma HLS INLINE
  using arith::fadd_b;
  return fadd_b<FAB>(fadd_b<FAB>(fadd_b<FAB>(v[0], v[1]), fadd_b<FAB>(v[2], v[3])),
                     fadd_b<FAB>(fadd_b<FAB>(v[4], v[5]), fadd_b<FAB>(v[6], v[7])));
}

// GEMM epilogue (gemm::epi_math) with the LayerNorm statistics of this tile's columns: per row
// the sums of z and z^2 over its column tiles in column order (per tile four 8-lane trees,
// (q0 + q1) + (q2 + q3)), as spec_model row_stats_range; after each super-tile one beat per 8
// rows, (s1, s2) per row, to the writer (statq).
template <int ID, bool FAB, bool GEM = true>
static void epi(Params pp, hls::stream<row32f> res[TTM], hls::stream<row32f>& bias_s, hls::stream<beat_t>& oldq,
                hls::stream<int>& posq, hls::stream<beat_t>& outq, hls::stream<beat_t>& statq) {
  if (!GEM || pp.op != OP_GEMM) return;
  const gemm::Params p = pp.g;
  static float s1[MS_MAX], s2[MS_MAX];
  const int NT = p.N / TN;
  const int ms = gemm::super_rows(p), nsup = (p.rows + ms - 1) / ms;
  const bool f16 = (p.mode == EPI_F16 || p.mode == EPI_GELU_F16 || p.mode == EPI_ROPE_F16);
  const bool rope = (p.mode == EPI_ROPE_F16);
  const bool st = pp.sto && (p.mode == EPI_RESID || p.mode == EPI_F32_BLK);
  const int rv = p.hd == 64 ? 0 : 1, sw = p.hd == 64 ? 20 : 10;
  const int EL = gemm::EL;
  uint64_t rcs[gemm::EL][640];
#pragma HLS ARRAY_PARTITION variable=rcs dim=1 complete
  if (rope)
    for (int i = 0; i < 640; ++i) {
#pragma HLS PIPELINE II=1
      const uint64_t v = ROPE_CS[i / 320][i % 320];
      for (int l = 0; l < EL; ++l) {
#pragma HLS UNROLL
        rcs[l][i] = v;
      }
    }
  for (int s = 0; s < nsup; ++s) {
    const int r0 = s * ms, rows = (p.rows - r0) < ms ? (p.rows - r0) : ms;
    int seg = 0, tl = 0;
    for (int t = 0; t < NT; ++t) {
      const int ab = p.oseg[seg] + tl;      // absolute output column block
      if (++tl == p.seg_n[seg < 2 ? seg : 2]) { tl = 0; ++seg; }
      row32f bias = bias_s.read();
      const bool rot_tile = rope && 32 * ab < 2 * p.d;
      row32f v;
      int pos = 0;
      beat_t old = 0;
      ap_uint<512> acc16 = 0;
      ap_uint<256> prev = 0;
      float ps0 = 0, ps1 = 0, ps2 = 0, pq0 = 0, pq1 = 0, pq2 = 0;
      for (int rq = 0; rq < 4 * rows; ++rq) {
#pragma HLS PIPELINE II=1 style=frp
#pragma HLS DEPENDENCE variable=s1 type=inter false
#pragma HLS DEPENDENCE variable=s2 type=inter false
        const int r = rq >> 2, q = rq & 3;
        if (q == 0) {
          v = res[r % TTM].read();
          if (rope) pos = posq.read();
        }
        if (p.mode == EPI_RESID && (q & 1) == 0) old = oldq.read();
#ifdef GELU_LIN
        float y[gemm::EL];
        for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
          y[k] = arith::fadd_b<FAB>(v.v[EL * q + k], bias.v[EL * q + k]);
        }
        // GELU_LIN: one datapath per lane (2 multipliers, 4 adders) shared by the mutually exclusive
        // modes, same operations in the same order as each mode alone (bit-identical): GELU
        // (arith::gelu_b), RoPE y c + rot sn, residual z = y + old with z z for the row statistics.
        // Pass-through is a select, never "+ 0" (that would turn -0 into +0).
        float zr[gemm::EL], zqq[gemm::EL];
        {
          const int pc[4] = {pos >> 8, (pos >> 4) & 15, pos & 15, 0};
          const bool G = p.mode == EPI_GELU_F16, Z = p.mode == EPI_RESID;
          float yo[gemm::EL];
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            const float yk = y[k];
            const float rot = (k & 1) ? y[k - 1] : arith::fneg(y[k + 1]);
            const int dh = (32 * ab + EL * q + k) & (p.hd - 1);
            int ra, rf;
            gemm::rope_lane(dh, sw, ra, rf);
            const uint64_t cs = rcs[k][rv * 320 + rf * 32 + pc[ra]];
            const float c = arith::u2f((uint32_t)(cs >> 32)), sn = arith::u2f((uint32_t)cs);
            const bool R = rot_tile && ra < 3;
            const float a = yk < 0 ? arith::fneg(yk) : yk;
            int sg = arith::f2i_trunc(arith::ldexp_flush(a, 6));
            if (sg > 255) sg = 255;
            const float sf = arith::ldexp_flush((float)sg, -6);
            const float oldk = arith::u2f((uint32_t)old.range(32 * (EL * (q & 1) + k) + 31, 32 * (EL * (q & 1) + k)));
            const float s0 = arith::fadd_b<FAB>(G ? a : yk, G ? arith::fneg(sf) : oldk);   // GELU u = a - s/64; RESID z = y + old
            const float m1 = arith::fmul_b<FAB>(G ? PHI_COEF[sg][1] : R ? yk : s0, G ? s0 : R ? c : s0);  // c1 u | y c | z z
            const float a1 = arith::fadd_b<FAB>(PHI_COEF[sg][0], m1);                       // GELU Phi(a)
            const float phs = a >= 4.0f ? 1.0f : a1;
            const float s1 = arith::fadd_b<FAB>(1.0f, arith::fneg(phs));                    // GELU 1 - Phi(a)
            const float phx = yk < 0 ? s1 : phs;
            const float m2 = arith::fmul_b<FAB>(G ? yk : rot, G ? phx : sn);                // x Phi | rot sn
            const float a2 = arith::fadd_b<FAB>(m1, m2);                                    // RoPE y c + rot sn
            yo[k] = G ? m2 : R ? a2 : yk;
            zr[k] = Z ? s0 : yk;
            zqq[k] = m1;
          }
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            y[k] = yo[k];
          }
        }
#else
        float y[gemm::EL];
        for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
          y[k] = arith::fadd_b<FAB>(v.v[EL * q + k], bias.v[EL * q + k]);
          if (p.mode == EPI_GELU_F16) y[k] = arith::gelu_b<FAB>(y[k]);
        }
        if (rot_tile) {
          const int pc[4] = {pos >> 8, (pos >> 4) & 15, pos & 15, 0};
          float z[gemm::EL];
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            const int dh = (32 * ab + EL * q + k) & (p.hd - 1);
            int a, f;
            gemm::rope_lane(dh, sw, a, f);
            const uint64_t cs = rcs[k][rv * 320 + f * 32 + pc[a]];
            const float c = arith::u2f((uint32_t)(cs >> 32)), sn = arith::u2f((uint32_t)cs);
            const float rot = (k & 1) ? y[k - 1] : -y[k + 1];
            z[k] = a < 3 ? arith::fadd_b<FAB>(arith::fmul_b<FAB>(y[k], c), arith::fmul_b<FAB>(rot, sn)) : y[k];
          }
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            y[k] = z[k];
          }
        }
#endif
        if (f16) {
          ap_uint<128> hq;
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
            hq.range(16 * k + 15, 16 * k) = arith::f32_to_f16(y[k]);
          }
          acc16 = (hq, (ap_uint<384>)acc16.range(511, 128));
          if (q == 3) outq.write(acc16);
        } else {
          ap_uint<256> hb;
          float zs[gemm::EL], zq[gemm::EL];
          for (int k = 0; k < EL; ++k) {
#pragma HLS UNROLL
#ifdef GELU_LIN
            const float z = zr[k];
            hb.range(32 * k + 31, 32 * k) = arith::f2u(z);
            zs[k] = z;
            zq[k] = zqq[k];
#else
            float z = y[k];
            if (p.mode == EPI_RESID) z = arith::fadd_b<FAB>(z, arith::u2f((uint32_t)old.range(32 * (EL * (q & 1) + k) + 31, 32 * (EL * (q & 1) + k))));
            hb.range(32 * k + 31, 32 * k) = arith::f2u(z);
            zs[k] = z;
            zq[k] = arith::fmul_b<FAB>(z, z);
#endif
          }
          if (q & 1) outq.write((hb, prev));
          prev = hb;
          if (st) {
            const float s8 = tree8_b<FAB>(zs), q8 = tree8_b<FAB>(zq);
            if (q == 0) { ps0 = s8; pq0 = q8; }
            if (q == 1) { ps1 = s8; pq1 = q8; }
            if (q == 2) { ps2 = s8; pq2 = q8; }
            if (q == 3) {
              const float b1 = arith::fadd_b<FAB>(arith::fadd_b<FAB>(ps0, ps1), arith::fadd_b<FAB>(ps2, s8));
              const float b2 = arith::fadd_b<FAB>(arith::fadd_b<FAB>(pq0, pq1), arith::fadd_b<FAB>(pq2, q8));
              const float o1 = s1[r], o2 = s2[r];
              s1[r] = t == 0 ? b1 : arith::fadd_b<FAB>(o1, b1);
              s2[r] = t == 0 ? b2 : arith::fadd_b<FAB>(o2, b2);
            }
          }
        }
      }
    }
    if (st)
      for (int b = 0; b < (rows + 7) / 8; ++b) {
#pragma HLS PIPELINE II=1
        beat_t w;
        for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
          w.range(64 * k + 31, 64 * k) = arith::f2u(s1[8 * b + k]);
          w.range(64 * k + 63, 64 * k + 32) = arith::f2u(s2[8 * b + k]);
        }
        statq.write(w);
      }
  }
}

// GEMM: gemm::o_writer, then after each super-tile its statistics beats (rows stat_r0 + r0 ..,
// 8 per beat) at `sto`. Attention: the output rows of each head and query block.
template <bool GEM>
static void writer(beat_t* out, beat_t* sto, Params pp, hls::stream<beat_t>& outq, hls::stream<beat_t>& statq,
                   hls::stream<beat_t>& ow) {
  if (GEM && pp.op == OP_GEMM) {
    const gemm::Params p = pp.g;
    const int NT = p.N / TN;
    const int ms = gemm::super_rows(p), nsup = (p.rows + ms - 1) / ms;
    const bool f16 = (p.mode == EPI_F16 || p.mode == EPI_GELU_F16 || p.mode == EPI_ROPE_F16);
    const bool st = pp.sto && (p.mode == EPI_RESID || p.mode == EPI_F32_BLK);
    for (int s = 0; s < nsup; ++s) {
      const int r0 = s * ms, rows = (p.rows - r0) < ms ? (p.rows - r0) : ms;
      int seg = 0, tl = 0;
      for (int t = 0; t < NT; ++t) {
        const int ab = p.oseg[seg] + tl;
        if (++tl == p.seg_n[seg < 2 ? seg : 2]) { tl = 0; ++seg; }
        if (f16) {
          for (int r = 0; r < rows; ++r) {
#pragma HLS PIPELINE II=1
            out[(size_t)ab * p.out_rows_alloc + r0 + r] = outq.read();
          }
        } else if (p.mode == EPI_RESID || p.mode == EPI_F32_BLK) {
          for (int i = 0; i < 2 * rows; ++i) {
#pragma HLS PIPELINE II=1
            out[2 * ((size_t)ab * p.out_rows_alloc + r0) + i] = outq.read();
          }
        } else {
          for (int i = 0; i < 2 * rows; ++i) {
#pragma HLS PIPELINE II=1
            out[((size_t)(r0 + (i >> 1)) * p.out_ld + (size_t)ab * 32) / 16 + (i & 1)] = outq.read();
          }
        }
      }
      if (st) {
        const size_t sb = (size_t)(p.stat_r0 + r0) / 8;
        for (int b = 0; b < (rows + 7) / 8; ++b) {
#pragma HLS PIPELINE II=1
          sto[sb + b] = statq.read();
        }
        if (pp.zoff != 0)
          for (int b = 0; b < (rows + 7) / 8; ++b) {
#pragma HLS PIPELINE II=1
            sto[(long long)sb + pp.zoff + b] = 0;
          }
      }
    }
    return;
  }
  const AParams p = pp.a;
  const int HB = p.hd / BLK, nqb = (p.nq + QB - 1) / QB;
  for (int h = p.h0; h < p.h1; ++h)
    for (int qb = 0; qb < nqb; ++qb) {
      const int nv = (p.nq - qb * QB) < QB ? (p.nq - qb * QB) : QB;
      for (int b = 0; b < HB; ++b) {
        const size_t base = (size_t)(h * HB + b) * p.out_rows_alloc + qb * QB;
        for (int r = 0; r < nv; ++r) {
#pragma HLS PIPELINE II=1
          out[base + r] = ow.read();
        }
      }
    }
}

// ATT = false: GEMM-only tile (the three-tile kernel's SLR1 tile when TILE1_ATT = 0)
// ATT / GEM: attention / GEMM hardware present (GEMM-only and attention-only tiles)
// FAB: fabric FP32 in the matrix unit; FABE: in the GEMM epilogue (default: the same)
template <int ID, bool ATT = true, bool FAB = false, bool GEM = true, bool FABE = FAB>
static void run(const beat_t* A, const beat_t* W, const beat_t* resid, beat_t* out, beat_t* sto, Params pp) {
#pragma HLS DATAFLOW
  hls::stream<beat_t, 64> ws("ws");
  hls::stream<beat_t, 128> wraw("wraw"), fq("fq");
  hls::stream<row32f, GEM ? (P8 ? MS_MAX / TM : 32) : 2> res[TTM];   // !P8: core buffers them (pend)
  hls::stream<row32f, 4> bias_s("bias_s");
  hls::stream<beat_t, 64> oldq("oldq"), outq("outq");
  hls::stream<beat_t, 128> ow("ow");
  hls::stream<int, 64> posq("posq");
  hls::stream<beat_t, 64> statq("statq");
  w_fetch<GEM>(W, pp, wraw);
  w_reader<GEM>(wraw, pp, ws);
  a_fetch<GEM>(A, pp, fq);
  core<ID, ATT, GEM, FAB>(fq, ws, pp, res, bias_s, ow);
  r_reader<GEM>(resid, pp, oldq, posq);
  epi<ID, FABE, GEM>(pp, res, bias_s, oldq, posq, outq, statq);
  writer<GEM>(out, sto, pp, outq, statq, ow);
}

// ---------------------------------------------------------------- LayerNorm (one pass)
// Rows of a LayerNorm with the statistics the GEMM epilogues of the three tiles left in HBM:
// region k at st + k R_STAT beats, 8 rows per beat, (s1, s2) per row. Sums (P0 + P1) + P2,
// mean = s1 / d, var = max(0, s2 / d - mean^2) (spec_model layernorm with --split3), then the
// output pass of units::layernorm (FP16 blocked, and FP32 row-major when write32).
static const int R_STAT = units::ROWS_MAX / 8;

// output pass (units::ln_norm with the FP operations bound by FAB)
template <bool FAB>
static void ln_norm_b(hls::stream<beat_t>& xs, const float g[units::DMAX], const float b[units::DMAX],
                      const float mean[units::ROWS_MAX], const float inv[units::ROWS_MAX], units::LnParams p,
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
        using arith::fmul_b; using arith::fadd_b; using arith::fsub_b;
        hb.range(16 * k + 15, 16 * k) =
            arith::f32_to_f16(fadd_b<FAB>(fmul_b<FAB>(fmul_b<FAB>(fsub_b<FAB>(v, mean[r]), inv[r]), g[c]), b[c]));
      }
      if (h == 1) os.write((hb, prev));
      prev = hb;
    }
  }
}

template <bool FAB>
static void ln_out_b(const beat_t* x, beat_t* out16, const float g[units::DMAX], const float b[units::DMAX],
                     const float mean[units::ROWS_MAX], const float inv[units::ROWS_MAX], units::LnParams p) {
#pragma HLS DATAFLOW
  hls::stream<beat_t, 128> xs("ln_xs");
  hls::stream<beat_t, 64> os("ln_os");
  units::ln_rd(x, p, xs);
  ln_norm_b<FAB>(xs, g, b, mean, inv, p, os);
  units::ln_wr(out16, p, os);
}

// GM: the tiles whose GEMM epilogues hold statistics (bit k: region k), summed in tile order
template <int ID, bool FAB = false, int GM = 7>
static void layernorm(const beat_t* x, const beat_t* gb, beat_t* out16, beat_t* out32, const beat_t* st,
                      units::LnParams p) {
  static float g[units::DMAX], b[units::DMAX];
#pragma HLS ARRAY_PARTITION variable=g cyclic factor=16
#pragma HLS ARRAY_PARTITION variable=b cyclic factor=16
  static float a1[units::ROWS_MAX], a2[units::ROWS_MAX], mean[units::ROWS_MAX], inv[units::ROWS_MAX];
#pragma HLS ARRAY_PARTITION variable=a1 cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=a2 cyclic factor=8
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
  const int nb = (p.rows + 7) / 8;
  const int t_first = (GM & 1) ? 0 : (GM & 2) ? 1 : 2;
  for (int t = 0; t < 3; ++t)
    for (int i = 0; i < (((GM >> t) & 1) ? nb : 0); ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=a1 type=inter false
#pragma HLS DEPENDENCE variable=a2 type=inter false
      const beat_t w = st[(size_t)t * R_STAT + p.stat_r0 / 8 + i];
      for (int j = 0; j < 8; ++j) {
#pragma HLS UNROLL
        const int r = 8 * i + j;
        const float v1 = arith::u2f((uint32_t)w.range(64 * j + 31, 64 * j));
        const float v2 = arith::u2f((uint32_t)w.range(64 * j + 63, 64 * j + 32));
        a1[r] = t == t_first ? v1 : arith::fadd_b<FAB>(a1[r], v1);
        a2[r] = t == t_first ? v2 : arith::fadd_b<FAB>(a2[r], v2);
      }
    }
  for (int r = 0; r < p.rows; ++r) {
#pragma HLS PIPELINE II=1
    const float m = a1[r] / (float)p.d;
    float v = arith::fsub_b<FAB>(a2[r] / (float)p.d, arith::fmul_b<FAB>(m, m));
    if (v < 0.0f) v = 0.0f;
    mean[r] = m;
#ifndef __SYNTHESIS__
    inv[r] = 1.0f / std::sqrt(v + 1e-6f);
#else
    inv[r] = 1.0f / hls::sqrt(v + 1e-6f);
#endif
  }
  ln_out_b<FAB>(x, out16, g, b, mean, inv, p);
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
          using arith::fmul_b; using arith::fadd_b; using arith::fsub_b;
          o32.range(32 * k + 31, 32 * k) =
              arith::f2u(fadd_b<FAB>(fmul_b<FAB>(fmul_b<FAB>(fsub_b<FAB>(v, mean[r]), inv[r]), g[c]), b[c]));
        }
        out32[((size_t)r * p.d + cb * BLK) / 16 + h] = o32;
      }
}

// Statistics of the mask-token rows (all equal): each tile's partial sums of the 384-value
// token over its column tiles (split as the GEMMs: 4 / 4 / 4), in the epilogue's order,
// written for rows r0 .. r0 + n - 1 of all three regions.
template <int GM = 7>
static void fill_stats(const beat_t* v, beat_t* st, int r0, int n) {
  const int NG = (GM & 1) + ((GM >> 1) & 1) + ((GM >> 2) & 1);
  float tok[384];
#pragma HLS ARRAY_PARTITION variable=tok cyclic factor=16
  for (int i = 0; i < 24; ++i) {
#pragma HLS PIPELINE II=1
    const beat_t w = v[i];
    for (int k = 0; k < 16; ++k) {
#pragma HLS UNROLL
      tok[16 * i + k] = arith::u2f((uint32_t)w.range(32 * k + 31, 32 * k));
    }
  }
  float p1[3], p2[3];
  int kg = 0, t0 = 0, tn = 12 / NG + (0 < 12 % NG ? 1 : 0);   // GEMM tile kg owns tiles [t0, t0 + tn)
  for (int t = 0; t < 12; ++t) {
#pragma HLS PIPELINE off
    if (t == t0 + tn) { t0 += tn; ++kg; tn = 12 / NG + (kg < 12 % NG ? 1 : 0); }
    float qs[4], qq[4];
    for (int q = 0; q < 4; ++q) {
      float zs[8], zq[8];
      for (int k = 0; k < 8; ++k) { zs[k] = tok[32 * t + 8 * q + k]; zq[k] = zs[k] * zs[k]; }
      qs[q] = tree8(zs);
      qq[q] = tree8(zq);
    }
    const float b1 = (qs[0] + qs[1]) + (qs[2] + qs[3]), b2 = (qq[0] + qq[1]) + (qq[2] + qq[3]);
    p1[kg] = t == t0 ? b1 : p1[kg] + b1;
    p2[kg] = t == t0 ? b2 : p2[kg] + b2;
  }
  int g = 0;
  for (int k = 0; k < 3; ++k) {
    if (((GM >> k) & 1) == 0) continue;
    beat_t w;
    for (int j = 0; j < 8; ++j) {
#pragma HLS UNROLL
      w.range(64 * j + 31, 64 * j) = arith::f2u(p1[g]);
      w.range(64 * j + 63, 64 * j + 32) = arith::f2u(p2[g]);
    }
    for (int i = 0; i < n / 8; ++i) {
#pragma HLS PIPELINE II=1
      st[(size_t)k * R_STAT + r0 / 8 + i] = w;
    }
    ++g;
  }
}

}  // namespace tile
