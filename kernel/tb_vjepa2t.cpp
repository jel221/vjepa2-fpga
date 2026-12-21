// C simulation of the whole kernel on a case directory.
//   tb_vjepa2 CASE_DIR OUT.bin [ENC_LAYERS PRED_LAYERS]
// Uses CASE_DIR/weights.bin (standard layout) and input.bin. Builds an HBM image
// (weights, input, output, scratch), runs vjepa2() and writes the output buffer.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "config.h"

extern "C" void vjepa2t(const beat_t* a0, const beat_t* w0, const beat_t* r0, beat_t* o0, const beat_t* a1, const beat_t* w1, const beat_t* r1, beat_t* o1, const beat_t* a2, const beat_t* w2, const beat_t* r2, beat_t* o2,
                        uint64_t w_addr, uint64_t in_addr, uint64_t out_addr, uint64_t scr_addr, int enc_layers, int pred_layers,
                       int skip_mask);

static std::vector<char> slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}

static uint64_t align(uint64_t x) { return (x + (1u << 20) - 1) & ~(uint64_t)((1u << 20) - 1); }

int main(int argc, char** argv) {
  static_assert(sizeof(beat_t) == 64, "beat layout");
  {  // byte order check: byte i of a beat is bits 8i..8i+7
    beat_t b = 0; unsigned char raw[64];
    for (int i = 0; i < 64; ++i) raw[i] = (unsigned char)i;
    memcpy((void*)&b, raw, 64);
    for (int i = 0; i < 64; ++i)
      if ((int)b.range(8 * i + 7, 8 * i) != i) { fprintf(stderr, "unexpected beat byte order\n"); return 1; }
  }
  if (argc < 3) { fprintf(stderr, "usage: tb_vjepa2 CASE_DIR OUT.bin [ENC PRED]\n"); return 2; }
  const int enc = argc > 4 ? atoi(argv[3]) : 24, pred = argc > 4 ? atoi(argv[4]) : 12;
  std::vector<char> w = slurp(std::string(argv[1]) + "/weights.bin");
  std::vector<char> in = slurp(std::string(argv[1]) + "/input.bin");
  const uint64_t W = 0, IN = align(w.size()), OUT = align(IN + in.size()), SCR = align(OUT + 33554432);
  const uint64_t total = SCR + 0x11000000ull;
  std::vector<beat_t> hbm(total / 64);
  memcpy((void*)&hbm[W / 64], w.data(), w.size());
  memcpy((void*)&hbm[IN / 64], in.data(), in.size());
  // stale data in the output buffer: the kernel must write every byte, padding included
  for (uint64_t i = OUT / 64; i < (OUT + 33554432) / 64; ++i) hbm[i] = ~beat_t(0);
  fprintf(stderr, "running vjepa2t (three tiles) with %d encoder / %d predictor layers\n", enc, pred);
  // SKIP_MASK (optional): the skip_mask register (profiling)
  const int skip = getenv("SKIP_MASK") ? (int)strtol(getenv("SKIP_MASK"), nullptr, 0) : 0;
  beat_t* h = hbm.data();
  vjepa2t(h, h, h, h, h, h, h, h, h, h, h, h, W, IN, OUT, SCR, enc, pred, skip);
  std::ofstream o(argv[2], std::ios::binary);
  o.write((const char*)&hbm[OUT / 64], 33554432);
  return 0;
}
