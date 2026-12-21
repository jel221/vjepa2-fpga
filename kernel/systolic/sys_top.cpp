// Top of the systolic matrix-unit prototype: a dataflow chain of STN column processes.
#include "sys.h"

namespace sys {

typedef hls::stream<ABeat> as_t;
typedef hls::stream<WBeat> ws_t;

template <int J>
struct Cols {
  static void run(as_t a[STN + 1], ws_t w[STN + 1], hls::stream<float> out[STN], int kb, int passes) {
#pragma HLS INLINE
    col<J>(a[J], a[J + 1], w[J], w[J + 1], out[J], kb, passes);
    Cols<J + 1>::run(a, w, out, kb, passes);
  }
};
template <>
struct Cols<STN> {
  static void run(as_t a[STN + 1], ws_t w[STN + 1], hls::stream<float> out[STN], int kb, int passes) {
#pragma HLS INLINE
  }
};

static void feed(hls::stream<ABeat>& a_in, hls::stream<WBeat>& w_in, as_t& a0, ws_t& w0, int kb,
                 int passes) {
  for (int i = 0; i < STN * kb; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=4096
    w0.write(w_in.read());
  }
  for (int i = 0; i < passes * kb * SD; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=131072
    a0.write(a_in.read());
  }
}

// consumes what the last column forwards (W: nothing; A: every beat)
static void sink(as_t& a, ws_t& w, int kb, int passes) {
  for (int i = 0; i < passes * kb * SD; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=131072
    a.read();
  }
  if (kb < 0) w.read();   // never: the last column keeps all of its W blocks
}

}  // namespace sys

using namespace sys;

void sys_top(hls::stream<ABeat>& a_in, hls::stream<WBeat>& w_in, hls::stream<float> out[STN],
             int kb, int passes) {
#pragma HLS INTERFACE mode=axis port=a_in
#pragma HLS INTERFACE mode=axis port=w_in
#pragma HLS INTERFACE mode=axis port=out
#pragma HLS INTERFACE mode=s_axilite port=kb
#pragma HLS INTERFACE mode=s_axilite port=passes
#pragma HLS INTERFACE mode=s_axilite port=return
#pragma HLS DATAFLOW
  as_t a[STN + 1];
  ws_t w[STN + 1];
#pragma HLS STREAM variable=a depth=2
#pragma HLS STREAM variable=w depth=2
  feed(a_in, w_in, a[0], w[0], kb, passes);
  Cols<0>::run(a, w, out, kb, passes);
  sink(a[STN], w[STN], kb, passes);
}
