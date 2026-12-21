// C simulation of the U55C test kernel (sysk) with the shared data generator and checker.
#include <cstdlib>
#include "sysk_data.h"
extern "C" void sysk(const ap_uint<512>* A, const ap_uint<512>* W, ap_uint<512>* out, int kb, int passes);
int main(int argc, char** argv) {
  const int kb = argc > 1 ? atoi(argv[1]) : 8, passes = argc > 2 ? atoi(argv[2]) : 2;
  SysData d = sys_make(kb, passes, 777);
  std::vector<ap_uint<512>> out(2 * d.rows);
  sysk(d.A.data(), d.W.data(), out.data(), kb, passes);
  return sys_check(d, out.data()) ? 1 : 0;
}
