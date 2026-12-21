// U55C host for the systolic test kernel: random blocks, run on the card, bit-exact check.
//   sysk_host XCLBIN [kb passes]
#include <chrono>
#include <cstdlib>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include "sysk_data.h"

int main(int argc, char** argv) {
  if (argc < 2) { printf("usage: sysk_host XCLBIN [kb passes]\n"); return 2; }
  const int kb = argc > 2 ? atoi(argv[2]) : 32, passes = argc > 3 ? atoi(argv[3]) : 4;
  SysData d = sys_make(kb, passes, 777);
  xrt::device dev(0);
  auto uuid = dev.load_xclbin(argv[1]);
  xrt::kernel k(dev, uuid, "sysk");
  const size_t B = 64;
  xrt::bo a(dev, d.A.size() * B, k.group_id(0)), w(dev, d.W.size() * B, k.group_id(1)),
      o(dev, 2 * d.rows * B, k.group_id(2));
  auto pack = [&](xrt::bo& bo, const std::vector<ap_uint<512>>& v) {
    uint8_t* p = bo.map<uint8_t*>();
    for (size_t i = 0; i < v.size(); ++i)
      for (int j = 0; j < 64; ++j) p[i * B + j] = (uint8_t)v[i].range(8 * j + 7, 8 * j);
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  pack(a, d.A);
  pack(w, d.W);
  auto t0 = std::chrono::steady_clock::now();
  auto run = k(a, w, o, kb, passes);
  run.wait();
  auto t1 = std::chrono::steady_clock::now();
  o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  const uint8_t* p = o.map<const uint8_t*>();
  std::vector<ap_uint<512>> out(2 * d.rows);
  for (size_t i = 0; i < out.size(); ++i)
    for (int j = 0; j < 64; ++j) out[i].range(8 * j + 7, 8 * j) = p[i * B + j];
  printf("KERNEL_SECONDS %.6f\n", std::chrono::duration<double>(t1 - t0).count());
  return sys_check(d, out.data()) ? 1 : 0;
}
