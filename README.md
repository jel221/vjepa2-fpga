# V-JEPA 2 ViT-L on an AWS F2 FPGA

An HLS accelerator for masked video prediction with V-JEPA 2 ViT-L (0.3B parameters) on an AWS
F2 instance (AMD Virtex UltraScale+ VU47P with HBM).

Given a video clip in which 75% of the space-time tokens are masked, the accelerator runs the
24-layer encoder over the visible 25% and the 12-layer predictor that predicts the encoder
features of the masked tokens. Everything runs on the FPGA, from patch embedding to the final
projection; the host only loads weights and inputs and reads back the outputs.

## Results

Measured on an f2.6xlarge, checked against the FP32 reference model:

| Case | Latency | Features rel_l2 (limit 0.20) | Predictions rel_l2 (limit 0.08) |
|---|---|---|---|
| small | 0.643 s | 0.0198 | 0.0172 |
| large | 3.570 s | 0.0120 | 0.0153 |

The geometric mean latency is 1.516 s, with a 125 MHz kernel clock and the HBM AXI clock at
250 MHz. The large case sustains about 910 GFLOP/s, 59% of the 16-bit peak.

## Design

- Three compute tiles, one per SLR (die) of the FPGA, so that the wide datapaths never cross a
  die boundary. Two tiles run the matrix multiplies; the third runs attention.
- Each tile's matrix unit is 2 × 32 processing elements, each taking dot products of 32-element
  blocks: 2,048 multiplies per cycle.
- Block floating point: blocks of 32 values share one scale factor and keep 16-bit mantissas,
  so one block is exactly one 512-bit HBM beat. Accumulation, LayerNorm and softmax stay in FP32.
- Predictor attention uses packed 8-bit arithmetic, two products per DSP, which doubles the
  attention tile to 4,096 multiplies per cycle.
- Online softmax (FlashAttention style), so attention over 8,192 tokens never materializes the
  score matrix.
- Each layer is split into chunks, and attention of one chunk overlaps the projection and MLP
  of earlier chunks, so the GEMM tiles stay busy while attention runs.
- The FP32 weights are quantized on chip, so the standard `weights.bin` is used unchanged.

Every hardware rounding is mirrored in a bit-exact C++ model (`kernel/spec_model.cpp`), and the
full C simulation of the kernel is bit-identical to it.

## Alveo U55C

The Alveo U55C uses the same FPGA die as the F2 (the U55C part is `xcu55c`, the VU47P die with
16 GB of HBM), so the kernel and its timing carry over closely. The local proxy in `proxy/` is
built for the U55C: it synthesizes the kernel for the U55C part and places and routes it inside
the F2 kernel region (`proxy/f2_cl_region.xdc`, same sites on the same die), which gives a timing
check on a local machine before paying for an F2 build. The systolic prototype in
`kernel/systolic/` also has a U55C test kernel, link config and host program.

## Layout

| Path | Contents |
|---|---|
| `kernel/` | HLS sources: `vjepa2t.cpp` (top), `tile.h` (tile and matrix unit), `tile_attn.h` (attention), `gemm.h`, `units.h` (LayerNorm, row passes), `arith.h` (block floating point); the bit-exact model `spec_model.cpp`; testbenches `tb_*.cpp`; `hls.tcl`; `BUILD_CONFIG` with the exact macro set; `systolic/`, an exploratory systolic matrix unit |
| `build/` | Build and run inputs: `link.ini` (12 AXI masters on `HBM[0, 2, …, 22]`), `kernel.vlnv`, `kernel.mhz` (125), `hbm.recipe` (0 = HBM AXI clock at 250 MHz), `abi.json` (buffer and register map), `afi.json` (our F2 image) and `prepare_weights.py` (a plain copy of the weights) |
| `analysis/` | `check_ii.py` (loop II and pipeline depth from the C-synthesis reports), timing triage scripts, performance models and the precision study |
| `proxy/` | U55C proxy: HLS for the U55C part (`proxy_hls.tcl`), a block design with the reference memory side (`proxy_bd*.tcl`), place and route inside the F2 kernel region (`proxy_pr.tcl`, `f2_cl_region.xdc`) and routed-timing analysis (`analyze_routed.tcl`) |

## Building

The F2 build, AFI and run scripts (`src/build.sh`, `src/afi.sh`, `src/abi.py`,
`src/run_on_f2.sh`), the checker (`src/check.py`), the reference model and the test cases are not
part of this repository. The steps assume a root directory that holds them, with this repository
at `$REPO`, and Vitis HLS and Vivado 2025.2 with aws-fpga v2.3.5.

```bash
REPO=/path/to/vjepa2-fpga
REF=$PWD/problems/vjepa2/environment/context/references
RULES=$PWD/problems/vjepa2/environment/context/evaluation/functional
CASE=$REF/open/small        # or $REF/open/large
```

1. Bit-exact model and C simulation (no FPGA needed):

   ```bash
   W=/tmp/csim; mkdir -p $W; cd $REPO/kernel
   g++ -std=c++17 -O3 -march=native -fopenmp -ffp-contract=off -Wno-unknown-pragmas -DGELU_LIN \
       -I/opt/xilinx/2025.2/Vitis/include -o $W/spec_model spec_model.cpp
   $W/spec_model $CASE $W/spec.bin --fx --split2 --rowsplit --p8m
   DEF="$(grep ^KDEFS= BUILD_CONFIG | cut -d= -f2-)"
   g++ -std=c++17 -O2 -ffp-contract=off -Wno-unknown-pragmas -Wno-unused-label -Wno-unused-variable \
       -I/opt/xilinx/2025.2/Vitis/include $DEF -o $W/tb tb_vjepa2t.cpp vjepa2t.cpp
   $W/tb $CASE $W/tb.bin 1 1      # 1 encoder + 1 predictor layer: minutes
   $W/tb $CASE $W/tb.bin          # all 36 layers: much longer
   cd -
   python3 src/check.py case $RULES $CASE $W/spec.bin
   ```

2. HLS (about 11 minutes), then check the loop IIs and pipeline depth:

   ```bash
   IP=/tmp/hls-x8fit1; mkdir -p $IP; cd $IP
   KDEFS="$(grep ^KDEFS= $REPO/kernel/BUILD_CONFIG | cut -d= -f2-)" TOP=vjepa2t GEMM_TM=2 EXPORT=1 \
     vitis-run --mode hls --tcl $REPO/kernel/hls.tcl
   python3 $REPO/analysis/check_ii.py vjepa2t $REPO/kernel/tile.h
   cd -
   ```

   On our IP, `check_ii.py` flags only small control and statistics loops (`decode_step`,
   `fill_stats`, `writer`); every matrix-unit, load and output loop runs at II 1.

3. Build and register the F2 image (7 to 14 hours):

   ```bash
   RUN=$PWD/out/vjepa2/x8fit1; mkdir -p $RUN/inputs
   cp $(find $IP -name kernel_ip.zip | head -1) $REPO/build/{link.ini,kernel.vlnv,kernel.mhz,hbm.recipe} $RUN/inputs/
   src/build.sh $RUN vjepa2t
   src/afi.sh $(cut -d' ' -f3 $RUN/dcp-tar.sha256) vjepa2t $RUN/afi
   ```

   Our build met timing with WNS +0.003 ns and WHS +0.009 ns. The margin is small, so check the
   routed timing report of a rebuild before registering it.

4. Run and check on an f2.6xlarge:

   ```bash
   JOB=$PWD/out/vjepa2/run-x8fit1
   src/abi.py job $REPO/build/abi.json $REF/open $JOB
   src/run_on_f2.sh $RUN/afi/afi.json $JOB
   python3 src/check.py grade $RULES $REF/open $JOB/out
   ```

   The image in `build/afi.json` is private, so it cannot be loaded from other AWS accounts.
