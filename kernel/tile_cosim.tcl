# RTL co-simulation of one unified tile (tile_top) on one GEMM or attention case, to measure
# cycles against analysis/tilemodel2.py.
#   UNIT=gemm ARGS="rows K N mode seed"  or  UNIT=attn ARGS="n d hd q0 nq seed p8"
#   vitis-run --mode hls --tcl <kernel>/tile_cosim.tcl        (from a scratch directory)
set kernel_dir [file dirname [file normalize [info script]]]
set unit $::env(UNIT)
set defs "-DGEMM_TM=2 -DTILE_P8=0 [expr {[info exists ::env(XDEFS)] ? $::env(XDEFS) : {}}]"
open_project -reset tile_${unit}
set_top tile_top
add_files [file join $kernel_dir tile_top.cpp] -cflags "-std=c++17 $defs"
add_files -tb [file join $kernel_dir tb_tile_wrap.cpp] -cflags "-std=c++17 -ffp-contract=off $defs"
if {$unit eq "gemm"} {
  add_files -tb [file join $kernel_dir tb_gemm.cpp] -cflags "-std=c++17 -ffp-contract=off $defs -Dgemm_top=cosim_gemm_top"
} else {
  add_files -tb [file join $kernel_dir tb_tattn.cpp] -cflags "-std=c++17 -ffp-contract=off $defs -DTB_FX -Dtattn_top=cosim_attn_top"
}
open_solution -reset -flow_target vivado sol
set_part xcvu47p-fsvh2892-2-e
create_clock -period 4
config_compile -pipeline_style frp
csynth_design
cosim_design -O -argv $::env(ARGS)
