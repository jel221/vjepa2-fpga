# HLS C synthesis of one engine on its own (reports only).
#   UNIT=gemm|attn vitis-run --mode hls --tcl <kernel>/unit_hls.tcl   (from a scratch directory)
set kernel_dir [file dirname [file normalize [info script]]]
set unit $::env(UNIT)
open_project -reset ${unit}_engine
set_top ${unit}_top
add_files [file join $kernel_dir ${unit}_top.cpp] -cflags "-std=c++17"
open_solution -reset -flow_target vivado sol
set_part xcvu47p-fsvh2892-2-e
create_clock -period [expr {[info exists ::env(HLS_PERIOD)] ? $::env(HLS_PERIOD) : 4}]
csynth_design
