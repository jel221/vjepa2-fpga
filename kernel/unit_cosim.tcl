# C simulation, synthesis and RTL co-simulation of one engine with its testbench
# (catches dataflow FIFO deadlocks that C simulation cannot).
#   UNIT=gemm|attn vitis-run --mode hls --tcl <kernel>/unit_cosim.tcl   (from a scratch directory)
set kernel_dir [file dirname [file normalize [info script]]]
set unit $::env(UNIT)
open_project -reset ${unit}_cosim
set_top ${unit}_top
add_files [file join $kernel_dir ${unit}_top.cpp] -cflags "-std=c++17"
add_files -tb [file join $kernel_dir tb_${unit}.cpp] -cflags "-std=c++17 -ffp-contract=off"
open_solution -reset -flow_target vivado sol
set_part xcvu47p-fsvh2892-2-e
create_clock -period 4
csynth_design
cosim_design -O
