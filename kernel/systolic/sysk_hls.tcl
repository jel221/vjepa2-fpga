# HLS of the systolic test kernel as a Vitis kernel object (sysk.xo) for the U55C.
#   PERIOD=3.333 vitis-run --mode hls --tcl <this>   (from a scratch directory)
set dir [file dirname [file normalize [info script]]]
set period [expr {[info exists ::env(PERIOD)] ? $::env(PERIOD) : 3.333}]
open_project -reset sysk
set_top sysk
add_files [file join $dir sysk.cpp] -cflags "-std=c++17 -I[file join $dir ..]"
add_files [file join $dir sys_top.cpp] -cflags "-std=c++17 -I[file join $dir ..]"
open_solution -reset -flow_target vitis sol
set_part xcu55c-fsvh2892-2L-e
create_clock -period $period
csynth_design
export_design -format xo -output [file join [pwd] sysk.xo]
