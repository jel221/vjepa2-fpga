# HLS of the systolic matrix-unit prototype on the U55C part (same die family as the F2's VU47P).
#   PERIOD=3.0 IMPL=1 vitis-run --mode hls --tcl <this>   (from a scratch directory)
# IMPL=1 also runs Vivado out-of-context synthesis + implementation (export_design -flow impl).
set dir [file dirname [file normalize [info script]]]
set period [expr {[info exists ::env(PERIOD)] ? $::env(PERIOD) : 3.0}]
open_project -reset sys_unit
set_top sys_top
add_files [file join $dir sys_top.cpp] -cflags "-std=c++17 -I[file join $dir ..]"
add_files -tb [file join $dir tb_sys.cpp] -cflags "-std=c++17 -I[file join $dir ..]"
open_solution -reset -flow_target vivado sol
set_part xcu55c-fsvh2892-2L-e
create_clock -period $period
config_export -format ip_catalog -rtl verilog -vivado_clock $period
csynth_design
if {[info exists ::env(IMPL)] && $::env(IMPL)} {
  export_design -flow impl -rtl verilog -format ip_catalog
}
