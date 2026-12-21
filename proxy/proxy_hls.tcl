# Local timing proxy: the kernel on the U55C part (xcu55c, the F2's VU47P die, which the
# local Vivado license covers): HLS, then Vivado out-of-context synthesis (export -flow syn).
#   TOP=vjepa2t KDEFS="-DTILE_ATT_MASK=6 ..." vitis-run --mode hls --tcl proxy_hls.tcl  (scratch dir)
# Then proxy_pr.tcl places and routes the synthesised checkpoint in the F2 kernel region.
set kernel_dir [file normalize [file join [file dirname [file normalize [info script]]] .. kernel]]
set top [expr {[info exists ::env(TOP)] ? $::env(TOP) : "vjepa2t"}]
set kdefs [expr {[info exists ::env(KDEFS)] ? $::env(KDEFS) : ""}]
open_project -reset $top
set_top $top
add_files [file join $kernel_dir $top.cpp] -cflags "-std=c++17 -DGEMM_TM=2 $kdefs"
open_solution -reset -flow_target vivado sol
set_part xcu55c-fsvh2892-2L-e
create_clock -period [expr {[info exists ::env(HLS_PERIOD)] ? $::env(HLS_PERIOD) : 4}]
# HLS_UNC: clock uncertainty (ns) for scheduling: less logic per pipeline stage (the U55C proxy
# found the matrix-unit adder trees route-bound with the default 27%)
if {[info exists ::env(HLS_UNC)]} { set_clock_uncertainty $::env(HLS_UNC) }
config_compile -pipeline_style flp
config_export -vivado_clock [expr {[info exists ::env(IMPL_PERIOD)] ? $::env(IMPL_PERIOD) : 4}]
csynth_design
if {[info exists ::env(CSYNTH_ONLY)] && $::env(CSYNTH_ONLY)} { return }
# EXPORT_NOSYN=1: IP only (for proxy_bd.tcl, which synthesises the kernel inside the block design)
if {[info exists ::env(EXPORT_NOSYN)] && $::env(EXPORT_NOSYN)} {
  export_design -rtl verilog -format ip_catalog
} else {
  export_design -flow syn -rtl verilog -format ip_catalog
}
