# Synthesise and export the V-JEPA 2 kernel IP.
#   vitis-run --mode hls --tcl <kernel>/hls.tcl        (run from a fresh build directory)
#   TOP=vjepa2t: the three-tile kernel (v11, vjepa2t.cpp; GEMM_TM must be 2)
# Environment: GEMM_TM (rows of the GEMM array, default 2), HLS_PERIOD (ns, default 4),
# EXPORT=1 to export kernel_ip.zip after synthesis. PIPE_STYLE: flp (default) or frp (free-running
# pipelines: no global stall enable, fewer high-fanout nets, more registers).
set kernel_dir [file dirname [file normalize [info script]]]
set tm [expr {[info exists ::env(GEMM_TM)] ? $::env(GEMM_TM) : 2}]
set top [expr {[info exists ::env(TOP)] ? $::env(TOP) : "vjepa2"}]
open_project -reset $top
set_top $top
set kdefs [expr {[info exists ::env(KDEFS)] ? $::env(KDEFS) : ""}]   ;# configuration (see BUILD_CONFIG)
add_files [file join $kernel_dir $top.cpp] -cflags "-std=c++17 -DGEMM_TM=$tm $kdefs"
open_solution -reset -flow_target vivado sol
set_part xcvu47p-fsvh2892-2-e
create_clock -period [expr {[info exists ::env(HLS_PERIOD)] ? $::env(HLS_PERIOD) : 4}]
# HLS_UNC: clock uncertainty (ns) for scheduling: less logic per pipeline stage (the U55C proxy
# found the matrix-unit adder trees route-bound with the default 27%)
if {[info exists ::env(HLS_UNC)]} { set_clock_uncertainty $::env(HLS_UNC) }
config_compile -pipeline_style [expr {[info exists ::env(PIPE_STYLE)] ? $::env(PIPE_STYLE) : "flp"}]
csynth_design
if {[info exists ::env(EXPORT)] && $::env(EXPORT)} {
  export_design -format ip_catalog -output kernel_ip.zip
}
