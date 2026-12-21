# Implementation half of proxy_bd.tcl (sourced by it, or run alone to resume from its synthesis):
#   vivado -mode batch -source proxy_bd_impl.tcl -tclargs OUTDIR KPERIOD_NS [HBM_MHZ] [THREADS]
# Opens OUTDIR/proj, makes sure the clock constraints are in the project (loaded first), opens the
# synthesised design and runs the reference flow's implementation steps in the F2 kernel region.
if {![info exists out]} {
  set out [file normalize [lindex $argv 0]]
  set kper [lindex $argv 1]
  set hbm_mhz [expr {[llength $argv] > 2 ? [lindex $argv 2] : 300}]
  set thr [expr {[llength $argv] > 3 ? [lindex $argv 3] : 8}]
  set here [file dirname [file normalize [info script]]]
  set_param general.maxThreads $thr
  open_project $out/proj/proj.xpr
}
if {[get_files -quiet $out/clocks.xdc] eq ""} {
  set cx [open $out/clocks.xdc w]
  puts $cx "create_clock -period $kper -name kclk \[get_ports kclk\]"
  puts $cx "create_clock -period [format %.4f [expr {1000.0 / $hbm_mhz}]] -name hclk \[get_ports hclk\]"
  puts $cx "create_clock -period 4.000 -name mclk \[get_ports mclk\]"
  puts $cx "create_clock -period 10.000 -name rclk \[get_ports rclk\]"
  close $cx
  add_files -fileset constrs_1 -norecurse $out/clocks.xdc
  set_property PROCESSING_ORDER EARLY [get_files $out/clocks.xdc]
  set_property USED_IN_SYNTHESIS false [get_files $out/clocks.xdc]
}
open_run synth_1
report_clocks -file $out/clocks.rpt
check_timing -file $out/check_timing.rpt
set nclk [llength [get_clocks -quiet]]
puts "PROXY_BD CLOCKS $nclk: [get_clocks -quiet]"
if {$nclk < 4} { puts "PROXY_BD NO CLOCKS"; exit 1 }
source [file join $here f2_cl_region.xdc]
add_cells_to_pblock pblock_CL [get_cells *]
opt_design
place_design
report_timing_summary -max_paths 5 -file $out/timing_place.rpt
phys_opt_design
if {[catch {route_design} e]} { puts "PROXY_BD ROUTE ERROR: $e" }
report_route_status -file $out/route_status.rpt
report_timing_summary -max_paths 20 -file $out/timing.rpt
report_utilization -file $out/util.rpt
report_utilization -slr -file $out/util_slr.rpt
report_timing -max_paths 30 -nworst 1 -unique_pins -sort_by slack -file $out/paths.rpt
write_checkpoint -force $out/routed.dcp
report_design_analysis -congestion -file $out/congestion.rpt
puts "PROXY_BD DONE"
