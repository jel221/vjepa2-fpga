# Place and route a synthesised kernel checkpoint on the U55C part inside the F2 kernel region
# (f2_cl_region.xdc), with the per-tile SLR pblocks of the F2 builds (../tiles.xdc).
#   vivado -mode batch -source proxy_pr.tcl -tclargs DCP OUTDIR PERIOD_NS [THREADS]
# The m_axi ports stay unplaced (on the F2 they reach the HBM through the shell's SmartConnects
# and register slices), so this checks the kernel's own paths: tiles, SLR crossings between them.
set dcp [lindex $argv 0]; set out [lindex $argv 1]; set per [lindex $argv 2]
set thr [expr {[llength $argv] > 3 ? [lindex $argv 3] : 8}]
set here [file dirname [file normalize [info script]]]
set_param general.maxThreads $thr
file mkdir $out
open_checkpoint $dcp
create_clock -period $per -name ap_clk [get_ports ap_clk]
source [file join $here f2_cl_region.xdc]
# NO_TILES=1: only the kernel region, no per-tile SLR pblocks (floorplan comparison)
if {!([info exists ::env(NO_TILES)] && $::env(NO_TILES))} {
  source [file join $here .. tiles.xdc]
  foreach k {0 1 2} { puts "TILE $k cells in pblock: [llength [get_cells -of [get_pblocks pb_tile$k]]]" }
} else { puts "NO TILE PBLOCKS" }
# REFFLOW=1: the reference flow's implementation (default directives, phys_opt after placement only),
# as src/build.tcl runs it; else our tuned directives (not allowed in the reference flow)
if {[info exists ::env(REFFLOW)] && $::env(REFFLOW)} {
  opt_design
  place_design
  report_timing_summary -max_paths 5 -file $out/timing_place.rpt
  if {[info exists ::env(CONGESTION)] && $::env(CONGESTION)} {
    write_checkpoint -force $out/placed.dcp
    report_design_analysis -congestion -complexity -hierarchical_depth 6 -file $out/congestion.rpt
    puts "CONGESTION REPORT DONE"
    if {$::env(CONGESTION) == 2} { exit }
  }
  phys_opt_design
  route_design
} else {
  opt_design -directive Explore
  place_design -directive SSI_SpreadLogic_high
  report_timing_summary -max_paths 5 -file $out/timing_place.rpt
  phys_opt_design -directive AggressiveExplore
  route_design -directive AggressiveExplore
  phys_opt_design -directive AggressiveExplore
}
report_timing_summary -max_paths 10 -file $out/timing.rpt
report_utilization -file $out/util.rpt
foreach pb [get_pblocks -quiet pb_tile*] { report_utilization -pblocks $pb -file $out/util_$pb.rpt }
report_timing -max_paths 20 -nworst 1 -unique_pins -sort_by slack -file $out/paths.rpt
write_checkpoint -force $out/routed.dcp
puts "PROXY DONE"
