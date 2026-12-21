# Analyse a routed proxy checkpoint: where the failing paths are.
#   vivado -mode batch -source analyze_routed.tcl -tclargs ROUTED_DCP OUTDIR
# Writes: fail_paths.txt (one line per failing endpoint: slack, clock, logic levels, route %,
# max fanout on the path, start cell, end cell, start/end SLR), congestion.rpt, hfn.rpt.
set dcp [lindex $argv 0]; set out [file normalize [lindex $argv 1]]
file mkdir $out
open_checkpoint $dcp
proc slr_of {cell} {
  set s [get_slrs -quiet -of_objects $cell]
  return [expr {$s eq "" ? "?" : [get_property NAME $s]}]
}
set paths [get_timing_paths -max_paths 20000 -nworst 1 -slack_lesser_than 0 -sort_by slack]
set f [open $out/fail_paths.txt w]
puts $f "slack\tclock\tlevels\troute_pct\tmaxfo\tstart_slr\tend_slr\tstart\tend"
foreach p $paths {
  set sl [get_property SLACK $p]
  set ck [get_property ENDPOINT_CLOCK $p]
  set lv [get_property LOGIC_LEVELS $p]
  set dd [get_property DATAPATH_DELAY $p]
  set nd [get_property DATAPATH_NET_DELAY $p]
  set rp [expr {$dd > 0 ? round(100.0 * $nd / $dd) : 0}]
  set mf 0
  foreach n [get_nets -quiet -of_objects $p] {
    set fo [get_property FLAT_PIN_COUNT $n]
    if {$fo > $mf} { set mf $fo }
  }
  set sc [get_cells -quiet -of_objects [get_property STARTPOINT_PIN $p]]
  set ec [get_cells -quiet -of_objects [get_property ENDPOINT_PIN $p]]
  puts $f "$sl\t$ck\t$lv\t$rp\t$mf\t[slr_of $sc]\t[slr_of $ec]\t$sc\t$ec"
}
close $f
puts "ANALYZE failing paths: [llength $paths]"
report_design_analysis -congestion -file $out/congestion.rpt
report_high_fanout_nets -timing -max_nets 60 -file $out/hfn.rpt
report_utilization -slr -file $out/util_slr.rpt
puts "ANALYZE DONE"
