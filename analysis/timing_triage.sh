#!/bin/bash
# timing_triage.sh LOG...: early pass/fail estimate for a running Vivado implementation (Vivado log,
# impl runme.log, v++ link log directory). Rule from this project's builds: post-placement WNS alone
# misleads (routing recovered 0.4-0.9 ns at moderate congestion, lost it at level 7); congestion
# level and the failing clocks decide.
for L in "$@"; do
  [ -d "$L" ] && L=$( (find "$L" -name runme.log -path "*impl_1*"; find "$L" -name impl_1_runme.log) 2>/dev/null | head -1)
  [ -f "$L" ] || { echo "$1: no log"; continue; }
  pp=$(grep -oE "Post Placement Timing Summary WNS=-?[0-9.]+" "$L" | tail -1 | grep -oE -- "-?[0-9]+\.[0-9]+")
  cg=$(grep -oE "routing congestion is level [0-9]+" "$L" | grep -oE "[0-9]+$" | sort -n | tail -1)
  ri=$(grep -oE "Intermediate Timing Summary \| WNS=-?[0-9.]+" "$L" | tail -1 | grep -oE -- "-?[0-9.]+$")
  pr=$(grep -oE "(Post Routing Timing Summary|Post Physical Optimization Timing Summary) \| WNS=-?[0-9.]+" "$L" | tail -1 | grep -oE -- "-?[0-9.]+$")
  grep -q "route_design completed\|Post Routing Timing Summary" "$L" || pr=""
  ur=$(grep -cE "Route 35-278\] Unroutable pin|Route 35-7\]|not legally routed|signals failed to route|not routable as its global congestion|Placer could not place all instances|Unplaced instances found" "$L")
  stage=$(grep -oE "^Phase [0-9]+(\.[0-9]+)* [A-Za-z ]+" "$L" | tail -1)
  v="TOO EARLY (not placed)"
  if [ -n "$pr" ]; then v=$(awk -v w=$pr 'BEGIN{print (w>=0)?"PASS (routed)":"FAIL (routed)"}')
  elif [ "$ur" -gt 0 ]; then v="FAIL: unplaceable / unroutable"
  elif [ -n "$cg" ] && [ "$cg" -ge 6 ]; then v="LIKELY FAIL: congestion $cg"
  elif [ -n "$ri" ]; then v=$(awk -v w=$ri 'BEGIN{print (w>=-0.15)?"LIKELY PASS (routing)":(w>=-0.5)?"MARGINAL (routing)":"LIKELY FAIL (routing)"}')
  elif [ -n "$pp" ]; then v=$(awk -v w=$pp 'BEGIN{print (w>=-0.5)?"PROMISING (placed; check congestion)":(w>=-1.0)?"MARGINAL (placed)":"LIKELY FAIL (placed)"}'); fi
  echo "$(basename $(dirname $L))/$(basename $L): post-place ${pp:-?} | congestion ${cg:-?} | routing ${ri:-?} | routed ${pr:-?} | unroutable msgs $ur | $stage -> $v"
done
