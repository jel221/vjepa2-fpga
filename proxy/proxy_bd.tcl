# Local F2 proxy with the reference flow's memory side (U55C part, the F2's VU47P die; local tool only,
# not part of the final design). proxy_pr.tcl places the kernel alone with its m_axi ports unplaced;
# the x8h F2 build then failed by 1.46 ns where that proxy passed. This proxy adds what
# src/cl_hbm_kernel.tcl puts between the kernel and the HBM, with the same IP settings:
#   per link.ini port: SmartConnect (kernel clock -> HBM AXI clock, 512 -> 256 bit) and the
#   SLR-crossing axi_register_slice (CL_RS_REG 15) in front of the hard HBM port; the host PCIS
#   (250 MHz, SLR-crossing slice + clock converter) sharing port 0's SmartConnect; the OCL
#   SmartConnect to s_axi_control; the HBM IP configured as the reference flow does.
# The AWS shell itself (f2_inst, static region logic) is not modelled: its clocks become ports.
#   vivado -mode batch -source proxy_bd.tcl -tclargs IPDIR LINK_INI OUTDIR KPERIOD_NS [HBM_MHZ] [THREADS]
set ipdir [file normalize [lindex $argv 0]]
set link_ini [file normalize [lindex $argv 1]]
set out [file normalize [lindex $argv 2]]
set kper [lindex $argv 3]
set hbm_mhz [expr {[llength $argv] > 4 ? [lindex $argv 4] : 300}]
set thr [expr {[llength $argv] > 5 ? [lindex $argv 5] : 8}]
set here [file dirname [file normalize [info script]]]
set_param general.maxThreads $thr
file mkdir $out
create_project -force proj $out/proj -part xcu55c-fsvh2892-2L-e
set_property ip_repo_paths [list $ipdir] [current_project]
update_ip_catalog -rebuild
create_bd_design cl

proc pin {name} { get_bd_pins -quiet $name }
proc net {source args} {
  set sinks {}
  foreach p $args { if {[pin $p] eq ""} { puts "NET-SKIP sink $p" } else { lappend sinks [pin $p] } }
  if {[pin $source] eq "" && [get_bd_ports -quiet $source] eq ""} { puts "NET-SKIP source $source"; return }
  set s [expr {[pin $source] ne "" ? [pin $source] : [get_bd_ports $source]}]
  connect_bd_net $s {*}$sinks
}

# links (same parser rules as cl_hbm_kernel.tcl: one PC per line here)
set links {}
set fh [open $link_ini]
foreach line [split [read $fh] "\n"] {
  if {[regexp {^\s*sp=([^.]+)\.(\S+):HBM\[(\d+)\]\s*$} $line -> cell intf pc]} { lappend links [list $cell $intf $pc] }
}
close $fh
set host_port 0
set ports [lsort -integer -unique [concat $host_port [lmap l $links {lindex $l 2}]]]
puts "LINKS [llength $links] PORTS $ports"

# clocks / resets (shell outputs on the F2)
set khz [expr {round(1000.0 / $kper * 1e6)}]
foreach {n hz} [list kclk $khz hclk [expr {$hbm_mhz * 1000000}] mclk 250000000 rclk 100000000] {
  create_bd_port -dir I -type clk -freq_hz $hz $n
}
foreach n {krst_n hrst_n mrst_n rrst_n} { create_bd_port -dir I -type rst $n }
set_property CONFIG.ASSOCIATED_RESET krst_n [get_bd_ports kclk]
set_property CONFIG.ASSOCIATED_RESET hrst_n [get_bd_ports hclk]
set_property CONFIG.ASSOCIATED_RESET mrst_n [get_bd_ports mclk]
set_property CONFIG.ASSOCIATED_RESET rrst_n [get_bd_ports rclk]

# HBM, as cl_hbm_kernel.tcl (APB / monitor APB off: the shell drives them on the F2)
set hbm [create_bd_cell -type ip -vlnv xilinx.com:ip:hbm hbm_0]
set cfg {CONFIG.USER_HBM_STACK {2} CONFIG.USER_SWITCH_ENABLE_00 {TRUE} CONFIG.USER_SWITCH_ENABLE_01 {TRUE}
         CONFIG.USER_APB_EN {false} CONFIG.USER_MON_APB_EN {false} CONFIG.USER_DIS_REF_CLK_BUFG {TRUE}
         CONFIG.USER_XSDB_INTF_EN {FALSE} CONFIG.USER_HBM_DENSITY {16GB}}
for {set p 0} {$p < 32} {incr p} { lappend cfg CONFIG.USER_SAXI_[format %02d $p] [expr {$p in $ports ? "true" : "false"}] }
set clk_ports $ports
foreach {stack lo hi} {0 0 15 1 16 31} {
  set first $lo
  foreach p $ports { if {$p >= $lo && $p <= $hi} { set first $p; break } }
  lappend cfg CONFIG.USER_CLK_SEL_LIST$stack AXI_[format %02d $first]_ACLK
  if {$first ni $clk_ports} { lappend clk_ports $first }
}
set_property -dict $cfg $hbm
net rclk hbm_0/HBM_REF_CLK_0 hbm_0/HBM_REF_CLK_1 hbm_0/APB_0_PCLK hbm_0/APB_1_PCLK
net rrst_n hbm_0/APB_0_PRESET_N hbm_0/APB_1_PRESET_N
net hclk {*}[lmap p $clk_ports {format hbm_0/AXI_%02d_ACLK $p}]
net hrst_n {*}[lmap p $clk_ports {format hbm_0/AXI_%02d_ARESET_N $p}]

set kernel [create_bd_cell -type ip -vlnv xilinx.com:hls:vjepa2t:1.0 [lindex $links 0 0]]

proc port_rs {name pc} {
  set rs [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_register_slice ${name}_rs]
  set_property -dict {CONFIG.REG_AR 15 CONFIG.REG_AW 15 CONFIG.REG_B 15 CONFIG.REG_R 15 CONFIG.REG_W 15
    CONFIG.NUM_SLR_CROSSINGS {1}
    CONFIG.PIPELINES_MASTER_AR {2} CONFIG.PIPELINES_MASTER_AW {2} CONFIG.PIPELINES_MASTER_B {2}
    CONFIG.PIPELINES_MASTER_R {2} CONFIG.PIPELINES_MASTER_W {2}
    CONFIG.PIPELINES_SLAVE_AR {2} CONFIG.PIPELINES_SLAVE_AW {2} CONFIG.PIPELINES_SLAVE_B {2}
    CONFIG.PIPELINES_SLAVE_R {2} CONFIG.PIPELINES_SLAVE_W {2}} $rs
  connect_bd_intf_net [get_bd_intf_pins ${name}_rs/M_AXI] [get_bd_intf_pins hbm_0/SAXI_[format %02d $pc]*]
  net hclk ${name}_rs/aclk
  net hrst_n ${name}_rs/aresetn
}
proc port_sc {name sources pc} {
  set sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect $name]
  set_property -dict [list CONFIG.NUM_SI [llength $sources] CONFIG.NUM_MI {1} CONFIG.NUM_CLKS 2] $sc
  set i 0
  foreach source $sources { connect_bd_intf_net $source [get_bd_intf_pins $name/S[format %02d $i]_AXI]; incr i }
  port_rs $name $pc
  connect_bd_intf_net [get_bd_intf_pins $name/M00_AXI] [get_bd_intf_pins ${name}_rs/S_AXI]
  net hclk $name/aclk1
  net krst_n $name/aresetn
}

# host PCIS: 512-bit AXI4 from the shell at 250 MHz, SLR-crossing slice, then to the kernel clock
create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_AXI_PCIS
set_property -dict {CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH 512 CONFIG.ADDR_WIDTH 64 CONFIG.ID_WIDTH 16
  CONFIG.FREQ_HZ 250000000} [get_bd_intf_ports S_AXI_PCIS]
set_property CONFIG.ASSOCIATED_BUSIF S_AXI_PCIS [get_bd_ports mclk]
set pcis_rs [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_register_slice pcis_rs]
set_property -dict {CONFIG.REG_AR {15} CONFIG.REG_AW {15} CONFIG.REG_B {15} CONFIG.REG_R {15} CONFIG.REG_W {15}
  CONFIG.NUM_SLR_CROSSINGS {1}
  CONFIG.PIPELINES_MASTER_AR {2} CONFIG.PIPELINES_MASTER_AW {2} CONFIG.PIPELINES_MASTER_B {2}
  CONFIG.PIPELINES_MASTER_R {2} CONFIG.PIPELINES_MASTER_W {2}
  CONFIG.PIPELINES_SLAVE_AR {2} CONFIG.PIPELINES_SLAVE_AW {2} CONFIG.PIPELINES_SLAVE_B {2}
  CONFIG.PIPELINES_SLAVE_R {2} CONFIG.PIPELINES_SLAVE_W {2}} $pcis_rs
connect_bd_intf_net [get_bd_intf_ports S_AXI_PCIS] [get_bd_intf_pins pcis_rs/S_AXI]
net mclk pcis_rs/aclk
net mrst_n pcis_rs/aresetn
set cc [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_clock_converter pcis_cc]
set_property CONFIG.ACLK_ASYNC 1 $cc
connect_bd_intf_net [get_bd_intf_pins pcis_rs/M_AXI] [get_bd_intf_pins pcis_cc/S_AXI]
net mclk pcis_cc/s_axi_aclk
net mrst_n pcis_cc/s_axi_aresetn
net kclk pcis_cc/m_axi_aclk
net krst_n pcis_cc/m_axi_aresetn
set pcis [get_bd_intf_pins pcis_cc/M_AXI]

set kclk_pins {}
set host_shared 0
foreach l $links {
  lassign $l cell intf pc
  set sources [list [get_bd_intf_pins $cell/$intf]]
  if {$pc == $host_port && !$host_shared} { lappend sources $pcis; set host_shared 1 }
  port_sc ${intf}_sc $sources $pc
  lappend kclk_pins ${intf}_sc/aclk
}

# OCL: AXI-lite from the shell at 250 MHz to s_axi_control on the kernel clock
create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_AXI_OCL
set_property -dict {CONFIG.PROTOCOL AXI4LITE CONFIG.DATA_WIDTH 32 CONFIG.ADDR_WIDTH 32 CONFIG.FREQ_HZ 250000000} [get_bd_intf_ports S_AXI_OCL]
set_property CONFIG.ASSOCIATED_BUSIF {S_AXI_PCIS:S_AXI_OCL} [get_bd_ports mclk]
set ocl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect ocl_sc]
set_property -dict {CONFIG.NUM_SI {1} CONFIG.NUM_MI {1} CONFIG.NUM_CLKS {2}} $ocl
connect_bd_intf_net [get_bd_intf_ports S_AXI_OCL] [get_bd_intf_pins ocl_sc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ocl_sc/M00_AXI] [get_bd_intf_pins $kernel/s_axi_control]
net mclk ocl_sc/aclk
net mrst_n ocl_sc/aresetn
net kclk $kernel/ap_clk ocl_sc/aclk1 {*}$kclk_pins
net krst_n $kernel/ap_rst_n

assign_bd_address -offset 0x0 -range 64K -target_address_space [get_bd_addr_spaces S_AXI_OCL] [get_bd_addr_segs $kernel/s_axi_control/Reg] -force
assign_bd_address
validate_bd_design
save_bd_design
if {[info exists ::env(BD_ONLY)] && $::env(BD_ONLY)} { puts "PROXY_BD VALIDATED"; exit 0 }
# Clocks for implementation (the block design's FREQ_HZ only reaches out-of-context synthesis;
# without these the first proxy_bd runs placed and routed an unconstrained design)
set cx [open $out/clocks.xdc w]
puts $cx "create_clock -period $kper -name kclk \[get_ports kclk\]"
puts $cx "create_clock -period [format %.4f [expr {1000.0 / $hbm_mhz}]] -name hclk \[get_ports hclk\]"
puts $cx "create_clock -period 4.000 -name mclk \[get_ports mclk\]"
puts $cx "create_clock -period 10.000 -name rclk \[get_ports rclk\]"
close $cx
add_files -fileset constrs_1 -norecurse $out/clocks.xdc
set_property PROCESSING_ORDER EARLY [get_files $out/clocks.xdc]
make_wrapper -files [get_files cl.bd] -top
add_files -norecurse [glob $out/proj/proj.gen/sources_1/bd/cl/hdl/cl_wrapper.v]
set_property top cl_wrapper [current_fileset]
set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context} -objects [get_runs synth_1]
launch_runs synth_1 -jobs 6
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { puts "SYNTH FAILED"; exit 1 }
puts "PROXY_BD SYNTH DONE"
source [file join $here proxy_bd_impl.tcl]
