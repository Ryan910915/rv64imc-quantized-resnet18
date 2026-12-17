# Synthesize the Wally RV64IMC core with SAED32.  Driven by synth.sh through environment variables:
#   WXQ patched Wally, PKG this folder, LIBDB cell library, VARIANT B0|X1|X2|X3, PERIOD clock period in ns,
#   WLM wire load model (default 8000, the smallest in SAED32; "auto" picks one by design area, which gives 540000)
set WLM [expr {[info exists env(WLM)] ? $env(WLM) : "8000"}]
set WALLY $env(WXQ); set PKG $env(PKG); set V $env(VARIANT); set my_period $env(PERIOD)
set_host_options -max_cores 4
suppress_message {VER-130 VER-281 VER-173 VER-274 VER-209 UID-401}
set synthetic_library dw_foundation.sldb
set target_library [list $env(LIBDB)]
set link_library [concat * $target_library $synthetic_library]
set search_path [concat $search_path [list $PKG/config/syn_rv64imc $WALLY/config/shared]]
define_design_lib WORK -path ./WORK
proc die {m} { puts "SYN_FAIL $m"; exit 1 }

set files [concat $WALLY/src/cvw.sv \
  [lsearch -all -inline -not -exact [lsort [glob $WALLY/src/*/*.sv]] $WALLY/src/cvw.sv] \
  [lsort [glob $WALLY/src/*/*/*.sv]] $PKG/config/wallypipelinedcorewrapper.sv]
switch $V {
  B0 { set ok [analyze -format sverilog -library WORK $files] }
  X1 { set ok [analyze -format sverilog -library WORK -define {XQMAC8} $files] }
  X2 { set ok [analyze -format sverilog -library WORK -define {XQMAC8 XREQUANT} $files] }
  X3 { set ok [analyze -format sverilog -library WORK -define {XQMAC8 XREQUANT XQLDMAC} $files] }
  default { die "unknown variant $V" }
}
if {!$ok} { die analyze }
if {![elaborate wallypipelinedcorewrapper -library WORK]} { die elaborate }
current_design wallypipelinedcorewrapper
if {![link]} { die link }

# Constraints follow Wally's own synthDC/scripts/synth.tcl
create_clock -name clk -period $my_period [get_ports clk]
set_false_path -from [get_ports reset]
set ins [remove_from_collection [all_inputs] [get_ports clk]]
set_driving_cell -lib_cell DFFX1_RVT -pin Q $ins
set_load [load_of [get_lib_pins */DFFX1_RVT/D]] [all_outputs]
set_input_delay  0.0 -max -clock clk $ins
set_output_delay 0.0 -max -clock clk [all_outputs]
set_wire_load_mode top
if {$WLM ne "auto"} {
  set auto_wire_load_selection false
  if {![set_wire_load_model -name $WLM]} { die "wire load model $WLM not found" }
}
set_critical_range 0.05 [current_design]
set_fix_multiple_port_nets -all -buffer_constants
set_ungroup [get_cells dut] false

# Hierarchy is kept so that area can be reported per unit
if {![compile_ultra -no_seq_output_inversion -no_autoungroup]} { die compile }

redirect qor.rpt        { report_qor }
redirect area.rpt       { report_area -hierarchy -nosplit }
redirect power.rpt      { report_power -nosplit }
redirect power_hier.rpt { report_power -hierarchy -levels 3 -nosplit }
redirect timing.rpt     { report_timing -nosplit -nworst 1 -max_paths 5 }
redirect wireload.rpt   { report_wire_load -nosplit }
redirect violators.rpt  { report_constraint -all_violators -nosplit }
write_file -format ddc -hierarchy -output core.ddc
write_file -format verilog -hierarchy -output core.v

# Area: from report_area (the design has no area attribute)
redirect -variable ar { report_area -nosplit }
if {![regexp {Total cell area:\s+([0-9.]+)} $ar -> area]} { set area 0 }

# Clock period of the core logic.  Paths that start or end in the cache data and tag arrays are left out, because a
# real chip builds those from SRAM macros, not from the flip-flops synthesized here.  The register file is written on
# the falling edge, so paths between the two edges have half a period.
proc pathline {tag p cyc per} {
  if {[sizeof_collection $p] == 0} { return 0 }
  set s [get_attribute $p slack]
  if {![string is double -strict $s]} { return 0 }
  set r [expr {$per - $s/$cyc}]
  puts [format "SYN_PATH %s slack %.4f required_period %.4f from %s to %s" $tag $s $r \
    [get_object_name [get_attribute $p startpoint]] [get_object_name [get_attribute $p endpoint]]]
  return $r
}
set req 0.0; set which "none"
if {[catch {
  set arr "full_name=~*CacheDataMem* || full_name=~*CacheTagMem*"
  set rck [all_registers -rise_clock clk -clock_pins]; set fck [all_registers -fall_clock clk -clock_pins]
  set rd  [all_registers -rise_clock clk -data_pins];  set fd  [all_registers -fall_clock clk -data_pins]
  set rck [remove_from_collection $rck [filter_collection $rck $arr]]
  set rd  [remove_from_collection $rd  [filter_collection $rd  $arr]]
  foreach {e from to cyc} [list rise->rise $rck $rd 1.0 fall->fall $fck $fd 1.0 rise->fall $rck $fd 0.5 fall->rise $fck $rd 0.5] {
    set r [pathline "core $e" [get_timing_paths -from $from -to $to -max_paths 1] $cyc $my_period]
    if {$r > $req} { set req $r; set which $e }
  }
  redirect timing_core.rpt { report_timing -from $rck -to $rd -max_paths 3 -nosplit }
} e]} { puts "SYN_NOTE core timing failed: $e" }
foreach u {xqmac8 xrequant xqldmac} {
  if {[catch {
    set c [get_cells -quiet -hier -filter "is_hierarchical==true" *$u*]
    if {[sizeof_collection $c] > 0} {
      set p [get_timing_paths -through [get_pins -of_objects $c] -max_paths 1]
      set cyc 1.0
      if {[sizeof_collection $p] > 0 && [string match *regf* [get_object_name [get_attribute $p endpoint]]]} { set cyc 0.5 }
      pathline "through $u" $p $cyc $my_period
      redirect timing_$u.rpt { report_timing -through [get_pins -of_objects $c] -max_paths 1 -nosplit }
    }
  } e]} { puts "SYN_NOTE through $u failed: $e" }
}
if {$req <= 0} { set req $my_period }
puts [format "SYN_RESULT %s %.3f %.1f %.4f %.1f %s %s" $V $my_period $area $req [expr {1000.0/$req}] $which $WLM]
puts "SYN_OK"
exit 0
