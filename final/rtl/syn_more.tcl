# Driven by syn_more.sh.  Reads core.ddc of each variant at 2.0 ns; prints lines that start with MORE.
set B $env(B)
set_host_options -max_cores 4
set target_library [list $env(LIBDB)]
set synthetic_library dw_foundation.sldb
set link_library [concat * $target_library $synthetic_library]
proc say {s} { puts "MORE $s" }
proc pathline {tag p cyc per} {
  if {[sizeof_collection $p] == 0} { say "$tag none"; return }
  set s [get_attribute $p slack]
  if {![string is double -strict $s]} { say "$tag unconstrained"; return }
  say [format "%s slack %.4f required_period %.4f from %s to %s" $tag $s [expr {$per - $s/$cyc}] \
    [get_object_name [get_attribute $p startpoint]] [get_object_name [get_attribute $p endpoint]]]
}
foreach v {B0 X1 X2 X3} {
  set f $B/${v}_2.0/core.ddc
  if {![file exists $f]} { say "$v no core.ddc"; continue }
  remove_design -all
  read_ddc $f
  current_design wallypipelinedcorewrapper
  link
  set per [get_attribute [get_clocks clk] period]
  # Core logic only: leave out paths that start or end in the cache data and tag arrays, which a real chip
  # builds from SRAM macros rather than from the flip-flops synthesized here.
  if {[catch {
    set arr "full_name=~*CacheDataMem* || full_name=~*CacheTagMem*"
    set rck [all_registers -rise_clock clk -clock_pins]; set fck [all_registers -fall_clock clk -clock_pins]
    set rd  [all_registers -rise_clock clk -data_pins];  set fd  [all_registers -fall_clock clk -data_pins]
    set rck [remove_from_collection $rck [filter_collection $rck $arr]]
    set rd  [remove_from_collection $rd  [filter_collection $rd  $arr]]
    say "$v registers: rise [sizeof_collection $rck] fall [sizeof_collection $fck] (cache arrays left out)"
    pathline "$v core rise->rise" [get_timing_paths -from $rck -to $rd -max_paths 1] 1.0 $per
    pathline "$v core fall->fall" [get_timing_paths -from $fck -to $fd -max_paths 1] 1.0 $per
    pathline "$v core rise->fall" [get_timing_paths -from $rck -to $fd -max_paths 1] 0.5 $per
    pathline "$v core fall->rise" [get_timing_paths -from $fck -to $rd -max_paths 1] 0.5 $per
    redirect timing_core_$v.rpt { report_timing -from $rck -to $rd -max_paths 3 -nosplit }
  } e]} { say "$v core timing failed: $e" }
  # The worst path through each custom unit (slack at 2.0 ns; a path ending in the register file has half a period)
  foreach u {xqmac8 xrequant xqldmac} {
    if {[catch {
      set c [get_cells -quiet -hier -filter "is_hierarchical==true" *$u*]
      if {[sizeof_collection $c] > 0} {
        set p [get_timing_paths -through [get_pins -of_objects $c] -max_paths 1]
        set cyc 1.0
        if {[sizeof_collection $p] > 0 && [string match *regf* [get_object_name [get_attribute $p endpoint]]]} { set cyc 0.5 }
        pathline "$v through $u" $p $cyc $per
        redirect timing_${u}_$v.rpt { report_timing -through [get_pins -of_objects $c] -max_paths 1 -nosplit }
      }
    } e]} { say "$v through $u failed: $e" }
  }
}
if {[catch {
  read_db $env(SRAMDB)
  foreach_in_collection c [get_lib_cells -quiet */SRAM*] { say [format "sram %s area %s" [get_object_name $c] [get_attribute $c area]] }
} e]} { say "sram list failed: $e" }
exit 0
