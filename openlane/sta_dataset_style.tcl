# A behavioural copy of the dataset's own <design>.opensta.tcl (itself
# OpenLane/scripts/sta.tcl), with the file names taken from the environment so
# it runs on any hardened design rather than only the 21 published ones.
#
# Reading both corners and then the SPEF is what makes the resulting SDF carry
# genuine min::max triples per arc and non-zero INTERCONNECT delays -- which is
# the entire input to build_graph.py.  A synthesis-only netlist cannot produce
# this, because wire delay does not exist until the design is routed.
#
#   LIB_MIN  fast corner liberty, sky130_fd_sc_hd__ff_n40C_1v95.lib
#   LIB_MAX  slow corner liberty, sky130_fd_sc_hd__ss_100C_1v60.lib
#   NETLIST  routed gate-level verilog
#   TOP      top module name
#   SPEF     extracted parasitics
#   SDC      timing constraints
#   OUT_SDF  SDF to write

set_cmd_units -time ns -capacitance pF -current mA -voltage V -resistance kOhm -distance um

read_liberty -min $::env(LIB_MIN)
read_liberty -max $::env(LIB_MAX)
read_verilog $::env(NETLIST)
link_design $::env(TOP)
read_spef $::env(SPEF)
read_sdc $::env(SDC)

# the dataset stores neither of these -- they print to stdout only, so capture
# the log if you want the reference WNS/TNS to check sta_ref.py against
report_wns
report_tns

write_sdf -digits 20 $::env(OUT_SDF)
exit
