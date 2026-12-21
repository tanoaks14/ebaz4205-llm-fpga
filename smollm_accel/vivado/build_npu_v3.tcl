# Vivado 2026.2 batch build: EBAZ4205 V3 Dual-HP Mini-NPU with Fused SwiGLU & WB DMA
# Preserves 100% of verified ENET0 EMIO MII + MDIO + FCLK_CLK3 (25 MHz -> U18)!
# Enables:
#   - M_AXI_GP0 -> npu_v3/s_axi  @ 0x43C0_0000 (64 KB)
#   - S_AXI_HP0 (64-bit) <- npu_v3/m_axi0 (Engine 0 read + WB DMA write)
#   - S_AXI_HP1 (64-bit) <- npu_v3/m_axi1 (Engine 1 read)
#   - FCLK_CLK0 = 125 MHz timing target

set script_dir [file dirname [file normalize [info script]]]
set root_dir   [file normalize [file join $script_dir ".."]]
set eng_file   [file join $root_dir "rtl/q4_gemv_engine.v"]
set top_file   [file join $root_dir "rtl/axi_q4_npu_v3.v"]
set xdc_file   "/home/akshay/Projects/ebaz4205/vivado/ebaz4205.xdc"
set proj_dir   [file join $script_dir "npu_v3_proj"]
set bit_out    [file join $root_dir "build/npu_v3.bit"]
set xsa_out    [file join $root_dir "build/npu_v3.xsa"]

file delete -force $proj_dir
create_project npu_v3_ebaz4205 $proj_dir -part xc7z010clg400-1 -force

add_files -norecurse [list $eng_file $top_file]
update_compile_order -fileset sources_1

create_bd_design "system"

set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "0" Master "Disable" Slave "Disable"} \
    $ps7

set_property -dict [list \
    CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {33.333333} \
    CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41K128M16 JT-125} \
    CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {16 Bit} \
    CONFIG.PCW_UIPARAM_DDR_MEMORY_TYPE {DDR 3} \
    CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {533.333333} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP1 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_S_AXI_HP1_DATA_WIDTH {64} \
    CONFIG.PCW_UART1_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_UART1_UART1_IO {MIO 24 .. 25} \
    CONFIG.PCW_UART1_GRP_FULL_ENABLE {0} \
    CONFIG.PCW_SD0_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_SD0_SD0_IO {MIO 40 .. 45} \
    CONFIG.PCW_SD0_GRP_CD_ENABLE {1} \
    CONFIG.PCW_SD0_GRP_CD_IO {MIO 34} \
    CONFIG.PCW_SD0_GRP_WP_ENABLE {0} \
    CONFIG.PCW_SD0_GRP_POW_ENABLE {0} \
    CONFIG.PCW_NAND_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_NAND_NAND_IO {MIO 0 2.. 14} \
    CONFIG.PCW_NAND_GRP_D8_ENABLE {0} \
    CONFIG.PCW_ENET0_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_ENET0_ENET0_IO {EMIO} \
    CONFIG.PCW_ENET0_GRP_MDIO_ENABLE {1} \
    CONFIG.PCW_ENET0_GRP_MDIO_IO {EMIO} \
    CONFIG.PCW_ENET0_PERIPHERAL_FREQMHZ {100 Mbps} \
    CONFIG.PCW_ENET0_PERIPHERAL_CLKSRC {External} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
    CONFIG.PCW_EN_CLK3_PORT {1} \
    CONFIG.PCW_EN_RST0_PORT {1} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {125} \
    CONFIG.PCW_FPGA3_PERIPHERAL_FREQMHZ {25} \
    CONFIG.PCW_GPIO_MIO_GPIO_ENABLE {1} \
    CONFIG.PCW_GPIO_MIO_GPIO_IO {MIO} \
    CONFIG.PCW_PRESET_BANK0_VOLTAGE {LVCMOS 3.3V} \
    CONFIG.PCW_PRESET_BANK1_VOLTAGE {LVCMOS 3.3V} \
    CONFIG.PCW_MIO_24_PULLUP {enabled} \
    CONFIG.PCW_MIO_25_PULLUP {enabled} \
    CONFIG.PCW_MIO_34_PULLUP {enabled} \
    CONFIG.PCW_MIO_40_PULLUP {enabled} \
    CONFIG.PCW_MIO_41_PULLUP {enabled} \
    CONFIG.PCW_MIO_42_PULLUP {enabled} \
    CONFIG.PCW_MIO_43_PULLUP {enabled} \
    CONFIG.PCW_MIO_44_PULLUP {enabled} \
    CONFIG.PCW_MIO_45_PULLUP {enabled} \
] $ps7

# PRESERVE ENET0 EMIO -> 4-bit MII + MDIO + 25 MHz PHY Clock (U18)
set txd_slice [create_bd_cell -type ip -vlnv xilinx.com:ip:xlslice:1.0 xlslice_txd]
set_property -dict [list CONFIG.DIN_WIDTH {8} CONFIG.DIN_FROM {3} CONFIG.DIN_TO {0} CONFIG.DOUT_WIDTH {4}] $txd_slice
set rxd_pad [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 xlconstant_rxd_pad]
set_property -dict [list CONFIG.CONST_WIDTH {4} CONFIG.CONST_VAL {0}] $rxd_pad
set rxd_concat [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 xlconcat_rxd]
set_property -dict [list CONFIG.NUM_PORTS {2} CONFIG.IN0_WIDTH {4} CONFIG.IN1_WIDTH {4}] $rxd_concat
set zero1 [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 xlconstant_zero1]
set_property -dict [list CONFIG.CONST_WIDTH {1} CONFIG.CONST_VAL {0}] $zero1

create_bd_port -dir O -from 3 -to 0 enet0_mii_txd
create_bd_port -dir O -from 0 -to 0 enet0_mii_tx_en
create_bd_port -dir I -from 3 -to 0 enet0_mii_rxd
create_bd_port -dir I enet0_mii_rx_dv
create_bd_port -dir I -type clk -freq_hz 25000000 enet0_mii_rx_clk
create_bd_port -dir I -type clk -freq_hz 25000000 enet0_mii_tx_clk
create_bd_port -dir O -type clk enet0_phy_clk

connect_bd_net [get_bd_pins processing_system7_0/ENET0_GMII_TXD] [get_bd_pins xlslice_txd/Din]
connect_bd_net [get_bd_pins xlslice_txd/Dout] [get_bd_ports enet0_mii_txd]
connect_bd_net [get_bd_pins processing_system7_0/ENET0_GMII_TX_EN] [get_bd_ports enet0_mii_tx_en]
connect_bd_net [get_bd_ports enet0_mii_tx_clk] [get_bd_pins processing_system7_0/ENET0_GMII_TX_CLK]
connect_bd_net [get_bd_ports enet0_mii_rxd] [get_bd_pins xlconcat_rxd/In0]
connect_bd_net [get_bd_pins xlconstant_rxd_pad/dout] [get_bd_pins xlconcat_rxd/In1]
connect_bd_net [get_bd_pins xlconcat_rxd/dout] [get_bd_pins processing_system7_0/ENET0_GMII_RXD]
connect_bd_net [get_bd_ports enet0_mii_rx_dv] [get_bd_pins processing_system7_0/ENET0_GMII_RX_DV]
connect_bd_net [get_bd_ports enet0_mii_rx_clk] [get_bd_pins processing_system7_0/ENET0_GMII_RX_CLK]
connect_bd_net [get_bd_pins xlconstant_zero1/dout] [get_bd_pins processing_system7_0/ENET0_GMII_RX_ER]
connect_bd_net [get_bd_pins xlconstant_zero1/dout] [get_bd_pins processing_system7_0/ENET0_GMII_COL]
connect_bd_net [get_bd_pins xlconstant_zero1/dout] [get_bd_pins processing_system7_0/ENET0_GMII_CRS]
make_bd_intf_pins_external -name MDIO_ETHERNET_0 [get_bd_intf_pins processing_system7_0/MDIO_ETHERNET_0]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK3] [get_bd_ports enet0_phy_clk]

# Reset + clocks
set rst0 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_0]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins rst_ps7_0/slowest_sync_clk]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins rst_ps7_0/ext_reset_in]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins processing_system7_0/S_AXI_HP0_ACLK]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins processing_system7_0/S_AXI_HP1_ACLK]

# Instantiate V3 Dual-HP NPU
set npu [create_bd_cell -type module -reference axi_q4_npu_v3 npu_v3_0]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins npu_v3_0/aclk]
connect_bd_net [get_bd_pins rst_ps7_0/peripheral_aresetn] [get_bd_pins npu_v3_0/aresetn]

# SmartConnect GP0 (control)
set smc_gp [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_gp0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_gp
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins smc_gp0/aclk]
connect_bd_net [get_bd_pins rst_ps7_0/peripheral_aresetn] [get_bd_pins smc_gp0/aresetn]
connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] [get_bd_intf_pins smc_gp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_gp0/M00_AXI] [get_bd_intf_pins npu_v3_0/s_axi]

# SmartConnect HP0 (Engine 0 read + Writeback DMA write)
set smc_hp0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_hp0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_hp0
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins smc_hp0/aclk]
connect_bd_net [get_bd_pins rst_ps7_0/peripheral_aresetn] [get_bd_pins smc_hp0/aresetn]
connect_bd_intf_net [get_bd_intf_pins npu_v3_0/m_axi0] [get_bd_intf_pins smc_hp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_hp0/M00_AXI] [get_bd_intf_pins processing_system7_0/S_AXI_HP0]

# SmartConnect HP1 (Engine 1 read)
set smc_hp1 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_hp1]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_hp1
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins smc_hp1/aclk]
connect_bd_net [get_bd_pins rst_ps7_0/peripheral_aresetn] [get_bd_pins smc_hp1/aresetn]
connect_bd_intf_net [get_bd_intf_pins npu_v3_0/m_axi1] [get_bd_intf_pins smc_hp1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_hp1/M00_AXI] [get_bd_intf_pins processing_system7_0/S_AXI_HP1]

# Explicit Address Assignments
assign_bd_address -offset 0x43C00000 -range 0x00010000 \
    -target_address_space [get_bd_addr_spaces processing_system7_0/Data] \
    [get_bd_addr_segs npu_v3_0/s_axi/reg0] -force

assign_bd_address -offset 0x00000000 -range 0x10000000 \
    -target_address_space [get_bd_addr_spaces npu_v3_0/m_axi0] \
    [get_bd_addr_segs processing_system7_0/S_AXI_HP0/HP0_DDR_LOWOCM] -force

assign_bd_address -offset 0x00000000 -range 0x10000000 \
    -target_address_space [get_bd_addr_spaces npu_v3_0/m_axi1] \
    [get_bd_addr_segs processing_system7_0/S_AXI_HP1/HP1_DDR_LOWOCM] -force

validate_bd_design
save_bd_design

set bd_file [get_files system.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join $proj_dir "npu_v3_ebaz4205.gen/sources_1/bd/system/hdl/system_wrapper.v"]
set_property top system_wrapper [current_fileset]
add_files -fileset constrs_1 -norecurse $xdc_file
update_compile_order -fileset sources_1

set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 1
wait_on_run impl_1

if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: impl_1 failed: [get_property STATUS [get_runs impl_1]]"
    exit 1
}

open_run impl_1
report_utilization -file [file join $root_dir "build/utilization_v3.rpt"]
report_timing_summary -file [file join $root_dir "build/timing_summary_v3.rpt"]
file copy -force [file join $proj_dir "npu_v3_ebaz4205.runs/impl_1/system_wrapper.bit"] $bit_out
write_hw_platform -fixed -include_bit -force -file $xsa_out
puts "SUCCESS: bit=$bit_out xsa=$xsa_out"
exit 0
