# Vivado 2026.2 batch build: EBAZ4205 SmolLM-135M Q4G64 FPGA Accelerator
# PRESERVES 100% of verified ENET0 EMIO MII + MDIO + FCLK_CLK3 (25 MHz -> U18)!
# Adds:
#   - M_AXI_GP0 -> axi_q4_gemv_top S_AXI_LITE @ 0x43C0_0000 (64 KB)
#   - S_AXI_HP0 (64-bit) <- axi_q4_gemv_top M_AXI_HP (0x0000_0000..0x0FFF_FFFF DDR3)
#   - FCLK_CLK0 = 100 MHz (PL accelerator clock; check timing slack for 125-143 MHz)

set script_dir [file dirname [file normalize [info script]]]
set root_dir   [file normalize [file join $script_dir ".."]]
set rtl_file   [file join $root_dir "rtl/axi_q4_gemv_top.v"]
set xdc_file   "/home/akshay/Projects/ebaz4205/vivado/ebaz4205.xdc"
set proj_dir   [file join $script_dir "smollm_proj"]
set bit_out    [file join $root_dir "build/smollm_q4.bit"]
set xsa_out    [file join $root_dir "build/smollm_q4.xsa"]

file mkdir [file join $root_dir "build"]
file delete -force $proj_dir
create_project smollm_ebaz4205 $proj_dir -part xc7z010clg400-1 -force

# Add custom Q4G64 GEMV Verilog RTL first so BD can reference it as a module
add_files -norecurse $rtl_file
update_compile_order -fileset sources_1

create_bd_design "system"

# 1) Zynq-7000 PS (exact verified EBAZ4205 config + GP0 + 64-bit HP0)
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
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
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

# 2) PRESERVE ENET0 EMIO -> 4-bit MII + MDIO + 25 MHz PHY Clock (U18)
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

# 3) Reset + Clocks (100 MHz FCLK_CLK0)
set rst0 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_100M]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins rst_ps7_100M/slowest_sync_clk]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins rst_ps7_100M/ext_reset_in]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins processing_system7_0/S_AXI_HP0_ACLK]

# 4) Custom Q4G64 GEMV Accelerator Module Reference
set accel [create_bd_cell -type module -reference axi_q4_gemv_top q4_gemv_0]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins q4_gemv_0/aclk]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] [get_bd_pins q4_gemv_0/aresetn]

# 5) SmartConnect for M_AXI_GP0 -> q4_gemv_0/s_axi (AXI4-Lite)
set smc_gp [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_gp0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_gp
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins smc_gp0/aclk]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] [get_bd_pins smc_gp0/aresetn]
connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] [get_bd_intf_pins smc_gp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_gp0/M00_AXI] [get_bd_intf_pins q4_gemv_0/s_axi]

# 6) SmartConnect for q4_gemv_0/m_axi -> S_AXI_HP0 (64-bit DDR3 read master)
set smc_hp [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_hp0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_hp
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins smc_hp0/aclk]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] [get_bd_pins smc_hp0/aresetn]
connect_bd_intf_net [get_bd_intf_pins q4_gemv_0/m_axi] [get_bd_intf_pins smc_hp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_hp0/M00_AXI] [get_bd_intf_pins processing_system7_0/S_AXI_HP0]

# 7) Explicit Address Assignments
assign_bd_address -offset 0x43C00000 -range 0x00010000 \
    -target_address_space [get_bd_addr_spaces processing_system7_0/Data] \
    [get_bd_addr_segs q4_gemv_0/s_axi/reg0] -force

assign_bd_address -offset 0x00000000 -range 0x10000000 \
    -target_address_space [get_bd_addr_spaces q4_gemv_0/m_axi] \
    [get_bd_addr_segs processing_system7_0/S_AXI_HP0/HP0_DDR_LOWOCM] -force

validate_bd_design
save_bd_design

# Wrapper + XDC
set bd_file [get_files system.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join $proj_dir "smollm_ebaz4205.gen/sources_1/bd/system/hdl/system_wrapper.v"]
set_property top system_wrapper [current_fileset]
add_files -fileset constrs_1 -norecurse $xdc_file
update_compile_order -fileset sources_1

# Build (-jobs 1 compatible with Vivado BASIC tier)
launch_runs impl_1 -to_step write_bitstream -jobs 1
wait_on_run impl_1

if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: impl_1 failed: [get_property STATUS [get_runs impl_1]]"
    exit 1
}

open_run impl_1
report_utilization -file [file join $root_dir "build/utilization.rpt"]
report_timing_summary -file [file join $root_dir "build/timing_summary.rpt"]
file copy -force [file join $proj_dir "smollm_ebaz4205.runs/impl_1/system_wrapper.bit"] $bit_out
write_hw_platform -fixed -include_bit -force -file $xsa_out
puts "SUCCESS: bit=$bit_out xsa=$xsa_out"
exit 0
