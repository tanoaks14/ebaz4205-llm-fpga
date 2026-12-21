# Vivado 2026.2 batch build script for EBAZ4205 (xc7z010clg400-1)
# Enables:
#   - 256 MB DDR3 (MT41K128M16JT-125, 16-bit)
#   - UART1 (MIO 24..25, 115200)
#   - SD0 (MIO 40..45, CD on MIO 34) — microSD boot (R2584 -> R2577 mod)
#   - NAND flash NFC0 (MIO 0, 2..14)
#   - ENET0 via EMIO -> MII 4-bit + MDIO (IP101GA PHY @ addr 0)
#   - FCLK_CLK3 = 25 MHz -> PL pin U18 (PHY refclk for crystal-less boards)

set script_dir [file dirname [file normalize [info script]]]
set proj_dir   [file join $script_dir "ebaz4205_proj"]
set xdc_file   [file join $script_dir "ebaz4205.xdc"]
set xsa_file   [file join $script_dir "ebaz4205.xsa"]

file delete -force $proj_dir
create_project ebaz4205 $proj_dir -part xc7z010clg400-1 -force

create_bd_design "system"

# Create Zynq-7000 PS instance
set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]

# Apply automation (creates DDR and FIXED_IO external ports)
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "0" Master "Disable" Slave "Disable"} \
    $ps7

# Configure PS7 for EBAZ4205 hardware
set_property -dict [list \
    CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {33.333333} \
    CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41K128M16 JT-125} \
    CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {16 Bit} \
    CONFIG.PCW_UIPARAM_DDR_MEMORY_TYPE {DDR 3} \
    CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {533.333333} \
    CONFIG.PCW_USE_M_AXI_GP0 {0} \
    CONFIG.PCW_USE_S_AXI_HP0 {0} \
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
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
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

# Bridge 8-bit PS EMIO GMII to 4-bit EBAZ4205 MII (IP101GA PHY)
set txd_slice [create_bd_cell -type ip -vlnv xilinx.com:ip:xlslice:1.0 xlslice_txd]
set_property -dict [list CONFIG.DIN_WIDTH {8} CONFIG.DIN_FROM {3} CONFIG.DIN_TO {0} CONFIG.DOUT_WIDTH {4}] $txd_slice

set rxd_pad [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 xlconstant_rxd_pad]
set_property -dict [list CONFIG.CONST_WIDTH {4} CONFIG.CONST_VAL {0}] $rxd_pad

set rxd_concat [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 xlconcat_rxd]
set_property -dict [list CONFIG.NUM_PORTS {2} CONFIG.IN0_WIDTH {4} CONFIG.IN1_WIDTH {4}] $rxd_concat

set zero1 [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 xlconstant_zero1]
set_property -dict [list CONFIG.CONST_WIDTH {1} CONFIG.CONST_VAL {0}] $zero1

# External MII + MDIO + PHY clock ports matching ebaz4205.xdc
create_bd_port -dir O -from 3 -to 0 enet0_mii_txd
create_bd_port -dir O -from 0 -to 0 enet0_mii_tx_en
create_bd_port -dir I -from 3 -to 0 enet0_mii_rxd
create_bd_port -dir I enet0_mii_rx_dv
create_bd_port -dir I -type clk -freq_hz 25000000 enet0_mii_rx_clk
create_bd_port -dir I -type clk -freq_hz 25000000 enet0_mii_tx_clk
create_bd_port -dir O -type clk enet0_phy_clk

# Wire ENET0 TX
connect_bd_net [get_bd_pins processing_system7_0/ENET0_GMII_TXD] [get_bd_pins xlslice_txd/Din]
connect_bd_net [get_bd_pins xlslice_txd/Dout] [get_bd_ports enet0_mii_txd]
connect_bd_net [get_bd_pins processing_system7_0/ENET0_GMII_TX_EN] [get_bd_ports enet0_mii_tx_en]
connect_bd_net [get_bd_ports enet0_mii_tx_clk] [get_bd_pins processing_system7_0/ENET0_GMII_TX_CLK]

# Wire ENET0 RX
connect_bd_net [get_bd_ports enet0_mii_rxd] [get_bd_pins xlconcat_rxd/In0]
connect_bd_net [get_bd_pins xlconstant_rxd_pad/dout] [get_bd_pins xlconcat_rxd/In1]
connect_bd_net [get_bd_pins xlconcat_rxd/dout] [get_bd_pins processing_system7_0/ENET0_GMII_RXD]
connect_bd_net [get_bd_ports enet0_mii_rx_dv] [get_bd_pins processing_system7_0/ENET0_GMII_RX_DV]
connect_bd_net [get_bd_ports enet0_mii_rx_clk] [get_bd_pins processing_system7_0/ENET0_GMII_RX_CLK]

# Tie unused GMII status signals low
connect_bd_net [get_bd_pins xlconstant_zero1/dout] [get_bd_pins processing_system7_0/ENET0_GMII_RX_ER]
connect_bd_net [get_bd_pins xlconstant_zero1/dout] [get_bd_pins processing_system7_0/ENET0_GMII_COL]
connect_bd_net [get_bd_pins xlconstant_zero1/dout] [get_bd_pins processing_system7_0/ENET0_GMII_CRS]

# Export MDIO interface (ports become MDIO_ETHERNET_0_mdc and MDIO_ETHERNET_0_mdio_io)
make_bd_intf_pins_external -name MDIO_ETHERNET_0 [get_bd_intf_pins processing_system7_0/MDIO_ETHERNET_0]

# Route 25 MHz FCLK_CLK3 out to PL pin U18 for IP101GA PHY clock
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK3] [get_bd_ports enet0_phy_clk]

validate_bd_design
save_bd_design

# Generate wrapper and add XDC constraints
set bd_file [get_files system.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join $proj_dir "ebaz4205.gen/sources_1/bd/system/hdl/system_wrapper.v"]
set_property top system_wrapper [current_fileset]
add_files -fileset constrs_1 -norecurse $xdc_file
update_compile_order -fileset sources_1

# Run synthesis, implementation, and bitstream generation
# (-jobs 1 is compatible with Vivado BASIC tier and still fast on xc7z010)
launch_runs impl_1 -to_step write_bitstream -jobs 1
wait_on_run impl_1

if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: impl_1 failed: [get_property STATUS [get_runs impl_1]]"
    exit 1
}

open_run impl_1
write_hw_platform -fixed -include_bit -force -file $xsa_file
puts "SUCCESS: Exported $xsa_file"
exit 0
