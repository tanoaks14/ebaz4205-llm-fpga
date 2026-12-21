## EBAZ4205 (xc7z010clg400-1) verified constraints
## Source: xjtuecho/EBAZ4205 Development/EBAZ4205.xdc + schematic (IP101GA PHY U24)

## Ethernet PHY 25 MHz reference clock (driven by PS FCLK_CLK3 via R1485)
## Safe on boards with Y3 crystal populated because R1485 is unpopulated there.
set_property -dict { PACKAGE_PIN U18 IOSTANDARD LVCMOS33 } [get_ports { enet0_phy_clk }]

## ENET0 MII interface (IP101GA, PHY addr 0)
set_property -dict { PACKAGE_PIN U14 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_rx_clk }]
set_property -dict { PACKAGE_PIN U15 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_tx_clk }]
set_property -dict { PACKAGE_PIN W19 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_tx_en[0] }]
set_property -dict { PACKAGE_PIN W16 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_rx_dv }]
set_property -dict { PACKAGE_PIN Y17 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_rxd[3] }]
set_property -dict { PACKAGE_PIN V17 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_rxd[2] }]
set_property -dict { PACKAGE_PIN V16 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_rxd[1] }]
set_property -dict { PACKAGE_PIN Y16 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_rxd[0] }]
set_property -dict { PACKAGE_PIN Y19 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_txd[3] }]
set_property -dict { PACKAGE_PIN V18 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_txd[2] }]
set_property -dict { PACKAGE_PIN Y18 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_txd[1] }]
set_property -dict { PACKAGE_PIN W18 IOSTANDARD LVCMOS33 } [get_ports { enet0_mii_txd[0] }]

## ENET0 MDIO management interface (IP101GA)
set_property -dict { PACKAGE_PIN W15 IOSTANDARD LVCMOS33 } [get_ports { MDIO_ETHERNET_0_mdc }]
set_property -dict { PACKAGE_PIN Y14 IOSTANDARD LVCMOS33 } [get_ports { MDIO_ETHERNET_0_mdio_io }]

## MII 25 MHz RX/TX clocks arrive on non-MRCC pins (U14/U15)
set_property CLOCK_DEDICATED_ROUTE FALSE [get_nets -hierarchical -filter { NAME =~ *enet0_mii_rx_clk* || NAME =~ *enet0_mii_tx_clk* }]
create_clock -period 40.000 -name enet0_mii_rx_clk [get_ports enet0_mii_rx_clk]
create_clock -period 40.000 -name enet0_mii_tx_clk [get_ports enet0_mii_tx_clk]
set_clock_groups -asynchronous -group [get_clocks enet0_mii_rx_clk] -group [get_clocks enet0_mii_tx_clk]

## Onboard status LEDs (optional tie-off/blink; leave commented if unused)
# set_property -dict { PACKAGE_PIN W13 IOSTANDARD LVCMOS33 } [get_ports { greenLED }]
# set_property -dict { PACKAGE_PIN W14 IOSTANDARD LVCMOS33 } [get_ports { redLED }]
