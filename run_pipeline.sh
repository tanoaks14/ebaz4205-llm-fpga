#!/usr/bin/env bash
set -euo pipefail

PROJ_DIR="/home/akshay/Projects/ebaz4205"
VIVADO_SETTINGS="/home/akshay/Projects/vivado/2026.2/Vivado/settings64.sh"
SKILLS="/home/akshay/.Xilinx/Vitis/2026.2/ross-ai-skills/skills"

echo "=== Step 1: Vivado 2026.2 -> ebaz4205.xsa (with Ethernet EMIO MII bitstream) ==="
(
  source "${VIVADO_SETTINGS}"
  cd "${PROJ_DIR}/vivado"
  vivado -mode batch -nojournal -log vivado_build.log -source build_xsa.tcl
)

echo "=== Step 2: XSA -> SDT (with ebaz4205.dtsi for SD + Ethernet + UART1 + NAND) ==="
(
  source "${VIVADO_SETTINGS}"
  "${SKILLS}/esw-xsa-to-sdt/scripts/gen_sdt.sh" \
    "${PROJ_DIR}/vivado/ebaz4205.xsa" \
    --custom-dts "${PROJ_DIR}/dts/ebaz4205.dtsi" \
    --clean \
    --outdir "${PROJ_DIR}/dts/sdt_ebaz4205"
)

echo "=== Step 3: Clean Ubuntu 22.04 Yocto container -> machine conf + image ==="
"${PROJ_DIR}/yocto_shell.sh" bash "${PROJ_DIR}/yocto/build_in_container.sh"
