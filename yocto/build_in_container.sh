#!/usr/bin/env bash
set -euo pipefail

PROJ_DIR="/home/akshay/Projects/ebaz4205"
SKILLS="${SKILLS:-/home/akshay/.Xilinx/Vitis/2026.2/ross-ai-skills/skills}"
YOCTO_DIR="${PROJ_DIR}/yocto/yocto-sources"
BUILD_DIR="${YOCTO_DIR}/build"
SDT_DIR="${PROJ_DIR}/dts/sdt_ebaz4205"
MACHINE_NAME="ebaz4205-sdt"
BRANCH="rel-v2026.1"

# Ensure git identity exists for repo/yocto
if ! git config --global user.email >/dev/null 2>&1; then
  git config --global user.email "tanotraakshay@gmail.com"
  git config --global user.name "tanoaks14"
fi

# Guard against Vivado/Vitis env contamination
unset XILINX_VIVADO XILINX_VITIS XILINX_HLS || true

echo "=== [1/4] Fetch AMD EDF Yocto sources (${BRANCH}) ==="
if [[ ! -f "${YOCTO_DIR}/edf-init-build-env" ]]; then
  "${SKILLS}/esw-yocto-source-setup/scripts/fetch_yocto_sources.sh" \
    -b "${BRANCH}" -m default-edf.xml "${YOCTO_DIR}"
else
  echo "Yocto checkout already present at ${YOCTO_DIR}, skipping fetch."
fi

echo "=== [2/4] Initialize Yocto environment ==="
set +u
source "${SKILLS}/esw-yocto-source-setup/scripts/setup_yocto_env.sh" \
  "${YOCTO_DIR}/edf-init-build-env" "${BUILD_DIR}"
set -u

echo "=== [3/4] Generate Yocto machine config (${MACHINE_NAME}) ==="
if [[ ! -s "${SDT_DIR}/system-top.dts" ]]; then
  echo "ERROR: SDT directory missing: ${SDT_DIR}/system-top.dts" >&2
  echo "Generate ebaz4205.xsa (Vivado 2026.1.1 + license) and run gen_sdt.sh first." >&2
  exit 1
fi

export GEN_MACHINE_CONF_PYTHON=/usr/bin/python3
"${SKILLS}/esw-gen-machine-conf/scripts/run_gen_machine_conf.sh" \
  "${SDT_DIR}" --machine-name "${MACHINE_NAME}"

echo "=== [4/4] Build boot artifacts + Zynq-7000 rootfs ==="
"${SKILLS}/esw-yocto-build/scripts/run_edf_build.sh" --env-check -m "${MACHINE_NAME}"
"${SKILLS}/esw-yocto-build/scripts/run_edf_build.sh" --dry-run -m "${MACHINE_NAME}" packagegroup-boot-artifacts
MACHINE="${MACHINE_NAME}" bitbake packagegroup-boot-artifacts
MACHINE=amd-cortexa9thf-neon-common bitbake edf-linux-disk-image

echo "=== DONE ==="
echo "Check deploy outputs under:"
echo "  ${BUILD_DIR}/tmp/deploy/images/${MACHINE_NAME}"
echo "  ${BUILD_DIR}/tmp/deploy/images/amd-cortexa9thf-neon-common"
