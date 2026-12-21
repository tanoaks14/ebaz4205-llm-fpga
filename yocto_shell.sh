#!/usr/bin/env bash
set -euo pipefail

PROJ_DIR="/home/akshay/Projects/ebaz4205"
SKILLS_DIR="/home/akshay/.Xilinx/Vitis/2026.2/ross-ai-skills"

# Ensure no Vivado/Vitis env vars leak into the Yocto container
exec docker run --rm -it \
  --name ebaz4205-yocto \
  -v "${PROJ_DIR}:${PROJ_DIR}" \
  -v "${SKILLS_DIR}:${SKILLS_DIR}:ro" \
  -w "${PROJ_DIR}/yocto" \
  -e HOME="${HOME}" \
  -e GIT_CONFIG_GLOBAL=/tmp/gitconfig \
  -e SKILLS="${SKILLS_DIR}/skills" \
  ebaz4205-yocto:22.04 \
  "$@"
