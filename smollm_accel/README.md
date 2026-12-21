# EBAZ4205 SmolLM-135M Q4G64 Inference Accelerator

Custom streaming **4-bit quantized GEMV (`y = W · x`) Verilog accelerator** for the **Ebang EBAZ4205 (Zynq-7010, `xc7z010clg400-1`)**, designed to accelerate **SmolLM2-135M-Instruct** while preserving live **100 Mbps EMIO MII Ethernet**.

## Architecture

- **PS (Dual ARM Cortex-A9 + Linux 6.18):** Ethernet API, tokenizer, RoPE, RMSNorm, SiLU, softmax, KV cache, sampling.
- **PL (`axi_q4_gemv_top.v`):**
  - 16 parallel signed `INT4 × INT8` MAC lanes (tree adder → `INT32` group dot → pipelined `32×32 → 64b` scale multiply → `INT64` row accumulator → arithmetic right shift → `INT32` output BRAM).
  - **On-chip BRAMs:** `X_BRAM` (4096 × `int8`) + `Y_BRAM` (4096 × `int32`).
  - **DMA:** 64-bit AXI4-Full read master on `S_AXI_HP0` (`MAX_BURST_LEN=16`, 4 KB boundary safe).
  - **Ethernet preserved:** `ENET0` EMIO MII + `MDIO` + `FCLK_CLK3` (25 MHz → `U18`) untouched.

## Weight Format (`Q4G64`)

Every SmolLM2-135M projection (`K = 192, 576, 1536`) is an exact multiple of 64.
Each group of 64 weights = **40 bytes (5 × 64-bit AXI beats)** → `5.0 bits/param` (**84.1 MiB** for 134.5M params):

- **Beat 0:** `[31:0]` signed `int32` group scale (`Q0.20`), `[63:32]` reserved (`0`)
- **Beats 1..4:** 16 packed signed 4-bit two's-complement weights per beat (`[3:0]` = w0, ..., `[63:60]` = w15)

## Register Map (`M_AXI_GP0` base `0x43C0_0000`, 64 KB)

| Offset | Name | Access | Description |
|---|---|---|---|
| `0x00` | `CTRL` | R/W | `[0]` `START` (pulse), `[1]` `SOFT_RESET` |
| `0x04` | `STATUS` | RO | `[0]` `BUSY`, `[1]` `DONE`, `[2]` `AXI_ERR` |
| `0x08` | `W_BASE_ADDR` | R/W | Physical DDR3 weight address (8-byte aligned) |
| `0x0C` | `NUM_ROWS` | R/W | Output rows `M` (`1..4096`) |
| `0x10` | `GROUPS_PER_ROW` | R/W | `G = K / 64` (`1..64`) |
| `0x14` | `SCALE_SHIFT` | R/W | Arithmetic right shift (`0..31`) |
| `0x18` | `CYCLE_COUNT` | RO | Exact PL clock cycles on last run |
| `0x1C` | `VERSION` | RO | `0x5134_0100` (`"Q4"` v1.0) |
| `0x20` | `BEATS_READ` | RO | Exact 64-bit AXI beats read |
| `0x4000..0x4FFF` | `X_BRAM` | RW | Input vector (`4096 × int8`) |
| `0x8000..0xBFFF` | `Y_BRAM` | RO | Output vector (`4096 × int32`) |

## Project Layout

- `rtl/axi_q4_gemv_top.v` — Synthesizable Verilog accelerator (AXI4-Lite slave + AXI4-Full 64-bit master)
- `sim/tb_axi_q4_gemv.v` — Self-checking bit-exact testbench (`xsim`: **PASS, 87.5% beat util, 0 errors**)
- `vivado/build_smollm_xsa.tcl` — Vivado 2026.2 bitstream + XSA builder (preserves `ENET0` EMIO)
- `sw/smollm_bench.c` — Scalar CPU vs ARMv7 NEON vs FPGA PL benchmark & bit-exact verifier
- `sw/export_smollm_q4.py` — Quantizes `HuggingFaceTB/SmolLM2-135M-Instruct` to `.q4b`

## Rebuild & Run

```bash
# 1. Simulate RTL in Vivado xsim
source /home/akshay/Projects/vivado/2026.2/Vivado/settings64.sh
cd sim && xvlog ../rtl/axi_q4_gemv_top.v tb_axi_q4_gemv.v && xelab tb_axi_q4_gemv -s tb_sim && xsim tb_sim -R

# 2. Build bitstream + XSA
cd ../vivado && vivado -mode batch -nojournal -log vivado_smollm.log -source build_smollm_xsa.tcl

# 3. Convert .bit -> .bit.bin for Zynq FPGA Manager
bootgen -image smollm.bif -arch zynq -o ../build/smollm_q4.bit.bin -w -process_bitstream bin

# 4. Load live on EBAZ4205 over SSH (Ethernet stays up!)
sudo fpgautil -b /lib/firmware/smollm_q4.bit.bin

# 5. Export SmolLM2-135M-Instruct weights
python3 sw/export_smollm_q4.py
```

## Memory Reservation (for full 84.1 MiB weights on `S_AXI_HP0`)

Add `mem=160M` to U-Boot `bootargs` (or a `no-map` `reserved-memory` node at `0x0A000000`, size `0x06000000`) so Linux uses `160 MiB` (`~114 MiB` free for KV cache + runtime) and the FPGA reads contiguous weights directly from `0x0A000000..0x0FFFFFFF` with zero copying.
