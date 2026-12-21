# EBAZ4205 FPGA LLM Inference Engines

Custom RTL accelerators, Yocto Linux bring-up, clean distillation pipeline, and NEON-accelerated C runtimes for running LLMs at high speed on a **~$15 Ebang EBAZ4205** (Xilinx Zynq-7010 `xc7z010clg400-1`, 256 MB 16-bit DDR3-533, 60 `RAMB36E1` = 270 KB BRAM, 80 DSPs, 17,600 LUTs).

---

## Verified Silicon Results (Real Zynq-7010 @ 123.1 MHz)

| Engine | Model | Timing (125 MHz target) | Bandwidth / Core | Speed (End-to-End) | Quality |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **V3 Dual-HP NPU** | `SmolLM2-135M-Instruct` (Q4G64, `80.3 MiB`) | `WNS = +0.132 ns` (41.4% LUT, 13.3% BRAM, 21.3% DSP) | **`1,951 MB/s`** PL kernel (**91.5%** of DDR3-533 peak) | **`17.9 tok/s`** prefill · **`13.3 tok/s`** greedy · **`11.7 tok/s`** sampled | **`0/49,152`** `lm_head` mismatches (`ALL BIT-EXACT`) |
| **V4 BRAM-Resident Looped NPU** | **`Looped-MG+KD-S2` (`3.18M`, BitNet b1.58, 12 loops, `V=8,192`)** | `WNS = +0.047 ns` (36.8% LUT, **52/60 BRAM**, 8.8% DSP) | **`10.82 GMAC/s`** single-mat · **`0 B`** DDR3 weights/loop (`318 µs` preload) | **`239.1 tok/s`** prefill · **`125.4 tok/s`** greedy · **`119.0 tok/s`** sampled | **`87.2/100`** On-Board 7-Dim (`D1=100%`, `D2=95%`, `D3=43.8%`, `D4=100%`, **`0.719` BPB** = `0.000` diff vs BF16 PyTorch!) |

---

## Architecture Highlights

### V3 — Dual-HP Q4G64 Mini-NPU (`smollm_accel/rtl/axi_q4_npu_v3.v`)
- Two parallel AXI HP read ports (`HP0` + `HP1`) + hardware writeback DMA.
- Runs real `SmolLM2-135M-Instruct` (`80.3 MiB`) bit-exact with ARM NEON auxiliary ops and double-buffered DMA overlap (~11–15× faster than ARMv7 NEON CPU).

### V4 — BRAM-Resident 1.58-bit Looped Transformer NPU (`smollm_accel/rtl/axi_ternary_loop_npu_v4.v`)
- Fits an entire shared Llama-style transformer block (`D=256, D_kv=128 (4Q/2KV, hd=64), H=768` = **786,432 ternary weights**) inside **192 KiB `W_BRAM` (48 × `RAMB36E1`)** + **5 KiB `SCALE_BRAM`**.
- **Cross-disciplinary loop optimizations** (selected via controlled 6-variant ablation in `smollm_accel/models/ablation_results.json`):
  - **Strictly Causal Multigrid V-Cycle** (`T → T/2 → T`, skips loops `3..8` on odd tokens in KV-cached decode).
  - **Per-Loop FiLM + Rank-4 Fast-Weight LoRA** (`q, o, gate, down`).
- **Distillation & Clean Zero-Leakage Data:**
  - `78.44M` unique clean tokens (`85.8%` filtered/deduped `TinyStoriesV2-GPT4-train` + `14.2%` strictly disjoint synthetic memory/counting/cause-effect/logic/grammar stories; **`0`** benchmark 7-gram overlaps).
  - Exact 1-to-1 pruned `V=8,192` SmolLM2 vocab KL distillation (`val_ppl = 8.60`) + Stage-2 pure-CE polish (`val_ppl = 6.34`).
- **Runtime (`smollm_accel/sw/v4_loop_run.c`):**
  - Dual-core ARM Cortex-A9 `pthread` 4-row unrolled NEON INT8 `lm_head` + INT8 `mg_down`/`mg_up`.
  - L2-resident per-head **INT8 KV cache** (`384 KiB`) + paired-head NEON GQA + `fast_exp4_neon` softmax/SwiGLU.
  - **StreamingLLM / Attention-Sink sliding window** (`sink=4`, `shift=64`, exact inverse-RoPE compaction) for **unlimited-length generation**.
  - Built-in `--verify`, `--bench` (self-contained 7-dimension quality benchmark), `--repl`, `--profile`, `--fp32-kv`, `--fp32-mg`, and `--no-eos`.

---

## Repository Layout

```text
ebaz4205/
├── docker/, yocto/, dts/, vivado/       # AMD EDF Yocto Linux + EMIO MII Ethernet bring-up
├── run_pipeline.sh, yocto_shell.sh      # Host build helpers
└── smollm_accel/
    ├── rtl/                             # V1–V4 Verilog accelerators
    │   ├── q4_gemv_engine.v
    │   ├── axi_q4_gemv_top.v
    │   ├── axi_q4_npu_v3.v
    │   └── axi_ternary_loop_npu_v4.v
    ├── sim/                             # xsim testbenches (incl. V4 0-DDR-AR check)
    ├── vivado/                          # Vivado TCL build scripts (build_npu_v3.tcl, build_npu_v4.tcl)
    ├── build/                           # Ready-to-flash BOOT-loop-v4.BIN, BOOT-smollm-v3.BIN, BIF, DTS/DTB, timing/util reports
    ├── sw/
    │   ├── v4_loop_run.c                # V4 T4B1/T4B2 runtime (NEON, pthreads, INT8 KV, StreamingLLM, --bench, --repl)
    │   ├── v4_loop_bench.c              # V4 silicon microbenchmark
    │   ├── smollm_run.c                 # V3 SmolLM2-135M runtime
    │   ├── smollm_v3_bench.c            # V3 silicon microbenchmark
    │   ├── build_clean_dataset.py       # Zero-leakage TinyStories + synthetic reasoning dataset pipeline
    │   ├── train_loop_bitnet.py         # Baseline BitNet b1.58 Looped LM trainer + T4B1 exporter
    │   ├── ablation_loop_tricks.py      # Controlled 6-variant loop optimization ablation
    │   ├── train_distill_mg_lora.py     # Stage-1 SmolLM2-135M -> Looped-MG+LoRA KL distillation
    │   ├── train_distill_stage2_polish.py # Stage-2 pure-CE memory/binding polish
    │   ├── export_v4_mg_kd.py           # Exports T4B2 + pruned STOK tokenizer
    │   ├── eval_intelligence_bench.py   # 7-Dimension PyTorch Intelligence Benchmark
    │   ├── export_onboard_bench.py      # Exports self-contained BNC1 benchmark binary
    │   └── export_smollm_q4.py          # V3 SmolLM2-135M Q4G64 exporter
    └── models/                          # Small ready-to-run V4 artifacts & JSON reports
        ├── loop_mg_kd_v4.t4b            # 3.37 MiB distilled V4 model (T4B2)
        ├── loop_mg_kd_v8192.tok         # 126 KiB pruned SmolLM2 STOK tokenizer
        ├── loop_tinystories_v4.t4b      # 494 KiB baseline V4 model (T4B1)
        ├── loop_tinystories.tok         # 16 KiB base tokenizer
        ├── onboard_bench_v8192.bin      # 59 KiB native on-board 7-dim benchmark
        ├── loop_distill_v8192_map.json  # Student-to-teacher token ID map
        ├── ablation_results.json
        ├── intelligence_report.json
        ├── loop_mg_distill_metrics.json
        ├── loop_mg_distill_s2_metrics.json
        └── data/dataset_audit.json
```

*(Large raw datasets, HuggingFace caches, `.pt` checkpoints, `.q4b` weights, Vivado project dirs, `.wic` SD images, and `.lic` license files are excluded via `.gitignore`.)*

---

## Quick Start (Prebuilt V4 on EBAZ4205)

1. Flash `smollm_accel/build/BOOT-loop-v4.BIN` as `/efi/boot.bin` on your EDF Yocto SD card and boot the board.
2. Copy the runtime, model, tokenizer, and benchmark suite:
   ```bash
   scp smollm_accel/sw/v4_loop_run.c \
       smollm_accel/models/loop_mg_kd_v4.t4b \
       smollm_accel/models/loop_mg_kd_v8192.tok \
       smollm_accel/models/onboard_bench_v8192.bin \
       'amd-edf@[<BOARD_IPV6>%enp8s0]:~/'
   ```
3. Compile on the Cortex-A9, verify all 7 BRAM matrices bit-exact, stream text, or run the full 7-dimension benchmark:
   ```bash
   gcc -O2 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -ffast-math -pthread -std=c99 -Wall \
       ~/v4_loop_run.c -o ~/v4_loop_run -lm
   sudo ~/v4_loop_run -m ~/loop_mg_kd_v4.t4b -t ~/loop_mg_kd_v8192.tok --verify --mhz 123
   sudo ~/v4_loop_run -m ~/loop_mg_kd_v4.t4b -t ~/loop_mg_kd_v8192.tok -p "Once upon a time," -n 500 --temp 0.7 --topp 0.9 --no-eos --mhz 123
   sudo ~/v4_loop_run -m ~/loop_mg_kd_v4.t4b -t ~/loop_mg_kd_v8192.tok --bench ~/onboard_bench_v8192.bin --mhz 123
   sudo ~/v4_loop_run -m ~/loop_mg_kd_v4.t4b -t ~/loop_mg_kd_v8192.tok -n 600 --temp 0.7 --topp 0.9 --mhz 123 --repl
   ```

## Rebuilding / Retraining
- **Vivado bitstreams:** `vivado -mode batch -source smollm_accel/vivado/build_npu_v4.tcl` (or `build_npu_v3.tcl`).
- **Dataset + Distillation (CUDA GPU):**
  1. `python smollm_accel/sw/build_clean_dataset.py`
  2. `python smollm_accel/sw/train_distill_mg_lora.py`
  3. `python smollm_accel/sw/train_distill_stage2_polish.py`
  4. `python smollm_accel/sw/export_v4_mg_kd.py`
  5. `python smollm_accel/sw/eval_intelligence_bench.py`
