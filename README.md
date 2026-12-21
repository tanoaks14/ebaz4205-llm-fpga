# Teaching a $15 Mining Board to Tell Stories at 125 Tokens per Second

This repository documents how we took an Ebang EBAZ4205 — a surplus Bitcoin miner control board built around a tiny Xilinx Zynq-7010 (`xc7z010clg400-1`) — and turned it from a `0.50 tok/s` scalar CPU into a standalone **`125.4 tok/s`** (`239.1 tok/s` prefill, unlimited context via StreamingLLM) FPGA language-model engine with **`87.2/100`** on-board intelligence.

Everything on this chip is painfully small by modern AI standards:

- Two ARM Cortex-A9 cores at `667 MHz` (32-bit ARMv7 + NEON)
- `256 MB` of 16-bit `DDR3-533` (shared between Linux, weights, and KV cache)
- `17,600` LUTs, `80` DSP48E1 slices, and `60` `RAMB36E1` blocks (`270 KiB` total on-chip BRAM)

Working inside those constraints forced us to make every architectural choice from first principles — and to abandon our first approach the moment the math proved we had hit a wall.

## Headline Silicon Results (Real Zynq-7010 @ 123.1 MHz)

| Engine | Model | Timing (125 MHz target) | Memory / Core | Speed (End-to-End) | Quality |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Scalar ARMv7 CPU | `SmolLM2-135M` (Q4G64) | -- | `41.9 MB/s` | `0.50 tok/s` | Baseline |
| ARMv7 NEON CPU | `SmolLM2-135M` (Q4G64) | -- | `55.9 MB/s` | `0.67 tok/s` | Bit-exact |
| **V3 Dual-HP NPU** | `SmolLM2-135M-Instruct` (`80.3 MiB`) | `WNS = +0.132 ns` (41.4% LUT, 13.3% BRAM, 21.3% DSP) | `1,951.4 MB/s` PL (`91.5%` DDR3 peak) | `17.9 tok/s` prefill, `13.3 tok/s` greedy, `11.7 tok/s` sampled | `0/49,152` `lm_head` mismatches |
| **V4 BRAM-Resident Looped NPU** | `Looped-MG+KD-S2` (`3.18M`, BitNet b1.58, `V=8,192`) | `WNS = +0.047 ns` (36.8% LUT, `52/60` BRAM, 8.8% DSP) | `10.82 GMAC/s` single-matrix, `0 B` DDR3 weights/loop | **`239.1 tok/s` prefill, `125.4 tok/s` greedy, `119.0 tok/s` sampled** | **`87.2/100`** on-board (`0.719` BPB, `0.000` diff vs BF16 PyTorch) |

---

## Chapter 1: Waking Up the Mining Board

Before writing a single line of accelerator RTL, we had to make the board behave like a normal Linux computer. EBAZ4205 boards ship strapped for NAND boot with no SD card socket populated or resistor-strapped for SD. Moving one boot-mode resistor (`R2584` to `R2577`) switched the Zynq-7010 to boot from microSD.

From there, we built a custom AMD EDF Yocto image (`rel-v2026.1`) with:

- **100 Mbps Ethernet routed over EMIO MII** (`end0`) directly through the FPGA fabric, because the board's RJ45 PHY is wired to PL pins rather than MIO.
- **A `96 MiB` contiguous `no-map` `reserved-memory` window** at `0x0A00_0000` in the device tree so Linux never touches the DMA buffer where we load quantized weights and receive hardware writebacks.
- **Rollback safety** at `/efi/boot.bin.bak` and `~/BOOT-smollm-v3.BIN` so testing new bitstreams never leaves the board unbootable.

Once we could `ssh` in over IPv6 link-local and stream weights into `0x0A00_0000`, the real experiment started: how fast could we run a real LLM?

---

## Chapter 2: Hitting the DDR3 Wall (V1 to V3, `SmolLM2-135M-Instruct`)

Our first goal was uncompromising: run a real, unmodified pretrained instruction model — `SmolLM2-135M-Instruct` — directly on the Zynq-7010. In 4-bit group-64 quantization (`Q4G64`, `SQ4B` format), the model fits in `80.29 MiB` inside our `96 MiB` DMA window.

### The Memory Bandwidth Math

Generating one token with a standard dense transformer requires reading every weight from DDR3 once. The Zynq-7010's 16-bit DDR3-1066 interface (`533.3 MHz` clock, double data rate = `1,066.7 MT/s`, `2` bytes wide) has a hard theoretical ceiling:

```math
B_{\text{peak}} = 533.3\text{ MHz} \times 2\text{ transfers/clk} \times 2\text{ B/transfer} \approx 2{,}133\text{ MB/s}
```

Reading `84.1 MB` per token at peak bandwidth puts an unbreakable roof on autoregressive decode:

```math
R_{\text{max}} = \frac{2{,}133\text{ MB/s}}{84.1\text{ MB/token}} \approx 25.4\text{ tok/s}
```

No amount of LUTs or DSPs can push a streaming dense `135M` model past that roof on a single 16-bit DDR3 channel. Our job in V1 through V3 was to get as close to that physical limit as possible.

### V3 Architecture: Dual-HP Parallel Q4G64 Mini-NPU

```mermaid
flowchart LR
    DDR["DDR3-533 (96 MiB reserved @ 0x0A00_0000)"]
    HP0["AXI HP0 (64-bit Read)"]
    HP1["AXI HP1 (64-bit Read)"]
    E0["Q4G64 Engine 0 (Even Rows)"]
    E1["Q4G64 Engine 1 (Odd Rows)"]
    X0["x0_bram (SDP Mirror)"]
    X1["x1_bram (SDP Mirror)"]
    YB["Y_BRAM + WB DMA"]
    CPU["ARM Cortex-A9 (NEON RMSNorm, RoPE, GQA, SwiGLU)"]

    DDR --> HP0 --> E0
    DDR --> HP1 --> E1
    X0 --> E0
    X1 --> E1
    E0 --> YB
    E1 --> YB
    YB --> DDR
    DDR <--> CPU
```

### Bugs That Taught Us Real Hardware Lessons

- **Vivado quietly optimizing away a BRAM enable:** Our first dual-port `x_bram` design had Vivado synthesis tie `e0_x_en` high (`ENBWREN = <const1>`), corrupting reads silently in hardware even though behavioral simulation looked fine. Splitting `x_bram` into two mirrored simple dual-port (SDP) copies (`x0_bram`, `x1_bram`) fixed it permanently — and we used SDP BRAMs everywhere in V4 from day one.
- **AXI-Lite read address off-by-one:** SmartConnect advanced `s_axi_araddr` before the BRAM registered output settled, shifting every `Y_BRAM` read by `+1`. Adding a latched `ar_y_idx` and a 2-cycle `ar_state` FSM eliminated the skew in both V3 and V4.
- **The 12-bit wrap in `lm_head`:** Running `LM_HEAD_TILE = 4096` produced `24,575 / 49,152` mismatches because `4096[11:0] == 0` zeroed every odd row inside V3's `TOP_WB` counter. Setting `LM_HEAD_TILE = 2048` in `smollm_run.c` instantly brought `lm_head` to **`0 / 49,152` mismatches (`PASS: ALL BIT-EXACT`)**.

### Where V3 Landed

On real silicon at `123.1 MHz` (`WNS = +0.132 ns` at `125 MHz`), V3 hit:

- **`1,951.4 MB/s`** PL kernel bandwidth (`91.5%` of DDR3 peak)
- **`1,565.8 MB/s`** fused 3-op FFN (`gate -> up + SwiGLU -> down + WB`, zero CPU intermediate copy)
- **`13.26 tok/s`** greedy decode (`"The capital of France is Paris."`), **`11.69 tok/s`** sampled, **`17.94 tok/s`** prefill
- **`11-15x`** faster than ARMv7 NEON CPU — and roughly halfway to the theoretical DDR3 speed-of-light once CPU attention/norms and `lm_head` were included.

---

## Chapter 3: Escaping DDR3 Entirely (V4 BRAM-Resident Looped Transformer)

At `13.3 tok/s`, we were no longer compute-bound or even RTL-bound. We were paying the DDR3 tax on every single token. So we asked a different question:

> What if the entire transformer block lived inside the Zynq-7010's `270 KiB` of on-chip BRAM, and we looped it `L = 12` times instead of fetching `12` separate layers from DDR3?

```mermaid
flowchart TD
    Q{"Design Fork: How to break 13 tok/s on Zynq-7010?"}
    Q -->|"Stream unique layers from DDR3 (V3)"| V3["SmolLM2-135M 80.3 MiB - DDR3 wall ~25 tok/s peak, measured 13.3 tok/s"]
    Q -->|"Fit 1 shared block in BRAM and loop L=12 (V4)"| V4["BitNet b1.58 Ternary Core 192 KiB - 0 B DDR3 weights/loop, measured 125.4 tok/s"]
```

### The Exact BRAM Fit Math

A Llama-style shared transformer block with hidden size $D = 256$, grouped-query attention $D_{\text{kv}} = 128$ (`4` Q heads, `2` KV heads, head dim $d_h = 64$), and SwiGLU FFN width $H = 768$ contains:

```math
N_w = \underbrace{D^2}_{Q} + \underbrace{D D_{\text{kv}}}_{K} + \underbrace{D D_{\text{kv}}}_{V} + \underbrace{D^2}_{O} + \underbrace{D H}_{\text{gate}} + \underbrace{D H}_{\text{up}} + \underbrace{H D}_{\text{down}}
```

```math
N_w = 2(256^2) + 2(256 \times 128) + 3(256 \times 768) = 131{,}072 + 65{,}536 + 589{,}824 = 786{,}432\text{ weights}
```

Using **BitNet b1.58** ternary weights $w \in \lbrace -1, 0, +1 \rbrace$, each weight packs into `2 bits` (`+1 = 01`, `0 = 00`, `-1 = 11`):

```math
\text{Size}(W_{\text{BRAM}}) = 786{,}432 \times \frac{2\text{ bits}}{8\text{ bits/B}} = 196{,}608\text{ B} = 192\text{ KiB}
```

One `RAMB36E1` holds `4 KiB` of usable data width, so `192 KiB` maps cleanly onto **`48` of the Zynq-7010's `60` BRAMs**:

| On-Chip Memory | `RAMB36E1` Blocks | Capacity | Contents |
| :--- | :---: | :---: | :--- |
| `W_BRAM` | `48` | `192 KiB` | All 7 ternary matrices (`q, k, v, o, gate, up, down`) |
| `SCALE_BRAM` | `2` | `8 KiB` | Per-row `int16` quantization scales (`2,560` used) |
| `Y_BRAM` | `1` | `4 KiB` | Output accumulator buffer |
| `GATE_BRAM` | `1` | `4 KiB` | Intermediate `silu(gate)` buffer for autonomous looped FFN |
| **Total** | **`52 / 60`** | **`86.7%`** | Leaves `8` BRAMs, `63.2%` LUTs, and `91.2%` DSPs free |

### BitNet b1.58 Ternary Arithmetic in Hardware

Because weights are strictly $\lbrace -1, 0, +1 \rbrace$, matrix multiplication needs **no multipliers in the inner MAC loop** — just conditional add, subtract, or skip, processing `128` MACs per cycle (`15.8 GMAC/s` peak at `123.1 MHz`).

During training (via Straight-Through Estimator), each weight matrix $W$ is quantized by its mean absolute value $\gamma$:

```math
\gamma = \frac{1}{MK} \sum_{r,k} |W_{r,k}|, \qquad \widetilde{W}_{r,k} = \text{clip}\left(\text{round}\left(\frac{W_{r,k}}{\gamma}\right), -1, +1\right)
```

Activations $x \in \mathbb{R}^K$ are quantized per vector to signed `int8` with scale $s_x = \frac{\max_k |x_k|}{127}$. On the FPGA, each row accumulates strictly in `int32`, multiplies once by its fixed-point row scale $S_r = \text{round}(s_{w,r} \cdot 2^{q_{\text{bits}}})$ (`q_bits = 14`), and shifts right by `shift = 6`:

```math
y_r = \left\lfloor \frac{\left(\sum_{k=0}^{K-1} \widetilde{W}_{r,k} x_{q,k}\right) S_r}{2^{\text{shift}}} \right\rfloor, \qquad \hat{y}_r = y_r \cdot s_x \cdot 2^{\text{shift} - q_{\text{bits}}}
```

With `max_i16 = 5,296` and `K = 768`, the worst-case shifted output is `8,071,104` — more than `260x` below signed `int32` overflow.

### V4 Silicon Microbenchmarks (`123.1 MHz`, `WNS = +0.047 ns` @ 125 MHz)

- One-time preload into BRAM: **`318 us`** (then `0 B` of DDR3 weight reads for the rest of the session)
- `Down FFN (256x768)`: **`18.2 us`** PL kernel (`10.82 GMAC/s`), `23.9 us` end-to-end (`155x` vs CPU)
- `Gate / Up FFN (768x256)`: **`29.4 us`** PL kernel
- `Q / O proj (256x256)`: **`9.9 us`** PL kernel; `K / V proj (128x256)`: **`5.0 us`** PL kernel
- Autonomous `CMD_LOOP_FFN` (`L = 12` loops, zero DDR3 reads): **`1.53 ms`** (`652 tok/s`, **`81.7x`** vs CPU)

---

## Chapter 4: Teaching a 192 KiB Core to Think

Having a fast BRAM-resident core is useless if it outputs babble. A naive 12-loop baseline (`Looped-Base 1.06M`, trained on TinyStories) scored `68.9/100` on our 7-dimension benchmark — coherent enough to read, but weak on commonsense (`70%`), logic (`56%`), and memory (`25%`).

### Step 1: Controlled Ablation of Cross-Disciplinary Loop Tricks

Because a looped transformer is an iterative dynamical system, we tested ideas borrowed from PDE solvers, numerical analysis, control theory, DSP, CPU design, and neuroscience — all under identical seeds, batches, and BF16 training (`600` steps, `7.37M` tokens each, `smollm_accel/sw/ablation_loop_tricks.py`):

| Variant | Val PPL (lower is better) | Delta vs Baseline | Train Speed | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **`multigrid_vcycle` (PDE solvers)** | **`20.42`** | **`-4.17`** | **`100.7k tok/s` (`+17.5%`)** | **Runaway winner — better and faster** |
| `film_lora` (per-loop fast weights) | `23.53` | `-1.05` | -- | Strong win, breaks "same weights" ceiling |
| `baseline` | `24.59` | `0.00` | `85.7k tok/s` | Reference |
| `pid_momentum` (control / ODE) | `25.18` | `+0.59` | -- | Hurt short-context convergence |
| `combo_v4_ready` | `25.19` | `+0.60` | -- | Worse than baseline |
| `dyn_rope` (frequency sweep) | `27.20` | `+2.61` | -- | Hurt short-context quality |

Two things stood out immediately. First, some clever ideas actively hurt when tested fairly (`dyn_rope`, `pid_momentum`), so we threw them out without sentiment. Second, **Causal Multigrid V-Cycle** paired with **per-loop FiLM and Rank-4 LoRA** dropped perplexity massively while actually *reducing* compute.

### Strictly Causal Multigrid V-Cycle + Odd-Token Skip

In Finite Element Analysis, iterating only on a fine mesh wastes time passing global information across neighbors. A V-Cycle fixes this: resolve locally at full resolution, downsample to plan globally at half resolution, then upsample back to finish locally.

To keep autoregressive decoding **strictly causal** (zero peeking at future tokens), we left-pad the hidden state $x \in \mathbb{R}^{T \times D}$ with one zero vector:

```math
x_{\text{pad}} = [0, x_0, x_1, \dots, x_{T-1}]
```

At loop $\ell = 3$, we downsample by averaging consecutive pairs in $x_{\text{pad}}$:

```math
x_c[j] = W_{\text{down}} \cdot \frac{x_{\text{pad}}[2j] + x_{\text{pad}}[2j+1]}{2}
```

Because $x_{\text{pad}}[2j] = x_{2j-1}$ and $x_{\text{pad}}[2j+1] = x_{2j}$, coarse token $j$ **only sees fine positions $\le 2j$**. We verified causality with a perturbation test before every training run: perturbing token $t$ produced `max_diff = 0.00e+00` on all logits at positions $< t$.

After running loops $\ell = 3 \dots 8$ at half sequence length ($T/2$), we upsample by repeating each coarse vector twice and fuse with a learned sigmoid gate:

```math
x_u[2j] = x_u[2j+1] = W_{\text{up}} x_c[j], \qquad x \leftarrow x_{\text{fine}} + \sigma(g) \odot x_u
```

Here is the hardware payoff during autoregressive token-by-token generation: on every **odd** token ($t = 2j+1$), $x_u[2j+1]$ is **identical** to the $x_u[2j]$ we already computed on the previous even token. So the runtime caches $x_u[2j]$ and **skips loops `3..8` completely** on odd tokens — cutting average loops per token from **`12` to `9`** (`25%` fewer FPGA calls and `4x` cheaper coarse attention) with **zero approximation**.

```mermaid
flowchart LR
    IN["Input Token (pos)"] --> L02["Loops 0..2 (Fine, cur_pos = pos)"]
    L02 --> PAR{"pos is even?"}
    PAR -->|"Even (pos = 2j)"| DN["Save skip, avg(x_prev, x), W_down"]
    DN --> L38["Loops 3..8 (Coarse, cur_pos = j)"]
    L38 --> UP["W_up, cache x_up, fuse skip + sig(g) * x_up"]
    PAR -->|"Odd (pos = 2j+1)"| SK["Save x_prev, skip Loops 3..8, fuse x + sig(g) * cached x_up"]
    UP --> L911["Loops 9..11 (Fine, cur_pos = pos)"]
    SK --> L911
    L911 --> OUT["Final RMSNorm + INT8 lm_head"]
```

On top of the shared 192 KiB ternary block, each loop $\ell$ gets tiny FP32 modulation vectors (`FiLM`) and Rank-$r$ (`r = 4`) LoRA adapters on `q, o, gate, down`:

```math
\Delta y_\ell = \frac{1}{r} B_\ell (A_\ell h), \qquad y_{\text{out}} = (1 + s_\ell) \odot (W h + \Delta y_\ell) + b_\ell
```

At load time, `v4_loop_run.c` folds `1 + s` directly into `film_*_s`, folds `1/r` into `B`, and transposes `B` to `[L, R, out_f]` so applying LoRA is just `R = 4` contiguous NEON `saxpy` passes overlapped behind the FPGA GEMV wait window.

### Step 2: Clean Zero-Leakage Data (`78.44M` Tokens)

Our earlier `Looped-MG+LoRA` run trained on only `6.7M` unique tokens repeated five times. For a `3.18M`-parameter (`~9.7M` effective depth-12) 1.58-bit student under knowledge distillation, we targeted **`50M-100M` clean unique tokens** (~1 epoch, minimal memorization).

`smollm_accel/sw/build_clean_dataset.py` builds the dataset in two parts:

- **Source A (`85.76%`, `67.26M` tokens, `354,027` stories):** Streamed a `320 MiB` slice of `TinyStoriesV2-GPT4-train.txt`, normalized quotes/dashes, dropped broken endings, high 4-gram repetition (`>12%`), non-ASCII/HTML artifacts, exact and near-duplicates, validation leaks, and benchmark leaks.
  - *Lesson caught by inspecting rejections:* our first validation decontamination used generic 10-word-grams and threw away `255,859` good stories simply because they started with `"once upon a time there was a little girl named"`. Switching to `120`-char prefixes plus **interior 14-word-grams** (skipping the first and last 15 words) caught real overlaps (`6,247` val leaks, `67` benchmark 7-gram leaks) while keeping `400,496 / 409,649` clean stories.
- **Source B (`14.24%`, `11.17M` tokens, `135,000` stories):** Programmatic multi-entity memory, counting/arithmetic, physical cause-effect, logic/opposites/negation/temporal-order, and grammar stories — using a **strictly disjoint pool of 40 names** and passing an automated `0`-overlap assertion against all `727` 7-word-grams in our benchmark.

To perform exact logit-level distillation without carrying a `49,152`-token `lm_head`, we kept `SmolLM2`'s exact tokenizer and pruned the student vocabulary to the index set $\mathcal{I}$ of the top **`V = 8,192`** tokens (token `0 = <|endoftext|>`, all single-character ASCII tokens so any English text encodes with zero `<unk>`, plus the most frequent corpus tokens). Only 100% in-vocabulary documents enter training, yielding **`78,435,278` exact 1-to-1 aligned tokens** with **`0` decontamination overlaps**.

### Step 3: Two-Stage Distillation (`SmolLM2-135M` to `Looped-MG+KD-S2`)

**Stage 1 (`train_distill_mg_lora.py`, `4,000` steps, `65.54M` tokens, `38.2 min` on RTX 4060 Ti):** We froze `SmolLM2-135M-Instruct` in BF16, gathered its logits strictly at our aligned token indices $z_T[\mathcal{I}]$, and minimized blended hard cross-entropy and temperature-scaled KL divergence ($\alpha = 0.70$, $T = 2.0$):

```math
\mathcal{L} = (1 - \alpha) \mathcal{L}_{\text{CE}}(z_S, y) + \alpha T^2 \text{KL}\left(\text{softmax}\left(\frac{z_T[\mathcal{I}]}{T}\right) \Big\Vert \text{softmax}\left(\frac{z_S}{T}\right)\right)
```

Every single one of the 10 evaluation checkpoints improved monotonically: `val_ce = 2.9843 -> 2.1520` (`val_ppl: 19.77 -> 8.60`).

That pushed `D1 Commonsense` to `100%` and `D4 Logic` to `100%`, **but `D3 In-Context Memory` dropped from `50.0%` to `31.2%`**. Checking the teacher's own raw-completion logits revealed why: `SmolLM2-135M-Instruct` without its chat template only scored `25.0%` on `D3` (suffering from distractor recency bias, e.g., preferring `" kitchen."` over `" library."`). With $\alpha = 0.70$, our tiny student had dutifully copied the teacher's blind spot.

**Stage 2 (`train_distill_stage2_polish.py`, `1,200` steps, `19.66M` tokens, `4.1 min`):** We dropped the teacher ($\alpha = 0$) and polished on `75%` clean main data plus `25%` fresh direct entity-binding stories (`leaks = 0`), with half the sequences aligned to story starts. Validation perplexity fell straight from **`8.60` to `6.34` (`val_ce = 1.8468`)**, held-out BPB dropped from **`0.817` to `0.719`**, `D3` recovered, and greedy non-collapse jumped from `50%` to `80%`.

---

## Chapter 5: The Software Bottleneck (`60.6` to `125.4 tok/s`, Zero Quality Loss)

When we ran `Looped-MG+KD-S2` (`T4B2`, `3.37 MiB`) on real Zynq-7010 silicon for the first time, all 7 BRAM matrices verified **`BIT-EXACT`** on the first run — and decode ran at `60.6 tok/s`.

Good, until we looked at the profiler:

- **V4 FPGA BRAM GEMVs (`8,022` calls):** `133.8 ms` (**`6.6%`**) — **`1.05 ms/token`** (`956 tok/s` raw FPGA core rate)
- **ARM Cortex-A9 CPU:** `1,904.1 ms` (**`93.4%`**)

The FPGA was sitting idle waiting on software. Here is how we more than doubled end-to-end speed without touching the bitstream or degrading quality:

1. **Dual-core `lm_head` + NEON hot loops (`60.6 -> 100.1 tok/s` greedy, `96.4 tok/s` sampled, `206.0 tok/s` prefill):**
   - Added a persistent 2-thread `pthread` worker pool splitting the `8,192 x 256` INT8 `lm_head` across both Cortex-A9 cores with a 4-row unrolled NEON `vmull_s8` / `vpadalq_s16` kernel (`389 ms -> 283 ms`).
   - Replaced scalar `expf()` in `T4B2` SwiGLU (`~6,912` calls/token) with 128-bit `vld1q_s32` writeback reads fused with `fast_exp4_neon` + `fast_rcp4_neon`, fused LoRA + FiLM + residual add, transposed `lora_*_BT`, and per-row INT8-quantized `mg_down`/`mg_up` (`6.7x` faster on host, exact character-for-character greedy match).
2. **Profiled again:** `GQA Attention` was now the #1 bottleneck at **`383.3 ms` (`31.0%`)**, because the FP32 KV cache (`1.5 MiB`) overflowed the Cortex-A9's `512 KiB` L2 cache, loaded every K/V line twice per GQA pair, and called scalar `expf()` inside `softmax_f32`.
3. **Zero-quality-loss pass (`100.1 -> 125.4 tok/s` greedy, `119.0 tok/s` sampled, `239.1 tok/s` prefill):**
   - **Per-head INT8 KV cache (`kv=i8`):** Shrinks KV cache `4x` from `1.5 MiB` to **`384 KiB`**, fitting cleanly inside L2 cache (exact per-head FP32 scale, matching `llama.cpp`'s `q8_0` idea).
   - **Contiguous `[L][nKV][MAX_SEQ][hd]` layout + paired-head NEON GQA + `fast_exp4_neon` softmax:** Loads each K/V cache line once for both query heads in each 2-Q-head GQA group (`dot_i8_pair`, `saxpy_i8_to_f32_pair`). Cut GQA from **`383.3 ms` to `234.6 ms`**.
   - **Profile-gated timers (`--profile`):** Removed `~40,000` inner `clock_gettime()` syscalls from the hot loop, saving **`96 ms`** across `120` tokens.
   - **What we intentionally skipped:** Post-training INT4 `lm_head` could save another `~120 ms`, but because `embed/lm_head` was trained with INT8 STE (not INT4), we kept exact trained **INT8 `lm_head`** to protect top-token accuracy.

On real silicon, `kv=i8` and `--fp32-kv` produced **`120 / 120` identical tokens character-for-character**.

```mermaid
flowchart TD
    ARM["ARM Cortex-A9 Dual Core (667 MHz, 512 KiB L2)"]
    V4["V4 FPGA PL @ 123.1 MHz (192 KiB W_BRAM, 0 B DDR3 weights/loop)"]
    C0["Core 0: RMSNorm, INT8 quant, Paired GQA (384 KiB INT8 KV), LoRA and NEON SwiGLU"]
    C1["Core 1: Persistent pthread worker for half of 8,192x256 INT8 lm_head"]
    DMA["Double-buffered WB DMA (wb0 / wb1)"]

    ARM --> C0
    ARM --> C1
    C0 -->|"x_int8 + CMD_GEMV"| V4
    V4 -->|"128 MACs/cycle"| DMA
    DMA -->|"128-bit vld1q_s32"| C0
    C0 -->|"Final hidden state"| C1
    C0 -->|"Rows 0..4095"| OUT["Argmax / Top-p Sample"]
    C1 -->|"Rows 4096..8191"| OUT
```

---

## Chapter 6: Unlimited Stories (StreamingLLM with Exact Inverse-RoPE)

The model was trained with `MAX_SEQ = 256` (`~200` words). To let it stream indefinitely in constant memory without retraining or rebuilding the bitstream, we implemented **StreamingLLM / Attention-Sink KV compaction** (`compact_kv_cache` in `smollm_accel/sw/v4_loop_run.c`):

- Pin the first **`S = 4` fine (`2` coarse) attention-sink tokens** permanently at slots `0..3` (`0..1`) with their original RoPE angles so softmax never loses its anchor.
- When `cache_pos` reaches `256`, shift the newest `188` fine (`94` coarse) entries left by $\Delta = 64$ fine ($\Delta/2 = 32$ coarse) positions and decrement `cache_pos` from `256` to `192`.
- Because $\Delta = 64$ is even, `cache_pos` stays even (`192 >> 1 == 96`), **preserving exact Multigrid fine/coarse stride alignment**.
- Forward RoPE rotated each cached key by angle $\theta_p = p \cdot \omega_i$. To make shifted keys mathematically match their new slot $p - \Delta$, we apply the exact orthogonal inverse rotation $R(-\Delta)$:

```math
\begin{pmatrix} k'_0 \\ k'_1 \end{pmatrix} = \begin{pmatrix} \cos(\Delta \omega_i) & \sin(\Delta \omega_i) \\ -\sin(\Delta \omega_i) & \cos(\Delta \omega_i) \end{pmatrix} \begin{pmatrix} k_0 \\ k_1 \end{pmatrix}
```

Pass `-n 500 --no-eos` (or `--repl -n 600`) to stream past `256` tokens smoothly forever at flat memory and flat latency.

---

## Chapter 7: Proving It on Real Silicon (On-Board 7-Dimension Benchmark)

Measuring quality only on a desktop GPU leaves open a critical question: did ternary packing, fixed-point scaling (`scale_shift = 6, q_bits = 14`), INT8 `mg_down`/`mg_up`, or INT8 KV cache quietly hurt intelligence?

To answer that honestly, `export_onboard_bench.py` packs the exact evaluation suite (`D1 = 20` commonsense pairs, `D2 = 20` grammar BLiMP pairs, `D3 = 16` 4-way in-context memory prompts, `D4 = 16` logic/counting/negation pairs, `20` generation prompts, `3` showcase prompts, `40` held-out `512`-byte validation passages, and the sorted `5,830`-word English lexicon) into a `58.7 KiB` binary (`onboard_bench_v8192.bin`). `v4_loop_run --bench` runs the entire suite natively in C on the Zynq-7010 with zero Python on the board.

### Metrics Math

Compression is scored with tokenizer-agnostic **Bits-Per-Byte (BPB)** so a `V=1,024` student, a `V=8,192` student, and a `V=49,152` BF16 teacher are compared fairly:

```math
\text{BPB} = \frac{\sum_{t=1}^{T} -\ln P(x_t \mid x_{<t})}{B_{\text{UTF-8}} \cdot \ln 2}
```

The Composite Intelligence Score (`0-100`) combines chance-adjusted discriminative accuracy (`45%`), generative fluency/diversity/non-collapse (`30%`), and normalized compression (`25%`):

```math
\text{Disc} = \frac{1}{4}\sum_{i=1}^{4} \text{clip}\left(\frac{\text{acc}_i - c_i}{100 - c_i}, 0, 1\right) \cdot 100
```

```math
\text{Gen} = 0.40 \cdot \text{RealWords} + 0.30 \cdot \min(100, 1.4 \cdot \text{Distinct2}) + 0.30 \cdot \text{NonCollapse}
```

```math
\text{Comp} = \text{clip}\left(\frac{4.0 - \text{BPB}}{4.0 - 0.8}, 0, 1\right) \cdot 100, \qquad \text{Score} = 0.45 \text{ Disc} + 0.30 \text{ Gen} + 0.25 \text{ Comp}
```

### Three Small Benchmark Bugs We Caught and Fixed

- **D3 length-normalization bias:** Dividing log-probability by candidate byte length penalized short 1-word answers (`" red."` vs `" yellow."`). Using raw $\sum \log P$ for single-entity 4-way recall (`D3`) fixed it.
- **Trailing-space BPE artifacts:** Prompts ending with `" "` produced an out-of-distribution standalone space token (`[216]`) in byte-level BPE, triggering junk openers for both the student and `SmolLM2-135M`. Stripping trailing spaces fixed generation immediately.
- **Swapped D3/D4 section order in `BNC1`:** Our first host `--bench` run matched `D1`, `D2`, and `BPB` (`0.719` exact), but flagged a drop on `D4`. Checking the exporter caught a 1-line ordering typo (`d1, d2, d4, d3` written vs `d1, d2, d3, d4` read).

### Final Scorecard: Real EBAZ4205 Silicon vs. RTX 4060 Ti PyTorch vs. `SmolLM2-135M`

| Metric | **EBAZ4205 V4 Silicon (`3.18M`, `123 MHz`)** | RTX 4060 Ti PyTorch (`3.18M`, BF16) | `SmolLM2-135M` Ref (`134.5M`, BF16) |
| :--- | :---: | :---: | :---: |
| **D1 Commonsense** (chance `50%`) | **`100.0%` (`20/20`)** | `100.0%` | `100.0%` |
| **D2 Grammar BLiMP** (chance `50%`) | **`95.0%` (`19/20`)** | `95.0%` | `100.0%` |
| **D3 In-Context Memory** (chance `25%`) | **`43.8%` (`7/16`)** | `37.5%` | `25.0%` |
| **D4 Logic / Count / Neg** (chance `50%`) | **`100.0%` (`16/16`)** | `93.8%` | `93.8%` |
| **D5 Real English Words** | **`99.8%`** | `99.9%` | `94.1%` |
| **D5 Clean End / EOS Stop** | **`50.0% / 45.0%`** | `35.0% / 25.0%` | `15.0% / 10.0%` |
| **D6 Distinct-2 / Distinct-3** | **`67.1% / 88.2%`** | `61.2% / 83.1%` | `80.1% / 94.8%` |
| **D6 4-gram Rep / Non-Collapse** | **`2.4% / 70.0%`** | `4.4% / 80.0%` | `2.2% / 30.0%` |
| **D7 Held-Out BPB** (lower is better) | **`0.719`** | `0.719` | `0.764` |
| **D7 Context Gain** (`early - late`, >0 good) | `-0.264` | `-0.264` | **`+0.133`** |
| **Subscores (Disc / Gen / Comp)** | **`78.8 / 89.1 / 100.0`** | `73.5 / 89.6 / 100.0` | `71.9 / 76.7 / 100.0` |
| **Composite Intelligence (0-100)** | **`87.2`** | **`85.0`** | **`80.3`** |
| **Measured Speed** | **`136.1 tok/s`** (`10,666` tok / `78.4 s`, incl. full logits) | RTX 4060 Ti GPU | `13.3 tok/s` (V3 FPGA) |

**Honest caveat:** This benchmark tests child-story English, basic reasoning, and local coherence — `SmolLM2-135M` is still dramatically stronger on open-domain knowledge, vocabulary breadth, and long-context gain (`+0.133` vs `-0.264`). What the table *does* prove is that on our target domain, the `3.18M` 1.58-bit BRAM-resident looped architecture matches BF16 PyTorch to **`0.000` BPB** on real Zynq-7010 silicon — and runs slightly cleaner in C because KV-cached generation starts at `pos = 0` without the PyTorch evaluator's odd-length left-padding token.

---

## Repository Map

```text
ebaz4205/
├── docker/, yocto/, dts/, vivado/       # AMD EDF Yocto Linux + EMIO MII Ethernet bring-up
├── run_pipeline.sh, yocto_shell.sh      # Host build helpers
└── smollm_accel/
    ├── rtl/                             # V1-V4 Verilog accelerators
    │   ├── q4_gemv_engine.v
    │   ├── axi_q4_gemv_top.v
    │   ├── axi_q4_npu_v3.v
    │   └── axi_ternary_loop_npu_v4.v
    ├── sim/                             # xsim testbenches (incl. V4 0-DDR-AR check)
    ├── vivado/                          # Vivado TCL build scripts (build_npu_v3.tcl, build_npu_v4.tcl)
    ├── build/                           # Prebuilt BOOT-loop-v4.BIN, BOOT-smollm-v3.BIN, BIF, DTS/DTB, reports
    ├── sw/
    │   ├── v4_loop_run.c                # V4 T4B1/T4B2 runtime (NEON, pthreads, INT8 KV, StreamingLLM, --bench, --repl)
    │   ├── v4_loop_bench.c              # V4 silicon microbenchmark
    │   ├── smollm_run.c                 # V3 SmolLM2-135M runtime
    │   ├── smollm_v3_bench.c            # V3 silicon microbenchmark
    │   ├── build_clean_dataset.py       # Zero-leakage TinyStories + synthetic reasoning pipeline
    │   ├── train_loop_bitnet.py         # Baseline BitNet b1.58 Looped LM trainer + T4B1 exporter
    │   ├── ablation_loop_tricks.py      # Controlled 6-variant loop optimization ablation
    │   ├── train_distill_mg_lora.py     # Stage-1 SmolLM2-135M -> Looped-MG+LoRA KL distillation
    │   ├── train_distill_stage2_polish.py # Stage-2 pure-CE memory/binding polish
    │   ├── export_v4_mg_kd.py           # Exports T4B2 + pruned STOK tokenizer
    │   ├── eval_intelligence_bench.py   # 7-Dimension PyTorch Intelligence Benchmark
    │   ├── export_onboard_bench.py      # Exports self-contained BNC1 benchmark binary
    │   └── export_smollm_q4.py          # V3 SmolLM2-135M Q4G64 exporter
    └── models/                          # Ready-to-run V4 artifacts & JSON reports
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

Large raw datasets, HuggingFace caches, `.pt` checkpoints, `.q4b` weights, Vivado project directories, `.wic` SD images, and `.lic` license files are excluded via `.gitignore`.

---

## Quick Start (Prebuilt V4 on EBAZ4205)

1. Flash `smollm_accel/build/BOOT-loop-v4.BIN` as `/efi/boot.bin` on your EDF Yocto SD card and boot the board.
2. Copy the runtime, model, tokenizer, and benchmark suite over Ethernet:
   ```bash
   scp smollm_accel/sw/v4_loop_run.c \
       smollm_accel/models/loop_mg_kd_v4.t4b \
       smollm_accel/models/loop_mg_kd_v8192.tok \
       smollm_accel/models/onboard_bench_v8192.bin \
       'amd-edf@[<BOARD_IPV6>%enp8s0]:~/'
   ```
3. Compile on the Cortex-A9 (`-O2` builds quickly on 160 MiB RAM with full NEON intrinsics), verify bit-exactness, benchmark, and stream:
   ```bash
   gcc -O2 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -ffast-math -pthread -std=c99 -Wall \
       ~/v4_loop_run.c -o ~/v4_loop_run -lm
   sudo ~/v4_loop_run -m ~/loop_mg_kd_v4.t4b -t ~/loop_mg_kd_v8192.tok --verify --mhz 123
   sudo ~/v4_loop_run -m ~/loop_mg_kd_v4.t4b -t ~/loop_mg_kd_v8192.tok --bench ~/onboard_bench_v8192.bin --mhz 123
   sudo ~/v4_loop_run -m ~/loop_mg_kd_v4.t4b -t ~/loop_mg_kd_v8192.tok -p "Once upon a time," -n 500 --temp 0.7 --topp 0.9 --no-eos --mhz 123
   sudo ~/v4_loop_run -m ~/loop_mg_kd_v4.t4b -t ~/loop_mg_kd_v8192.tok -n 600 --temp 0.7 --topp 0.9 --mhz 123 --repl
   ```

## Rebuilding Bitstreams and Retraining

- **Vivado bitstreams:**
  ```bash
  vivado -mode batch -source smollm_accel/vivado/build_npu_v4.tcl
  vivado -mode batch -source smollm_accel/vivado/build_npu_v3.tcl
  ```
- **Dataset + two-stage distillation (CUDA GPU):**
  ```bash
  python smollm_accel/sw/build_clean_dataset.py
  python smollm_accel/sw/train_distill_mg_lora.py
  python smollm_accel/sw/train_distill_stage2_polish.py
  python smollm_accel/sw/export_v4_mg_kd.py
  python smollm_accel/sw/eval_intelligence_bench.py
  python smollm_accel/sw/export_onboard_bench.py
  ```
