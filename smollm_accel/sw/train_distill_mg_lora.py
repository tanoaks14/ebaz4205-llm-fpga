#!/usr/bin/env python3
"""
train_distill_mg_lora.py — Exact Vocab-Aligned Knowledge Distillation from
SmolLM2-135M-Instruct (134.5M BF16, V=49,152) into our V4-compatible
Looped-MG+LoRA BitNet b1.58 student (3.18M unique params, V=8,192).

Core ternary block remains EXACTLY V4 hardware-matched:
  dim=256, d_kv=128 (4Q/2KV, head_dim=64), hidden=768, n_loops=12
  786,432 ternary weights = 192 KiB (fits 100% inside 48 RAMB36E1!)
  + Causal Multigrid V-Cycle + per-loop FiLM + rank-4 LoRA
  + Tied INT8 embeddings / lm_head (V=8,192 -> 2.0 MiB INT8)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

SW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SW_DIR)
import ablation_loop_tricks as alt  # noqa: E402

BASE_DIR = "/home/akshay/Projects/ebaz4205/smollm_accel/models"
DATA_DIR = os.path.join(BASE_DIR, "data")
HF_DIR = os.path.join(BASE_DIR, "hf_cache")
TRAIN_BIN = os.path.join(DATA_DIR, "clean_distill_train_v8192.bin")
VAL_BIN = os.path.join(DATA_DIR, "clean_distill_val_v8192.bin")
MAP_JSON = os.path.join(BASE_DIR, "loop_distill_v8192_map.json")
OUT_PT = os.path.join(BASE_DIR, "loop_mg_distill_best.pt")
OUT_METRICS = os.path.join(BASE_DIR, "loop_mg_distill_metrics.json")


def verify_student_causality(student, device):
    """Strict causality check: perturbing token t must NOT change logits at positions < t."""
    student.eval()
    torch.manual_seed(777)
    x1 = torch.randint(1, student.vocab_size, (2, 64), device=device)
    with torch.no_grad():
        lg1, _, _ = student(x1)
        lg1 = lg1.float()
        max_diff = 0.0
        for t in (16, 32):
            x2 = x1.clone()
            x2[:, t] = (x2[:, t] + 137) % (student.vocab_size - 1) + 1
            lg2, _, _ = student(x2)
            lg2 = lg2.float()
            diff = (lg1[:, :t, :] - lg2[:, :t, :]).abs().max().item()
            max_diff = max(max_diff, diff)
            assert diff < 1e-4, f"CAUSALITY VIOLATION at t={t}: max_diff={diff:.6e}"
    print(f"[Causality Check] PASS (max_diff={max_diff:.2e} < 1e-4 at t=16, 32)", flush=True)


def get_batch(arr, batch_size, seq_len, rng, device):
    max_start = len(arr) - seq_len - 1
    starts = rng.randint(0, max_start, size=batch_size)
    buf = np.empty((batch_size, seq_len + 1), dtype=np.int64)
    for i, st in enumerate(starts):
        buf[i] = arr[st : st + seq_len + 1]
    t = torch.from_numpy(buf).to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]


@torch.no_grad()
def evaluate_val(student, val_arr, seq_len, batch_size, n_batches, device):
    student.eval()
    val_rng = np.random.RandomState(12345)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(val_arr, batch_size, seq_len, val_rng, device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _ = student(x)
            loss = F.cross_entropy(logits.float().reshape(-1, student.vocab_size), y.reshape(-1))
        losses.append(float(loss.item()))
    student.train()
    mean_loss = float(sum(losses) / len(losses))
    return mean_loss, math.exp(min(20.0, mean_loss))


def lr_for_step(step, total_steps, peak_lr, min_lr, warmup_steps):
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, prog))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--micro_batch", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--peak_lr", type=float, default=3e-3)
    ap.add_argument("--min_lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=400)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--alpha_kl", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(MAP_JSON, "r", encoding="utf-8") as f:
        map_data = json.load(f)
    vocab_size = int(map_data["vocab_size"])
    s2t = torch.tensor(map_data["student_to_teacher"], dtype=torch.long, device=device)
    assert s2t.numel() == vocab_size

    train_arr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_arr = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    toks_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_toks_seen = args.steps * toks_per_step
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    print(f"Dataset: train={len(train_arr):,} tok | val={len(val_arr):,} tok | V={vocab_size}", flush=True)
    print(
        f"Plan: {args.steps} steps x {toks_per_step:,} tok/step = {total_toks_seen/1e6:.2f}M tok "
        f"({total_toks_seen/len(train_arr):.2f} epochs) | T={args.temp} alpha_KL={args.alpha_kl}",
        flush=True,
    )

    # 1. Build student & verify strict causality
    student = alt.FlexBitNetLoopedLM(
        variant="multigrid_film_lora",
        vocab_size=vocab_size,
        dim=256,
        hidden=768,
        n_heads=4,
        n_kv_heads=2,
        n_loops=12,
        max_seq=args.seq_len,
    ).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"Student Looped-MG+LoRA params: {n_params:,} ({n_params/1e6:.3f}M)", flush=True)
    verify_student_causality(student, device)

    # 2. Load frozen SmolLM2-135M teacher
    print(f"Loading frozen teacher from {HF_DIR} ...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        HF_DIR, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print("Teacher loaded & frozen (BF16).", flush=True)

    opt = torch.optim.AdamW(
        student.parameters(), lr=args.peak_lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda")
    )

    rng = np.random.RandomState(args.seed)
    t_dist = args.temp
    t2 = t_dist * t_dist
    alpha_kl = args.alpha_kl
    alpha_ce = 1.0 - alpha_kl

    best_val_loss = float("inf")
    best_step = -1
    curve = []
    t_start = time.time()
    running_ce = 0.0
    running_kl = 0.0
    running_tot = 0.0
    running_n = 0

    student.train()
    for step in range(args.steps):
        lr = lr_for_step(step, args.steps, args.peak_lr, args.min_lr, args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl = 0.0
        step_tot = 0.0

        for _ in range(args.grad_accum):
            x_s, y_s = get_batch(train_arr, args.micro_batch, args.seq_len, rng, device)
            x_t = s2t[x_s]

            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    t_logits = teacher(input_ids=x_t, use_cache=False).logits
                    t_sub = t_logits.index_select(-1, s2t)
                    del t_logits
                log_p_t = F.log_softmax(t_sub.float() / t_dist, dim=-1)
                del t_sub

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_logits, _, _ = student(x_s)
            s_f32 = s_logits.float()
            loss_ce = F.cross_entropy(s_f32.reshape(-1, vocab_size), y_s.reshape(-1))
            log_p_s = F.log_softmax(s_f32 / t_dist, dim=-1)
            loss_kl = (
                F.kl_div(log_p_s, log_p_t, log_target=True, reduction="none")
                .sum(dim=-1)
                .mean()
                * t2
            )
            loss = alpha_ce * loss_ce + alpha_kl * loss_kl
            (loss / args.grad_accum).backward()

            step_ce += float(loss_ce.item())
            step_kl += float(loss_kl.item())
            step_tot += float(loss.item())
            del log_p_t, log_p_s, s_f32, s_logits

        if not math.isfinite(step_tot):
            raise RuntimeError(f"Non-finite loss at step {step}: ce={step_ce} kl={step_kl}")

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        running_ce += step_ce / args.grad_accum
        running_kl += step_kl / args.grad_accum
        running_tot += step_tot / args.grad_accum
        running_n += 1

        if (step + 1) == 20:
            el = time.time() - t_start
            tok_s = (20 * toks_per_step) / max(1e-6, el)
            eta_min = ((args.steps - 20) * toks_per_step / max(1.0, tok_s)) / 60.0
            print(
                f"step {step+1:4d}/{args.steps} | lr={lr:.2e} | "
                f"loss={running_tot/running_n:.4f} (ce={running_ce/running_n:.4f} kl={running_kl/running_n:.4f}) | "
                f"{tok_s/1000:.1f}k tok/s | ETA={eta_min:.1f} min",
                flush=True,
            )

        if (step + 1) % 100 == 0:
            el = time.time() - t_start
            tok_s = ((step + 1) * toks_per_step) / max(1e-6, el)
            eta_min = ((args.steps - step - 1) * toks_per_step / max(1.0, tok_s)) / 60.0
            print(
                f"step {step+1:4d}/{args.steps} | lr={lr:.2e} | "
                f"loss={running_tot/running_n:.4f} (ce={running_ce/running_n:.4f} kl={running_kl/running_n:.4f}) | "
                f"{tok_s/1000:.1f}k tok/s | ETA={eta_min:.1f} min",
                flush=True,
            )
            running_ce = running_kl = running_tot = 0.0
            running_n = 0

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            val_loss, val_ppl = evaluate_val(student, val_arr, args.seq_len, args.micro_batch, 64, device)
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_step = step + 1
                torch.save(student.state_dict(), OUT_PT)
            el = time.time() - t_start
            print(
                f"  [EVAL step {step+1:4d}] val_ce={val_loss:.4f}  val_ppl={val_ppl:.2f}  "
                f"elapsed={el/60:.1f}m {'*BEST*' if is_best else ''}",
                flush=True,
            )
            curve.append({
                "step": step + 1,
                "val_ce": round(val_loss, 5),
                "val_ppl": round(val_ppl, 3),
                "elapsed_s": round(el, 1),
            })

    total_s = time.time() - t_start
    metrics = {
        "model": "Looped-MG+KD",
        "variant": "multigrid_film_lora",
        "params": n_params,
        "vocab_size": vocab_size,
        "steps": args.steps,
        "tokens_seen": total_toks_seen,
        "temp": args.temp,
        "alpha_kl": args.alpha_kl,
        "best_step": best_step,
        "best_val_ce": round(best_val_loss, 5),
        "best_val_ppl": round(math.exp(min(20.0, best_val_loss)), 3),
        "total_s": round(total_s, 1),
        "avg_tok_s": round(total_toks_seen / max(1e-6, total_s), 1),
        "curve": curve,
    }
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== DISTILLATION COMPLETE ===", flush=True)
    print(f"Best val_ce={metrics['best_val_ce']:.4f} (PPL={metrics['best_val_ppl']:.2f}) at step {best_step}", flush=True)
    print(f"Saved model -> {OUT_PT}", flush=True)
    print(f"Saved metrics -> {OUT_METRICS}", flush=True)


if __name__ == "__main__":
    main()
