#!/usr/bin/env python3
"""
ablation_loop_tricks.py — Controlled local benchmark comparing 6 cross-disciplinary
Looped Transformer optimizations on the exact same BitNet b1.58 TinyStories task.

Variants (all trained on identical seed, batches, LR schedule, BF16 autocast):
  1. baseline         : Standard BitNetLoopedLM (fixed theta=10000, Euler residuals)
  2. dyn_rope         : #3 Dynamic RoPE frequency sweeping (low->high->low, 0 extra params)
  3. pid_momentum     : #2/#4 Heavy-Ball Momentum + PID-Damped Residuals across loops
  4. film_lora        : #7 Loop-Index FiLM + Rank-4 Fast-Weight LoRA (q/o/gate/down)
  5. multigrid_vcycle : #1 Strictly Causal Multigrid V-Cycle (T -> T/2 -> T, 4x cheaper attn)
  6. combo_v4_ready   : Best zero-BRAM combo (#3 DynRoPE + #2/#4 PID + #7 FiLM)

Extra benchmarks:
  - Strict causality unit test on multigrid_vcycle before training
  - Loop-depth extrapolation (K = 6, 8, 12, 16, 20)
  - #5 Delta-Based Clock-Gating speed-vs-perplexity Pareto sweep
  - Sample story comparison (baseline vs best-PPL variant)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SW_DIR)
import train_loop_bitnet as tlb  # noqa: E402

RESULTS_JSON = os.path.join(tlb.BASE_DIR, "ablation_results.json")

DYN_ROPE_THETAS_12 = [
    1000.0, 2000.0, 5000.0, 15000.0, 40000.0, 100000.0,
    100000.0, 40000.0, 15000.0, 5000.0, 2000.0, 1000.0,
]


class PerLoopLoRA(nn.Module):
    """Rank-r fast-weight adapter uniquely indexed by loop step."""

    def __init__(self, in_f, out_f, n_loops, rank=4):
        super().__init__()
        self.A = nn.Parameter(torch.empty(n_loops, rank, in_f))
        self.B = nn.Parameter(torch.zeros(n_loops, out_f, rank))
        for l in range(n_loops):
            nn.init.kaiming_uniform_(self.A[l], a=math.sqrt(5))
        self.scale = 1.0 / rank

    def forward(self, x, l_idx):
        # x: [B, T, in_f]
        return F.linear(F.linear(x, self.A[l_idx]), self.B[l_idx]) * self.scale


class FlexBitNetLoopedLM(nn.Module):
    def __init__(
        self,
        variant="baseline",
        vocab_size=1024,
        dim=256,
        hidden=768,
        n_heads=4,
        n_kv_heads=2,
        n_loops=12,
        max_seq=192,
        rope_theta=10000.0,
        eps=1e-5,
    ):
        super().__init__()
        self.variant = variant
        self.vocab_size = vocab_size
        self.dim = dim
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.d_kv = self.head_dim * n_kv_heads
        self.n_loops = n_loops
        self.max_seq = max_seq
        self.eps = eps

        self.use_dyn_rope = variant in ("dyn_rope", "combo_v4_ready")
        self.use_pid = variant in ("pid_momentum", "combo_v4_ready")
        self.use_film = variant in ("film_lora", "combo_v4_ready", "multigrid_film_lora")
        self.use_lora = variant in ("film_lora", "multigrid_film_lora")
        self.use_vcycle = variant in ("multigrid_vcycle", "multigrid_film_lora")

        # Tied INT8-quantized embeddings / lm_head
        self.embed_tokens = nn.Parameter(torch.empty(vocab_size, dim))
        nn.init.normal_(self.embed_tokens, mean=0.0, std=0.02)

        # Shared BitNet b1.58 ternary core
        self.q_proj = tlb.BitLinear(dim, dim)
        self.k_proj = tlb.BitLinear(dim, self.d_kv)
        self.v_proj = tlb.BitLinear(dim, self.d_kv)
        self.o_proj = tlb.BitLinear(dim, dim)
        self.gate_proj = tlb.BitLinear(dim, hidden)
        self.up_proj = tlb.BitLinear(dim, hidden)
        self.down_proj = tlb.BitLinear(hidden, dim)

        # Per-loop lightweight norms + step embeddings
        self.attn_norms = nn.ModuleList([tlb.RMSNorm(dim, eps) for _ in range(n_loops)])
        self.ffn_norms = nn.ModuleList([tlb.RMSNorm(dim, eps) for _ in range(n_loops)])
        self.loop_embs = nn.Parameter(torch.empty(n_loops, dim))
        nn.init.normal_(self.loop_embs, mean=0.0, std=0.02)
        self.final_norm = tlb.RMSNorm(dim, eps)

        # #2/#4 Heavy-Ball Momentum + PID-Damped Residual parameters
        if self.use_pid:
            self.pid_alpha = nn.Parameter(torch.ones(n_loops, dim))
            self.pid_beta = nn.Parameter(torch.zeros(n_loops, dim))
            self.pid_gamma = nn.Parameter(torch.zeros(n_loops, dim))

        # #7 Loop-Index FiLM (on attn & ffn outputs)
        if self.use_film:
            self.film_attn_s = nn.Parameter(torch.zeros(n_loops, dim))
            self.film_attn_b = nn.Parameter(torch.zeros(n_loops, dim))
            self.film_ffn_s = nn.Parameter(torch.zeros(n_loops, dim))
            self.film_ffn_b = nn.Parameter(torch.zeros(n_loops, dim))

        # #7 Rank-4 Fast-Weight LoRA on q/o/gate/down
        if self.use_lora:
            self.lora_q = PerLoopLoRA(dim, dim, n_loops, rank=4)
            self.lora_o = PerLoopLoRA(dim, dim, n_loops, rank=4)
            self.lora_g = PerLoopLoRA(dim, hidden, n_loops, rank=4)
            self.lora_d = PerLoopLoRA(hidden, dim, n_loops, rank=4)

        # #1 Strictly Causal Multigrid V-Cycle downsample/upsample projections
        if self.use_vcycle:
            self.mg_down = nn.Linear(dim, dim, bias=False)
            self.mg_up = nn.Linear(dim, dim, bias=False)
            self.mg_gate = nn.Parameter(torch.zeros(dim))
            nn.init.eye_(self.mg_down.weight)
            nn.init.eye_(self.mg_up.weight)

        # Precompute half-split RoPE tables (per-loop if dyn_rope)
        half = self.head_dim // 2
        pos = torch.arange(0, max_seq, dtype=torch.float32)
        if self.use_dyn_rope:
            thetas = [
                DYN_ROPE_THETAS_12[min(l, len(DYN_ROPE_THETAS_12) - 1)]
                for l in range(n_loops)
            ]
        else:
            thetas = [rope_theta] * n_loops
        cos_list, sin_list = [], []
        for th in thetas:
            inv_freq = 1.0 / (th ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / self.head_dim))
            freqs = torch.outer(pos, inv_freq)
            cos_list.append(freqs.cos())
            sin_list.append(freqs.sin())
        self.register_buffer("cos_tabs", torch.stack(cos_list, dim=0), persistent=False)  # [L, max_seq, half]
        self.register_buffer("sin_tabs", torch.stack(sin_list, dim=0), persistent=False)

    def apply_rope(self, x, T, p_idx):
        half = self.head_dim // 2
        c = self.cos_tabs[p_idx, :T].to(x.dtype).view(1, 1, T, half)
        s = self.sin_tabs[p_idx, :T].to(x.dtype).view(1, 1, T, half)
        x0 = x[..., :half]
        x1 = x[..., half:]
        return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)

    def _quant_embed_ste(self):
        e = self.embed_tokens
        ef = e.float()
        sc = ef.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / 127.0
        eq = (ef / sc).round().clamp(-127.0, 127.0)
        return e + ((eq * sc).to(e.dtype) - e).detach()

    def _loop_step(self, x, l, p_idx, active_mask=None):
        """Run one shared block iteration on x [B, T, D]. Optionally clock-gate frozen tokens."""
        B, T, D = x.shape
        kv_rep = self.n_heads // self.n_kv_heads

        h = self.attn_norms[p_idx](x)
        q = self.q_proj(h)
        if self.use_lora:
            q = q + self.lora_q(h, p_idx)
        k = self.k_proj(h)
        v = self.v_proj(h)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.apply_rope(q, T, p_idx)
        k = self.apply_rope(k, T, p_idx)
        if kv_rep > 1:
            k = k.repeat_interleave(kv_rep, dim=1)
            v = v.repeat_interleave(kv_rep, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        ao = self.o_proj(y)
        if self.use_lora:
            ao = ao + self.lora_o(y, p_idx)
        if self.use_film:
            ao = ao * (1.0 + self.film_attn_s[p_idx].to(ao.dtype)) + self.film_attn_b[p_idx].to(ao.dtype)

        if active_mask is not None:
            m = active_mask.unsqueeze(-1).to(ao.dtype)
            x_mid = x + ao * m
        else:
            x_mid = x + ao

        hf = self.ffn_norms[p_idx](x_mid)
        g = self.gate_proj(hf)
        if self.use_lora:
            g = g + self.lora_g(hf, p_idx)
        u = self.up_proj(hf)
        ffn_h = F.silu(g) * u
        fo = self.down_proj(ffn_h)
        if self.use_lora:
            fo = fo + self.lora_d(ffn_h, p_idx)
        if self.use_film:
            fo = fo * (1.0 + self.film_ffn_s[p_idx].to(fo.dtype)) + self.film_ffn_b[p_idx].to(fo.dtype)

        return ao + fo

    def _causal_downsample(self, x):
        # x: [B, T, D] (T even). Left-pad by 1 so coarse[j] = mean(x_pad[2j], x_pad[2j+1])
        # depends ONLY on fine positions <= 2j!
        x_pad = F.pad(x, (0, 0, 1, 0))
        x_c = 0.5 * (x_pad[:, 0:-1:2, :] + x_pad[:, 1::2, :])
        return self.mg_down(x_c)

    def _causal_upsample(self, x_c, target_T):
        # fine[2j] and fine[2j+1] both read coarse[j], which only saw fine <= 2j!
        x_u = x_c.repeat_interleave(2, dim=1)[:, :target_T, :]
        return self.mg_up(x_u)

    def forward(self, idx, targets=None, n_loops_override=None, gate_eps=0.0):
        B, T = idx.shape
        n_run = self.n_loops if n_loops_override is None else n_loops_override
        e_ste = self._quant_embed_ste()
        x = F.embedding(idx, e_ste)

        x_prev = None
        x_sum = None
        x_fine_skip = None

        active_mask = None
        loops_used = None
        if gate_eps > 0.0:
            active_mask = torch.ones((B, T), dtype=torch.bool, device=idx.device)
            loops_used = torch.zeros((B, T), dtype=torch.float32, device=idx.device)

        for l in range(n_run):
            p_idx = min(l, self.n_loops - 1)

            # Multigrid V-Cycle transitions (T -> T/2 at l=3, T/2 -> T at l=9)
            if self.use_vcycle and n_loops_override is None and gate_eps == 0.0:
                if l == 3:
                    x_fine_skip = x
                    x = self._causal_downsample(x)
                elif l == 9:
                    x_up = self._causal_upsample(x, x_fine_skip.shape[1])
                    gate = torch.sigmoid(self.mg_gate).to(x_up.dtype)
                    x = x_fine_skip + gate * x_up

            x_in = x + self.loop_embs[p_idx].to(x.dtype)
            fx = self._loop_step(x_in, l, p_idx, active_mask=active_mask)

            if self.use_pid:
                alpha = self.pid_alpha[p_idx].to(x.dtype)
                beta = self.pid_beta[p_idx].clamp(-0.5, 0.5).to(x.dtype)
                gamma = self.pid_gamma[p_idx].clamp(-0.5, 0.5).to(x.dtype)
                if x_prev is not None and (not self.use_vcycle or x_prev.shape == x_in.shape):
                    d_term = beta * (x_in - x_prev)
                else:
                    d_term = 0.0
                if x_sum is not None and (not self.use_vcycle or x_sum.shape == x_in.shape):
                    x_avg = x_sum / float(l)
                    i_term = gamma * (x_avg - x_in)
                else:
                    i_term = 0.0
                x_new = x_in + alpha * fx + d_term + i_term
                x_prev = x_in
                if x_sum is None or x_sum.shape != x_in.shape:
                    x_sum = x_in
                else:
                    x_sum = x_sum + x_in
            else:
                x_new = x_in + fx

            if active_mask is not None:
                m = active_mask.unsqueeze(-1).to(x.dtype)
                loops_used = loops_used + active_mask.float()
                x_upd = torch.where(active_mask.unsqueeze(-1), x_new, x)
                if l >= 2:
                    delta = (x_upd - x).float().norm(dim=-1)
                    norm = x_upd.float().norm(dim=-1) + 1e-6
                    rel = delta / norm
                    active_mask = active_mask & (rel >= gate_eps)
                x = x_upd
                _ = m
            else:
                x = x_new

        x = self.final_norm(x)
        xf = x.float()
        xs = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        xq = (xf / xs).round().clamp(-127.0, 127.0)
        x_ste = x + ((xq * xs).to(x.dtype) - x).detach()
        logits = F.linear(x_ste, e_ste)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
        avg_loops = float(loops_used.mean().item()) if loops_used is not None else float(n_run)
        return logits, loss, avg_loops

    @torch.no_grad()
    def generate(self, prompt_ids, max_new=100, temp=0.7, top_p=0.9):
        self.eval()
        ids = list(prompt_ids)
        device = self.embed_tokens.device
        for _ in range(max_new):
            seq = ids[-self.max_seq :]
            # Keep even length for multigrid_vcycle
            if self.use_vcycle and (len(seq) % 2 == 1):
                seq = [0] + seq
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            logits, _, _ = self.forward(inp)
            lg = logits[0, -1].float()
            if temp <= 0.0:
                nxt = int(torch.argmax(lg).item())
            else:
                probs = F.softmax(lg / temp, dim=-1)
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                sp[cum - sp > top_p] = 0.0
                sp /= sp.sum()
                nxt = int(si[torch.multinomial(sp, 1)].item())
            if nxt == 0:
                break
            ids.append(nxt)
        return ids


def test_multigrid_causality(device):
    """Mandatory strict causality check: changing token t must NOT change logits[0..t-1]."""
    torch.manual_seed(123)
    m = FlexBitNetLoopedLM(variant="multigrid_vcycle", max_seq=32).to(device)
    m.eval()
    x1 = torch.randint(1, 1024, (1, 32), device=device)
    with torch.no_grad():
        l1, _, _ = m(x1)
        for t in (15, 16, 31):
            x2 = x1.clone()
            x2[0, t] = (x2[0, t] + 77) % 1023 + 1
            l2, _, _ = m(x2)
            diff = (l1[0, :t] - l2[0, :t]).abs().max().item()
            assert diff < 1e-4, f"CAUSALITY VIOLATION in multigrid_vcycle at t={t}: max_diff={diff}"
    print("CAUSALITY CHECK PASSED: multigrid_vcycle max future-leakage diff < 1e-4 (t=15,16,31)!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-batches", type=int, default=30)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")
    print(f"Config: steps={args.steps}, batch={args.batch}, seq={args.seq} ({args.steps*args.batch*args.seq/1e6:.2f}M tok/variant)")

    # Mandatory causality unit test before running anything!
    test_multigrid_causality(device)

    train_t = torch.from_numpy(np.fromfile(tlb.TRAIN_BIN, dtype=np.uint16).astype(np.int64)).to(device)
    val_t = torch.from_numpy(np.fromfile(tlb.VAL_BIN, dtype=np.uint16).astype(np.int64)).to(device)
    tok_bytes = tlb.load_stok_bytes(tlb.TOK_OUT)

    # Fixed identical batch indices across ALL 6 variants
    g_tr = torch.Generator(device=device).manual_seed(args.seed)
    all_train_ix = torch.randint(0, len(train_t) - args.seq - 1, (args.steps, args.batch), generator=g_tr, device=device)
    g_va = torch.Generator(device=device).manual_seed(9999)
    all_val_ix = torch.randint(0, len(val_t) - args.seq - 1, (args.eval_batches, args.batch), generator=g_va, device=device)
    offsets = torch.arange(args.seq, device=device)

    def make_batch(src, ix_row):
        x = src[ix_row.unsqueeze(1) + offsets.unsqueeze(0)]
        y = src[ix_row.unsqueeze(1) + offsets.unsqueeze(0) + 1]
        return x, y

    @torch.no_grad()
    def eval_fixed(model, n_loops_override=None, gate_eps=0.0):
        model.eval()
        tot_loss, tot_loops = 0.0, 0.0
        for b_i in range(args.eval_batches):
            xb, yb = make_batch(val_t, all_val_ix[b_i])
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss, al = model(xb, yb, n_loops_override=n_loops_override, gate_eps=gate_eps)
            tot_loss += float(loss.item())
            tot_loops += al
        model.train()
        vl = tot_loss / args.eval_batches
        return vl, math.exp(vl), tot_loops / args.eval_batches

    variants = ["baseline", "dyn_rope", "pid_momentum", "film_lora", "multigrid_vcycle", "combo_v4_ready"]
    models = {}
    core_results = {}
    warmup = max(10, args.steps // 10)
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    print("\n================ TRAINING 6 VARIANTS ================", flush=True)
    for vname in variants:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = FlexBitNetLoopedLM(variant=vname, max_seq=args.seq, n_loops=12).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            lr = get_lr(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = lr
            xb, yb = make_batch(train_t, all_train_ix[step - 1])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss, _ = model(xb, yb)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"NaN/Inf loss in variant {vname} at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % 200 == 0 or step == args.steps:
                el = time.time() - t0
                print(
                    f"  [{vname:16s}] step {step:3d}/{args.steps} | train={loss.item():.4f} | "
                    f"{el:5.1f}s | {step*args.batch*args.seq/el/1e3:5.1f}k tok/s",
                    flush=True,
                )
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall = time.time() - t0
        vl, ppl, _ = eval_fixed(model)
        tok_s = (args.steps * args.batch * args.seq) / wall
        core_results[vname] = {
            "params": n_params,
            "val_loss": vl,
            "val_ppl": ppl,
            "wall_s": wall,
            "tok_s": tok_s,
        }
        models[vname] = model
        print(f"  => [{vname:16s}] DONE: val_loss={vl:.4f}  val_PPL={ppl:.2f}  params={n_params:,}  time={wall:.1f}s ({tok_s/1e3:.1f}k tok/s)\n", flush=True)

    base_ppl = core_results["baseline"]["val_ppl"]
    print("\n================ CORE ABLATION TABLE ================")
    print(f"{'Variant':<18} {'Params':>10} {'Val Loss':>9} {'Val PPL':>8} {'dPPL':>8} {'Time(s)':>8} {'k tok/s':>8}")
    print("-" * 76)
    for vname in variants:
        r = core_results[vname]
        dp = r["val_ppl"] - base_ppl
        print(
            f"{vname:<18} {r['params']:>10,} {r['val_loss']:>9.4f} {r['val_ppl']:>8.2f} "
            f"{dp:>+8.2f} {r['wall_s']:>8.1f} {r['tok_s']/1e3:>8.1f}"
        )

    # Loop-depth extrapolation benchmark (K = 6, 8, 12, 16, 20)
    extrap_results = {}
    extrap_ks = [6, 8, 12, 16, 20]
    print("\n================ LOOP EXTRAPOLATION (val PPL) ================")
    print(f"{'Variant':<18}" + "".join(f"{'K='+str(k):>10}" for k in extrap_ks))
    print("-" * 68)
    for vname in ["baseline", "dyn_rope", "pid_momentum", "combo_v4_ready"]:
        row = {}
        line = f"{vname:<18}"
        for k in extrap_ks:
            _, ppl, _ = eval_fixed(models[vname], n_loops_override=k)
            row[str(k)] = ppl
            line += f"{ppl:>10.2f}"
        extrap_results[vname] = row
        print(line)

    # #5 Delta Clock-Gating Pareto sweep
    gate_results = {}
    eps_list = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35]
    print("\n================ DELTA CLOCK-GATING PARETO SWEEP ================")
    for vname in ["baseline", "combo_v4_ready"]:
        print(f"  -- {vname} --")
        print(f"  {'eps':>6} {'Val PPL':>9} {'dPPL':>8} {'AvgLoops':>9} {'Speedup':>9}")
        grows = []
        base_g = None
        for ep in eps_list:
            _, ppl, al = eval_fixed(models[vname], gate_eps=ep)
            if base_g is None:
                base_g = ppl
            spd = 12.0 / al
            grows.append({"eps": ep, "val_ppl": ppl, "avg_loops": al, "speedup": spd})
            print(f"  {ep:>6.2f} {ppl:>9.2f} {ppl-base_g:>+8.2f} {al:>9.2f} {spd:>8.2f}x")
        gate_results[vname] = grows

    # Sample story comparison (baseline vs best-PPL variant)
    best_var = min(variants, key=lambda v: core_results[v]["val_ppl"])
    prompt_ids = tlb.encode_prompt_stok(tlb.TOK_OUT, "Once upon a time, ")
    stories = {}
    print("\n================ SAMPLE STORIES (temp=0.7, seed=42) ================")
    for vname in dict.fromkeys(["baseline", best_var]):
        torch.manual_seed(42)
        out_ids = models[vname].generate(prompt_ids, max_new=100, temp=0.7, top_p=0.9)
        txt = b"".join(tok_bytes[i] for i in out_ids).decode("utf-8", errors="replace")
        stories[vname] = txt
        print(f"\n[{vname} | val_PPL={core_results[vname]['val_ppl']:.2f}]:\n{txt}")

    payload = {
        "config": vars(args),
        "core": core_results,
        "extrapolation_ppl": extrap_results,
        "clock_gating": gate_results,
        "best_variant": best_var,
        "stories": stories,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full results -> {RESULTS_JSON}")


if __name__ == "__main__":
    main()
