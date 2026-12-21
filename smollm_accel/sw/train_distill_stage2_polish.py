#!/usr/bin/env python3
"""
train_distill_stage2_polish.py — Stage-2 Pure-CE Polish on Looped-MG+KD 3.18M.

Goal: Remove the teacher's (SmolLM2-135M) raw-completion D3 recency/prior bias
inherited during Stage-1 KL distillation, boost direct multi-entity attribute
binding & clean <endoftext> closures, and keep BPB/D1/D2/D4 sharp.

Zero-leakage guarantee:
  - Reuses build_clean_dataset.py's BANNED_NAMES & 7-gram decontamination guard.
  - Asserts 0 overlaps against eval_intelligence_bench.py before training.
  - Exact V=8,192 SmolLM2 token IDs (0 OOV/UNK).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

SW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SW_DIR)
import ablation_loop_tricks as alt  # noqa: E402
import build_clean_dataset as bcd  # noqa: E402

BASE_DIR = "/home/akshay/Projects/ebaz4205/smollm_accel/models"
DATA_DIR = os.path.join(BASE_DIR, "data")
HF_TOK_PATH = os.path.join(BASE_DIR, "hf_cache", "tokenizer.json")
MAP_JSON = os.path.join(BASE_DIR, "loop_distill_v8192_map.json")
TRAIN_BIN = os.path.join(DATA_DIR, "clean_distill_train_v8192.bin")
VAL_BIN = os.path.join(DATA_DIR, "clean_distill_val_v8192.bin")
IN_PT = os.path.join(BASE_DIR, "loop_mg_distill_best.pt")
OUT_PT = os.path.join(BASE_DIR, "loop_mg_distill_s2_best.pt")
OUT_METRICS = os.path.join(BASE_DIR, "loop_mg_distill_s2_metrics.json")

# Fresh extended disjoint pools (no overlap with banned eval names)
EXTRA_COLORS = bcd.COLORS + ["orange", "brown", "black", "white", "gray", "pink", "beige", "olive", "tan", "rust"]
EXTRA_ITEMS = bcd.ITEMS + ["hat", "kite", "ball", "book", "coat", "boot", "sock", "cup", "bowl", "plate", "brush", "comb", "bell", "drum", "flute", "toy", "bag", "jar", "box", "pen"]
EXTRA_PETS = bcd.PETS + [("rabbit", "hopped"), ("duck", "quacked"), ("goat", "bleated"), ("pony", "neighed"), ("squirrel", "chattered"), ("ferret", "darted"), ("owl", "hooted")]
EXTRA_PLACES = bcd.ROOMS + ["barn", "field", "river", "forest", "pond", "garden", "market", "bridge", "tunnel", "cabin", "meadow", "hilltop", "bakery", "harbor", "library", "station"]
EXTRA_FOODS = bcd.SNACKS + ["toast", "cheese", "soup", "rice", "noodles", "pasta", "salad", "yogurt", "cereal", "oatmeal", "honey", "jam", "melons", "figs", "dates"]
EXTRA_HIDING = bcd.LOCATIONS_IN + [
    "under the bench", "on the shelf", "inside the jar", "inside the bag", "inside the box",
    "behind the chair", "beside the lamp", "under the rug", "in the pocket", "on the porch",
    "near the window", "inside the trunk", "on the windowsill", "beside the stove",
]
EXTRA_SHORT_DIST = [
    "The room was quiet for a minute.",
    "Everyone listened to the gentle wind outside.",
    "A bright sunbeam warmed the wooden floor.",
    "They smiled and nodded at each other.",
    "Soon it was time to get ready.",
    "A bird sang softly outside the window.",
    "The clock ticked calmly in the hallway.",
]


def gen_direct_binding_story(rng: random.Random) -> str:
    """High-signal attribute binding with varied positions (first/mid/last) and 0..4 distractors."""
    k = rng.choice([2, 3, 3, 4, 4, 5])
    people = rng.sample(bcd.NAMES, k)
    ti = rng.randrange(k)
    tn, tsub, tobj, tpos = people[ti]
    n_dist = rng.choice([0, 0, 1, 1, 2, 3])
    dists = rng.sample(EXTRA_SHORT_DIST + bcd.DISTRACTORS, n_dist) if n_dist > 0 else []
    mode = rng.randrange(8)

    if mode == 0:
        cols = rng.sample(EXTRA_COLORS, k)
        items = rng.sample(EXTRA_ITEMS, k)
        sents = [f"{p[0]} has a {c} {it}." for p, c, it in zip(people, cols, items)]
        q_tmpl = rng.choice([
            f"The color of {tn}'s {items[ti]} is {cols[ti]}.",
            f"What color is {tn}'s {items[ti]}? It is {cols[ti]}.",
            f"{tn}'s {items[ti]} is {cols[ti]}.",
        ])
    elif mode == 1:
        pnames = rng.sample(bcd.PET_NAMES, k)
        ptypes = rng.sample(EXTRA_PETS, k)
        sents = [f"{p[0]} got a pet {pt[0]} named {pn}." for p, pt, pn in zip(people, ptypes, pnames)]
        q_tmpl = rng.choice([
            f"The {ptypes[ti][0]}'s name is {pnames[ti]}.",
            f"{tn}'s {ptypes[ti][0]} is called {pnames[ti]}.",
            f"The name of {tn}'s pet {ptypes[ti][0]} is {pnames[ti]}.",
        ])
    elif mode == 2:
        items = rng.sample(EXTRA_ITEMS, k)
        locs = rng.sample(EXTRA_HIDING, k)
        sents = [f"{p[0]} put the {it} {lc}." for p, it, lc in zip(people, items, locs)]
        q_tmpl = rng.choice([
            f"The {items[ti]} is {locs[ti]}.",
            f"{tn} left the {items[ti]} {locs[ti]}.",
            f"Where is the {items[ti]}? It is {locs[ti]}.",
        ])
    elif mode == 3:
        foods = rng.sample(EXTRA_FOODS, k)
        verb = rng.choice(["loves", "prefers", "packed", "brought"])
        sents = [f"{p[0]} {verb} {fd}." for p, fd in zip(people, foods)]
        q_tmpl = rng.choice([
            f"The food {tn} {verb} is {foods[ti]}.",
            f"{tn}'s choice was {foods[ti]}.",
            f"What did {tn} choose? {foods[ti].capitalize()}.",
        ])
    elif mode == 4:
        places = rng.sample(EXTRA_PLACES, k)
        sents = [f"{p[0]} went to the {pl}." for p, pl in zip(people, places)]
        q_tmpl = rng.choice([
            f"{tn} is at the {places[ti]}.",
            f"The place where {tn} stayed was the {places[ti]}.",
            f"{tn} visited the {places[ti]}.",
        ])
    elif mode == 5:
        insts = rng.sample(bcd.INSTRUMENTS, k)
        sents = [f"{p[0]} plays the {ins}." for p, ins in zip(people, insts)]
        q_tmpl = rng.choice([
            f"The instrument {tn} plays is the {insts[ti]}.",
            f"{tn} practiced on the {insts[ti]}.",
        ])
    elif mode == 6:
        days = rng.sample(bcd.DAYS, k)
        weathers = rng.sample(["sunny", "rainy", "snowy", "windy", "foggy", "cloudy", "warm", "chilly"], k)
        sents = [f"During {d}, the weather stayed {w}." for d, w in zip(days, weathers)]
        q_tmpl = rng.choice([
            f"The day the weather stayed {weathers[ti]} was {days[ti]}.",
            f"It stayed {weathers[ti]} during {days[ti]}.",
        ])
    else:
        adjs = rng.sample(["fast", "slow", "quiet", "loud", "early", "late", "tall", "tiny", "bright", "dark"], k)
        vehs = rng.sample(bcd.VEHICLES, min(k, len(bcd.VEHICLES)))
        k2 = len(vehs)
        ti = rng.randrange(k2)
        cols = rng.sample(EXTRA_COLORS, k2)
        sents = [f"The {c} {v} was {a}." for c, v, a in zip(cols, vehs, adjs[:k2])]
        q_tmpl = f"The vehicle that was {adjs[ti]} was the {cols[ti]} {vehs[ti]}."

    # Optional second recall question to train multi-hop binding
    parts = sents + dists + [q_tmpl]
    if k >= 3 and rng.random() < 0.4:
        oi = (ti + rng.randrange(1, k)) % k
        if mode == 0:
            parts.append(f"And {people[oi][0]}'s {items[oi]} is {cols[oi]}.")
        elif mode == 1:
            parts.append(f"And {people[oi][0]}'s {ptypes[oi][0]} is named {pnames[oi]}.")
        elif mode == 4:
            parts.append(f"Meanwhile, {people[oi][0]} is in the {places[oi]}.")
    parts.append(rng.choice([
        "Everyone remembered clearly.",
        "They were glad nothing was mixed up.",
        "That was easy to remember.",
        "Everyone nodded and smiled.",
    ]))
    return " ".join(parts)


def build_stage2_buffer(n_stories: int, seed: int, tok, t2s, bench_7grams):
    t0 = time.time()
    rng = random.Random(seed)
    docs = []
    leaks = 0
    for _ in range(n_stories):
        r = rng.random()
        if r < 0.72:
            s = gen_direct_binding_story(rng)
        elif r < 0.84:
            s = bcd.gen_counting_story(rng)
        elif r < 0.92:
            s = bcd.gen_logic_story(rng)
        else:
            s = bcd.gen_cause_effect_story(rng)
        if bcd.has_ngram_hit(bcd.words_lower(s), bench_7grams, 7):
            leaks += 1
            continue
        docs.append(s)
    assert leaks == 0, f"Stage-2 benchmark 7-gram leak detected: {leaks}"

    stream = []
    doc_starts = []
    kept = 0
    dropped_oov = 0
    bs = 10000
    for i in range(0, len(docs), bs):
        encs = tok.encode_batch(docs[i : i + bs])
        for e in encs:
            ids = e.ids
            if all(tid in t2s for tid in ids):
                doc_starts.append(len(stream))
                stream.extend(t2s[tid] for tid in ids)
                stream.append(0)
                kept += 1
            else:
                dropped_oov += 1

    arr = np.asarray(stream, dtype=np.uint16)
    starts = np.asarray(doc_starts, dtype=np.int64)
    print(
        f"Stage-2 buffer: generated={n_stories:,} kept={kept:,} (drop_oov={dropped_oov:,}, "
        f"leaks=0) -> {len(arr):,} tokens in {time.time()-t0:.1f}s",
        flush=True,
    )
    return arr, starts


def find_doc_starts(arr):
    # Return positions right after token 0 (<|endoftext|>) for clean story-opening alignment
    zeros = np.flatnonzero(arr == 0)
    return zeros + 1


def sample_mixed_batch(main_arr, main_starts, s2_arr, s2_starts, n_main, n_s2, seq_len, rng, device):
    bs = n_main + n_s2
    buf = np.empty((bs, seq_len + 1), dtype=np.int64)
    main_max = len(main_arr) - seq_len - 1
    s2_max = len(s2_arr) - seq_len - 1

    # Half random contiguous, half story-start aligned (teaches clean openings + EOS closures)
    n_main_aligned = n_main // 2
    ms_valid = main_starts[main_starts < main_max]
    for i in range(n_main):
        if i < n_main_aligned and len(ms_valid) > 0:
            st = int(ms_valid[rng.randint(0, len(ms_valid))])
        else:
            st = int(rng.randint(0, main_max))
        buf[i] = main_arr[st : st + seq_len + 1]

    n_s2_aligned = n_s2 // 2
    s2_valid = s2_starts[s2_starts < s2_max]
    for j in range(n_s2):
        if j < n_s2_aligned and len(s2_valid) > 0:
            st = int(s2_valid[rng.randint(0, len(s2_valid))])
        else:
            st = int(rng.randint(0, s2_max))
        buf[n_main + j] = s2_arr[st : st + seq_len + 1]

    t = torch.from_numpy(buf).to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]


@torch.no_grad()
def evaluate_val(model, val_arr, seq_len, batch_size, n_batches, device):
    model.eval()
    vrng = np.random.RandomState(12345)
    max_start = len(val_arr) - seq_len - 1
    losses = []
    for _ in range(n_batches):
        starts = vrng.randint(0, max_start, size=batch_size)
        buf = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        for i, st in enumerate(starts):
            buf[i] = val_arr[st : st + seq_len + 1]
        t = torch.from_numpy(buf).to(device, non_blocking=True)
        x, y = t[:, :-1], t[:, 1:]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, model.vocab_size), y.reshape(-1))
        losses.append(float(loss.item()))
    model.train()
    ml = float(sum(losses) / len(losses))
    return ml, math.exp(min(20.0, ml))


def verify_causality(model, device):
    model.eval()
    torch.manual_seed(777)
    x1 = torch.randint(1, model.vocab_size, (2, 64), device=device)
    with torch.no_grad():
        lg1, _, _ = model(x1)
        lg1 = lg1.float()
        max_diff = 0.0
        for t in (16, 32):
            x2 = x1.clone()
            x2[:, t] = (x2[:, t] + 137) % (model.vocab_size - 1) + 1
            lg2, _, _ = model(x2)
            lg2 = lg2.float()
            diff = (lg1[:, :t, :] - lg2[:, :t, :]).abs().max().item()
            max_diff = max(max_diff, diff)
            assert diff < 1e-4, f"CAUSALITY VIOLATION at t={t}: {diff}"
    print(f"[Causality Check] PASS (max_diff={max_diff:.2e})", flush=True)


def lr_for_step(step, total_steps, peak_lr, min_lr, warmup_steps):
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    prog = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--n_main", type=int, default=48)
    ap.add_argument("--n_s2", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--peak_lr", type=float, default=4e-4)
    ap.add_argument("--min_lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=80)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--n_synth", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(MAP_JSON, "r", encoding="utf-8") as f:
        map_data = json.load(f)
    vocab_size = int(map_data["vocab_size"])
    t2s = {int(tid): sid for sid, tid in enumerate(map_data["student_to_teacher"])}

    tok = Tokenizer.from_file(HF_TOK_PATH)
    tok.no_padding()
    tok.no_truncation()

    bench_7grams = bcd.build_bench_7grams()
    print(f"Loaded {len(bench_7grams):,} benchmark 7-gram guards.", flush=True)

    s2_arr, s2_starts = build_stage2_buffer(args.n_synth, args.seed, tok, t2s, bench_7grams)
    main_arr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_arr = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    # Sample story-start indices quickly from main_arr (first 20M tokens covers ~100k stories)
    sample_span = min(len(main_arr), 20_000_000)
    main_starts = find_doc_starts(np.asarray(main_arr[:sample_span]))
    print(f"Main train={len(main_arr):,} tok (indexed {len(main_starts):,} story starts) | Val={len(val_arr):,} tok", flush=True)

    model = alt.FlexBitNetLoopedLM(
        variant="multigrid_film_lora",
        vocab_size=vocab_size,
        dim=256,
        hidden=768,
        n_heads=4,
        n_kv_heads=2,
        n_loops=12,
        max_seq=args.seq_len,
    ).to(device)
    model.load_state_dict(torch.load(IN_PT, map_location=device))
    print(f"Loaded Stage-1 checkpoint from {IN_PT}", flush=True)

    verify_causality(model, device)
    init_val, init_ppl = evaluate_val(model, val_arr, args.seq_len, 16, 64, device)
    print(f"  [EVAL step    0] val_ce={init_val:.4f}  val_ppl={init_ppl:.2f} (Stage-1 baseline)", flush=True)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.peak_lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda")
    )

    rng = np.random.RandomState(args.seed)
    toks_per_step = (args.n_main + args.n_s2) * args.seq_len
    best_val = init_val
    best_step = 0
    torch.save(model.state_dict(), OUT_PT)

    curve = [{"step": 0, "val_ce": round(init_val, 5), "val_ppl": round(init_ppl, 3), "elapsed_s": 0.0}]
    t_start = time.time()
    run_loss = 0.0
    run_n = 0

    model.train()
    for step in range(args.steps):
        lr = lr_for_step(step, args.steps, args.peak_lr, args.min_lr, args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = sample_mixed_batch(
            main_arr, main_starts, s2_arr, s2_starts, args.n_main, args.n_s2, args.seq_len, rng, device
        )
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1))
        loss.backward()
        if not math.isfinite(float(loss.item())):
            raise RuntimeError(f"Non-finite loss at step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run_loss += float(loss.item())
        run_n += 1

        if (step + 1) % 100 == 0:
            el = time.time() - t_start
            tok_s = ((step + 1) * toks_per_step) / max(1e-6, el)
            eta = ((args.steps - step - 1) * toks_per_step / max(1.0, tok_s)) / 60.0
            print(
                f"step {step+1:4d}/{args.steps} | lr={lr:.2e} | loss={run_loss/run_n:.4f} | "
                f"{tok_s/1000:.1f}k tok/s | ETA={eta:.1f} min",
                flush=True,
            )
            run_loss = 0.0
            run_n = 0

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            vl, vp = evaluate_val(model, val_arr, args.seq_len, 16, 64, device)
            is_best = vl < best_val
            if is_best:
                best_val = vl
                best_step = step + 1
                torch.save(model.state_dict(), OUT_PT)
            el = time.time() - t_start
            print(
                f"  [EVAL step {step+1:4d}] val_ce={vl:.4f}  val_ppl={vp:.2f}  "
                f"elapsed={el/60:.1f}m {'*BEST*' if is_best else ''}",
                flush=True,
            )
            curve.append({"step": step + 1, "val_ce": round(vl, 5), "val_ppl": round(vp, 3), "elapsed_s": round(el, 1)})

    # If step 0 happened to be strictly best, still save final? No, keep best!
    total_s = time.time() - t_start
    metrics = {
        "model": "Looped-MG+KD-S2",
        "init_val_ce": round(init_val, 5),
        "best_step": best_step,
        "best_val_ce": round(best_val, 5),
        "best_val_ppl": round(math.exp(min(20.0, best_val)), 3),
        "steps": args.steps,
        "tokens_seen": args.steps * toks_per_step,
        "n_main": args.n_main,
        "n_s2": args.n_s2,
        "total_s": round(total_s, 1),
        "avg_tok_s": round((args.steps * toks_per_step) / max(1e-6, total_s), 1),
        "decontamination_overlaps": 0,
        "curve": curve,
    }
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== STAGE-2 POLISH COMPLETE ===", flush=True)
    print(f"Stage-1 val_ce={init_val:.4f} -> Stage-2 best val_ce={best_val:.4f} (PPL={metrics['best_val_ppl']:.2f}) at step {best_step}", flush=True)
    print(f"Saved model -> {OUT_PT}", flush=True)


if __name__ == "__main__":
    main()
