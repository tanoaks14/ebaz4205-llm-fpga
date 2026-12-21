#!/usr/bin/env python3
"""
export_onboard_bench.py — Export the exact 7-Dimension Intelligence Benchmark
from eval_intelligence_bench.py into a compact self-contained binary (BNC1)
that runs 100% natively on the EBAZ4205 Zynq-7010 V4 FPGA inside v4_loop_run.c.
"""
import json
import os
import struct
import sys

from transformers import PreTrainedTokenizerFast

SW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SW_DIR)
import train_loop_bitnet as tlb  # noqa: E402
import eval_intelligence_bench as eib  # noqa: E402

BASE_DIR = "/home/akshay/Projects/ebaz4205/smollm_accel/models"
HF_TOK = os.path.join(BASE_DIR, "hf_cache", "tokenizer.json")
MAP_JSON = os.path.join(BASE_DIR, "loop_distill_v8192_map.json")
OUT_BIN = os.path.join(BASE_DIR, "onboard_bench_v8192.bin")


def make_encoder(hf_tok_path, map_json_path):
    tok = PreTrainedTokenizerFast(tokenizer_file=hf_tok_path)
    with open(map_json_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    s2t = m["student_to_teacher"]
    t2s = {int(tid): sid for sid, tid in enumerate(s2t)}
    ascii_map = m["ascii_char_to_sid"]
    space_sid = int(ascii_map.get(" ", 0))

    def encode(text):
        t_ids = tok.encode(text, add_special_tokens=False)
        out = []
        for tid in t_ids:
            sid = t2s.get(tid)
            if sid is not None:
                out.append(sid)
            else:
                piece = tok.decode([tid])
                for ch in piece:
                    out.append(int(ascii_map.get(ch, space_sid)))
        return out

    def decode(ids):
        t_ids = [s2t[i] for i in ids if 0 < i < len(s2t)]
        return tok.decode(t_ids, skip_special_tokens=True)

    return encode, decode


def pack_seq(ids, start_idx, cand_bytes, max_seq=256):
    if len(ids) > max_seq:
        drop = len(ids) - max_seq
        ids = ids[drop:]
        start_idx = max(1, start_idx - drop)
    return struct.pack("<HHH", len(ids), start_idx, cand_bytes) + struct.pack(f"<{len(ids)}H", *ids)


def pack_str(s):
    b = s.encode("utf-8")
    return struct.pack("<H", len(b)) + b


def main():
    encode, decode = make_encoder(HF_TOK, MAP_JSON)

    def build_pair_list(items):
        out = []
        for ctx, good, bad in items:
            ctx_ids = encode(ctx)
            opts = []
            for cand in (good, bad):
                full_ids = encode(ctx + cand)
                start = len(ctx_ids) if full_ids[: len(ctx_ids)] == ctx_ids else max(1, len(ctx_ids) - 1)
                cbytes = max(1, len(cand.encode("utf-8")))
                opts.append((full_ids, start, cbytes))
            out.append(opts)
        return out

    def build_4way_list(items):
        out = []
        for ctx, cands in items:
            assert len(cands) == 4
            ctx_ids = encode(ctx)
            opts = []
            for cand in cands:
                full_ids = encode(ctx + cand)
                start = len(ctx_ids) if full_ids[: len(ctx_ids)] == ctx_ids else max(1, len(ctx_ids) - 1)
                cbytes = max(1, len(cand.encode("utf-8")))
                opts.append((full_ids, start, cbytes))
            out.append(opts)
        return out

    d1 = build_pair_list(eib.D1_COMMONSENSE)
    d2 = build_pair_list(eib.D2_GRAMMAR)
    d3 = build_4way_list(eib.D3_MEMORY)
    d4 = build_pair_list(eib.D4_LOGIC)

    gen_prompts = [(p, encode(p)) for p in eib.GEN_PROMPTS]
    show_prompts = [(p, encode(p)) for p in eib.SHOWCASE_PROMPTS]

    # Exact 40 held-out 512-byte passages from last 5% of tinystories_valid.txt
    with open(tlb.DATA_TXT, "r", encoding="utf-8", errors="ignore") as f:
        full_txt = f.read()
    val_slice = full_txt[int(len(full_txt) * 0.95) :]
    docs = [d.strip() for d in val_slice.split("<|endoftext|>") if len(d.strip()) >= 520]
    passages_raw = [d[:512] for d in docs[:40]]
    passages = []
    for p in passages_raw:
        ids = encode(p)[:256]
        if len(ids) < 12:
            continue
        cov_bytes = len(decode(ids[1:]).encode("utf-8"))
        if cov_bytes <= 0:
            continue
        T = len(ids) - 1
        t1 = max(1, T // 3)
        b_early = max(1, len(decode(ids[1 : 1 + t1]).encode("utf-8")))
        b_late = max(1, len(decode(ids[1 + (T - t1) : 1 + T]).encode("utf-8")))
        passages.append((ids, cov_bytes, t1, b_early, b_late))

    lexicon = sorted(eib.build_english_vocab(tlb.DATA_TXT, min_freq=5))

    buf = bytearray()
    buf.extend(
        struct.pack(
            "<4sIIIIIIII",
            b"BNC1",
            1,
            len(d1),
            len(d2),
            len(d3),
            len(d4),
            len(gen_prompts),
            len(show_prompts),
            len(passages),
        )
    )
    buf.extend(struct.pack("<I", len(lexicon)))

    for group in (d1, d2):
        for opts in group:
            for ids, start, cbytes in opts:
                buf.extend(pack_seq(ids, start, cbytes))

    for opts in d3:
        for ids, start, cbytes in opts:
            buf.extend(pack_seq(ids, start, cbytes))

    for opts in d4:
        for ids, start, cbytes in opts:
            buf.extend(pack_seq(ids, start, cbytes))

    for text, ids in gen_prompts:
        buf.extend(pack_str(text))
        buf.extend(struct.pack("<H", len(ids)))
        buf.extend(struct.pack(f"<{len(ids)}H", *ids))

    for text, ids in show_prompts:
        buf.extend(pack_str(text))
        buf.extend(struct.pack("<H", len(ids)))
        buf.extend(struct.pack(f"<{len(ids)}H", *ids))

    for ids, cov_bytes, t1, b_early, b_late in passages:
        buf.extend(struct.pack("<HHHHH", len(ids), cov_bytes, t1, b_early, b_late))
        buf.extend(struct.pack(f"<{len(ids)}H", *ids))

    for w in lexicon:
        wb = w.encode("ascii", errors="ignore")
        buf.extend(struct.pack("<B", len(wb)))
        buf.extend(wb)

    with open(OUT_BIN, "wb") as f:
        f.write(buf)

    print(
        f"Wrote {OUT_BIN} ({len(buf):,} bytes = {len(buf)/1024:.1f} KiB)\n"
        f"  D1={len(d1)} pairs, D2={len(d2)} pairs, D3={len(d3)} 4-way, D4={len(d4)} pairs\n"
        f"  GEN={len(gen_prompts)} prompts, SHOW={len(show_prompts)} prompts, "
        f"D7={len(passages)} passages, LEX={len(lexicon):,} words"
    )


if __name__ == "__main__":
    main()
