#!/usr/bin/env python3
"""
export_v4_mg_kd.py — Export Looped-MG+KD-S2 (3.18M, V=8,192, Multigrid V-Cycle + FiLM + Rank-4 LoRA)
to EBAZ4205 V4 BRAM-Resident format (T4B2 + pruned STOK tokenizer).

Exact V4 hardware compatibility:
  Shared ternary core remains EXACTLY 192 KiB (48 RAMB36E1):
    dim=256, d_kv=128 (4Q/2KV, hd=64), hidden=768, 786,432 ternary weights.
  Extension arrays (FiLM, Rank-4 LoRA, Multigrid mg_down/mg_up/mg_gate) run in ARMv7 NEON
  and are overlapped with V4 BRAM-resident GEMVs.
"""
import json
import os
import struct
import sys

import numpy as np
import torch

SW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SW_DIR)
import train_loop_bitnet as tlb  # noqa: E402
import ablation_loop_tricks as alt  # noqa: E402
import export_smollm_q4 as esq  # noqa: E402

BASE_DIR = "/home/akshay/Projects/ebaz4205/smollm_accel/models"
HF_TOK_JSON = os.path.join(BASE_DIR, "hf_cache", "tokenizer.json")
MAP_JSON = os.path.join(BASE_DIR, "loop_distill_v8192_map.json")
IN_PT = os.path.join(BASE_DIR, "loop_mg_distill_s2_best.pt")
OUT_T4B = os.path.join(BASE_DIR, "loop_mg_kd_v4.t4b")
OUT_TOK = os.path.join(BASE_DIR, "loop_mg_kd_v8192.tok")


def export_t4b2(model, out_path, scale_shift=6):
    model.eval()
    D, DKV, H, L, V = model.dim, model.d_kv, model.hidden, model.n_loops, model.vocab_size
    assert model.use_vcycle and model.use_film and model.use_lora

    # Pack exact V4 192 KiB W_BRAM + 5 KiB SCALE_BRAM using train_loop_bitnet.pack_ternary_matrix
    layers = [
        ("q_proj", model.q_proj.weight),
        ("k_proj", model.k_proj.weight),
        ("v_proj", model.v_proj.weight),
        ("o_proj", model.o_proj.weight),
        ("gate_proj", model.gate_proj.weight),
        ("up_proj", model.up_proj.weight),
        ("down_proj", model.down_proj.weight),
    ]
    w_parts = []
    s_parts = []
    for name, wt in layers:
        beats, sc = tlb.pack_ternary_matrix(wt)
        w_parts.append(beats)
        s_parts.append(sc)
        print(f"  packed {name:9s}: shape={tuple(wt.shape)} beats={len(beats):5d} max_sc={sc.max():.5f}")

    all_w = np.concatenate(w_parts)
    all_s_fp = np.concatenate(s_parts)
    assert len(all_w) == 24576, f"Expected 24576 weight beats, got {len(all_w)}"
    assert len(all_s_fp) == 2560, f"Expected 2560 row scales, got {len(all_s_fp)}"

    max_sc_fp = float(all_s_fp.max())
    scale_q_bits = 14
    while scale_q_bits > 0:
        max_i16 = int(round(max_sc_fp * (1 << scale_q_bits)))
        worst_out = (768 * 127 * max_i16) >> scale_shift
        if max_i16 <= 32766 and worst_out < (1 << 31) - 1:
            break
        scale_q_bits -= 1
    assert scale_q_bits >= 8, f"Unexpectedly small scale_q_bits={scale_q_bits}"

    all_s_i16 = np.clip(np.rint(all_s_fp * float(1 << scale_q_bits)), 1, 32766).astype(np.int16)
    print(
        f"  scales: max_fp={max_sc_fp:.6f} scale_q_bits={scale_q_bits} "
        f"max_i16={int(all_s_i16.max())} scale_shift={scale_shift} "
        f"worst_y={(768 * 127 * int(all_s_i16.max())) >> scale_shift}"
    )

    w_bytes = all_w.tobytes()
    s_bytes = all_s_i16.tobytes()
    assert len(w_bytes) == 196608
    assert len(s_bytes) == 5120

    # Core norms + step embeddings
    attn_norms = np.stack([m.weight.detach().float().cpu().numpy() for m in model.attn_norms], axis=0)
    ffn_norms = np.stack([m.weight.detach().float().cpu().numpy() for m in model.ffn_norms], axis=0)
    loop_embs = model.loop_embs.detach().float().cpu().numpy()
    final_norm = model.final_norm.weight.detach().float().cpu().numpy()

    # Tied INT8 embeddings / lm_head
    emb = model.embed_tokens.detach().float().cpu().numpy()
    emb_amax = np.max(np.abs(emb), axis=1, keepdims=True)
    emb_sc = np.where(emb_amax > 1e-5, emb_amax / 127.0, 1e-5 / 127.0).astype(np.float32)
    emb_i8 = np.clip(np.rint(emb / emb_sc), -127, 127).astype(np.int8)
    emb_sc_f32 = emb_sc.squeeze(-1)

    # T4B2 extension arrays (FiLM, Rank-4 LoRA pre-scaled by 1/rank, Multigrid V-Cycle)
    film_attn_s = (1.0 + model.film_attn_s.detach().float().cpu().numpy()).astype(np.float32)
    film_attn_b = model.film_attn_b.detach().float().cpu().numpy().astype(np.float32)
    film_ffn_s = (1.0 + model.film_ffn_s.detach().float().cpu().numpy()).astype(np.float32)
    film_ffn_b = model.film_ffn_b.detach().float().cpu().numpy().astype(np.float32)

    lora_q_A = model.lora_q.A.detach().float().cpu().numpy().astype(np.float32)
    lora_q_B = (model.lora_q.B.detach().float().cpu().numpy() * model.lora_q.scale).astype(np.float32)
    lora_o_A = model.lora_o.A.detach().float().cpu().numpy().astype(np.float32)
    lora_o_B = (model.lora_o.B.detach().float().cpu().numpy() * model.lora_o.scale).astype(np.float32)
    lora_g_A = model.lora_g.A.detach().float().cpu().numpy().astype(np.float32)
    lora_g_B = (model.lora_g.B.detach().float().cpu().numpy() * model.lora_g.scale).astype(np.float32)
    lora_d_A = model.lora_d.A.detach().float().cpu().numpy().astype(np.float32)
    lora_d_B = (model.lora_d.B.detach().float().cpu().numpy() * model.lora_d.scale).astype(np.float32)

    mg_down_W = model.mg_down.weight.detach().float().cpu().numpy().astype(np.float32)
    mg_up_W = model.mg_up.weight.detach().float().cpu().numpy().astype(np.float32)
    mg_gate = torch.sigmoid(model.mg_gate.detach().float()).cpu().numpy().astype(np.float32)

    flags = 1  # bit0 = multigrid_vcycle + film + lora
    lora_rank = int(lora_q_A.shape[1])

    header = struct.pack(
        "<4sIIIIIIIIffIIIIHH",
        b"T4B2",
        2,
        D,
        DKV,
        H,
        L,
        model.n_heads,
        model.n_kv_heads,
        V,
        float(10000.0),
        float(model.eps),
        int(scale_shift),
        int(scale_q_bits),
        len(w_bytes),
        len(s_bytes),
        flags,
        lora_rank,
    )
    assert len(header) == 64

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(w_bytes)
        f.write(s_bytes)
        f.write(attn_norms.astype(np.float32).tobytes())
        f.write(ffn_norms.astype(np.float32).tobytes())
        f.write(loop_embs.astype(np.float32).tobytes())
        f.write(final_norm.astype(np.float32).tobytes())
        f.write(emb_i8.tobytes())
        f.write(emb_sc_f32.tobytes())
        # T4B2 extensions
        f.write(film_attn_s.tobytes())
        f.write(film_attn_b.tobytes())
        f.write(film_ffn_s.tobytes())
        f.write(film_ffn_b.tobytes())
        f.write(lora_q_A.tobytes())
        f.write(lora_q_B.tobytes())
        f.write(lora_o_A.tobytes())
        f.write(lora_o_B.tobytes())
        f.write(lora_g_A.tobytes())
        f.write(lora_g_B.tobytes())
        f.write(lora_d_A.tobytes())
        f.write(lora_d_B.tobytes())
        f.write(mg_down_W.tobytes())
        f.write(mg_up_W.tobytes())
        f.write(mg_gate.tobytes())

    sz = os.path.getsize(out_path)
    print(f"Wrote T4B2 -> {out_path} ({sz:,} bytes = {sz/(1024*1024):.2f} MiB)")


def export_pruned_stok(hf_tok_json, map_json, out_path):
    with open(hf_tok_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(map_json, "r", encoding="utf-8") as f:
        mp = json.load(f)

    s2t = mp["student_to_teacher"]
    t2s = {int(tid): sid for sid, tid in enumerate(s2t)}
    ascii_char_to_sid = mp["ascii_char_to_sid"]
    V = len(s2t)

    vocab_map = data["model"]["vocab"]
    merges_raw = data["model"]["merges"]
    added_ids = {int(t["id"]): t["content"] for t in data.get("added_tokens", [])}

    full_vs = max(max(vocab_map.values()), max(added_ids.keys()) if added_ids else 0) + 1
    id_to_piece = [""] * full_vs
    for s, tid in vocab_map.items():
        id_to_piece[int(tid)] = s
    for tid, content in added_ids.items():
        id_to_piece[tid] = content

    b2u = esq.gpt2_bytes_to_unicode()
    u2b = {u: b for b, u in b2u.items()}

    # Decode each student token to raw UTF-8 bytes
    tok_bytes = []
    for sid, tid in enumerate(s2t):
        if sid == 0:
            tok_bytes.append(b"<|endoftext|>")
        elif tid in added_ids:
            tok_bytes.append(added_ids[tid].encode("utf-8"))
        else:
            p = id_to_piece[tid]
            bs = bytes(u2b[ch] for ch in p if ch in u2b)
            tok_bytes.append(bs)

    # byte_to_id[256] using ascii_char_to_sid (fallback to space)
    space_sid = int(ascii_char_to_sid.get(" ", 0))
    byte_to_id = [space_sid] * 256
    for ch, sid in ascii_char_to_sid.items():
        b = ord(ch)
        if 0 <= b < 256:
            byte_to_id[b] = int(sid)

    # Filter SmolLM2 merges in exact rank order where (a, b, m) all live in t2s
    kept_merges = []
    for mg in merges_raw:
        if isinstance(mg, list):
            p_a, p_b = mg[0], mg[1]
        else:
            p_a, p_b = mg.split(" ", 1)
        ta = vocab_map.get(p_a)
        tb = vocab_map.get(p_b)
        tm = vocab_map.get(p_a + p_b)
        if ta is not None and tb is not None and tm is not None:
            if ta in t2s and tb in t2s and tm in t2s:
                kept_merges.append((t2s[ta], t2s[tb], t2s[tm]))

    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"STOK", V, len(kept_merges)))
        f.write(struct.pack("<256I", *byte_to_id))
        for tb in tok_bytes:
            f.write(struct.pack("<H", len(tb)))
            f.write(tb)
        for a, b, m in kept_merges:
            f.write(struct.pack("<III", a, b, m))

    sz = os.path.getsize(out_path)
    print(f"Wrote pruned STOK -> {out_path} ({V} tokens, {len(kept_merges)} merges, {sz/1024:.1f} KiB)")
    return tok_bytes


def main():
    with open(MAP_JSON, "r", encoding="utf-8") as f:
        mp = json.load(f)
    V = int(mp["vocab_size"])

    print(f"Loading {IN_PT} ...")
    model = alt.FlexBitNetLoopedLM(
        variant="multigrid_film_lora",
        vocab_size=V,
        dim=256,
        hidden=768,
        n_heads=4,
        n_kv_heads=2,
        n_loops=12,
        max_seq=256,
    )
    model.load_state_dict(torch.load(IN_PT, map_location="cpu"))
    model.eval()

    export_t4b2(model, OUT_T4B, scale_shift=6)
    tok_bytes = export_pruned_stok(HF_TOK_JSON, MAP_JSON, OUT_TOK)

    # Exact causal greedy reference for C parity check (no odd-left-pad shift!)
    p_ids = tlb.encode_prompt_stok(OUT_TOK, "Once upon a time,")
    print(f"\nPrompt 'Once upon a time,' -> STOK ids={p_ids}")
    ids = list(p_ids)
    gen = []
    with torch.no_grad():
        for _ in range(32):
            # Exact causal forward: pad tail with 0 to even length so pos 0..len-1 match KV-cached C!
            seq = list(ids)
            orig_len = len(seq)
            if orig_len % 2 == 1:
                seq.append(0)
            inp = torch.tensor([seq], dtype=torch.long)
            lg, _, _ = model(inp)
            nxt = int(torch.argmax(lg[0, orig_len - 1].float()).item())
            if nxt == 0:
                break
            ids.append(nxt)
            gen.append(nxt)
    txt = b"".join(tok_bytes[i] for i in gen).decode("utf-8", errors="replace")
    print(f"PyTorch greedy 32-tok ref:\n  Once upon a time,{txt}")


if __name__ == "__main__":
    main()
