#!/usr/bin/env python3
"""
export_smollm_q4.py — Fast numpy-only exporter for SmolLM2-135M-Instruct -> EBAZ4205 V3 Q4G64.

Downloads (and caches) config.json, tokenizer.json, and model.safetensors directly from Hugging Face
without requiring PyTorch or transformers.

Outputs:
  models/smollm2-135m.q4b (SQ4B v2):
    - 64-byte header (<4sIIIIIIIffIII12s)
    - Section 1 (FP32): layer input_layernorm, post_attention_layernorm (l=0..29), final model.norm
    - Section 2 (Q4G64, 8B-aligned, contiguous for phys 0x0A000000):
        embed_tokens, then per layer q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
  models/smollm2-135m.tok (STOK):
    - 12-byte header (<4sII): magic="STOK", vocab_size, num_merges
    - byte_to_id[256] (uint32[256])
    - vocab_size entries: uint16 len + raw bytes
    - num_merges entries in rank order: uint32 left_id, right_id, merged_id
"""
import argparse
import json
import os
import struct
import sys
import urllib.request

HF_BASE = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main"
DEFAULT_CACHE = "/home/akshay/Projects/ebaz4205/smollm_accel/models/hf_cache"
DEFAULT_Q4B = "/home/akshay/Projects/ebaz4205/smollm_accel/models/smollm2-135m.q4b"
DEFAULT_TOK = "/home/akshay/Projects/ebaz4205/smollm_accel/models/smollm2-135m.tok"


def download_if_missing(filename, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, filename)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"Using cached {dst} ({os.path.getsize(dst) / (1024*1024):.2f} MiB)")
        return dst
    url = f"{HF_BASE}/{filename}"
    tmp = dst + ".part"
    print(f"Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ebaz4205-smollm-exporter/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        last_pct = -1
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 10 or done == total:
                        print(f"  {pct:3d}% ({done / (1024*1024):.1f} / {total / (1024*1024):.1f} MiB)", flush=True)
                        last_pct = pct
    os.replace(tmp, dst)
    return dst


def load_safetensors_index(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    data_start = 8 + hlen
    return hdr, data_start


def read_tensor_f32(f, hdr, data_start, name):
    import numpy as np
    meta = hdr[name]
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    off0, off1 = meta["data_offsets"]
    f.seek(data_start + off0)
    raw = f.read(off1 - off0)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    else:
        raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")
    return arr.reshape(shape)


def quantize_q4g64(arr_f32):
    """Quantize 2D float32 array [M, K] into exact V3 Q4G64 bytes. Returns (bytes, max_abs_scale_q)."""
    import numpy as np
    M, K = arr_f32.shape
    assert K % 64 == 0, f"K={K} must be a multiple of 64"
    G = K // 64
    arr_g = arr_f32.reshape(M, G, 64)
    amax = np.max(np.abs(arr_g), axis=2, keepdims=True)
    scales_fp = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float32)
    inv_scale = np.where(scales_fp > 0.0, 1.0 / scales_fp, 0.0).astype(np.float32)
    q = np.clip(np.rint(arr_g * inv_scale), -8, 7).astype(np.int8)

    scales_q = np.clip(
        np.rint(scales_fp.squeeze(-1).astype(np.float64) * float(1 << 20)),
        -(1 << 31),
        (1 << 31) - 1,
    ).astype(np.int32)
    max_sc = int(np.max(np.abs(scales_q))) if scales_q.size else 0

    out = bytearray(M * G * 40)
    view_u64 = np.frombuffer(out, dtype=np.uint64).reshape(M, G, 5)
    view_u64[:, :, 0] = scales_q.view(np.uint32).astype(np.uint64)

    qu = (q.astype(np.int16) & 0x0F).astype(np.uint64)
    for b in range(4):
        word = np.zeros((M, G), dtype=np.uint64)
        for i in range(16):
            word |= qu[:, :, b * 16 + i] << np.uint64(i * 4)
        view_u64[:, :, 1 + b] = word
    return bytes(out), max_sc


def gpt2_bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def export_tokenizer(tok_json_path, out_path):
    with open(tok_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    vocab_map = data["model"]["vocab"]  # token_str -> id
    merges_raw = data["model"]["merges"]
    added_tokens = data.get("added_tokens", [])
    added_ids = {int(t["id"]): t["content"] for t in added_tokens}

    vocab_size = max(max(vocab_map.values()), max(added_ids.keys()) if added_ids else 0) + 1
    id_to_piece = [""] * vocab_size
    for s, tid in vocab_map.items():
        id_to_piece[int(tid)] = s
    for tid, content in added_ids.items():
        id_to_piece[tid] = content

    b2u = gpt2_bytes_to_unicode()
    u2b = {u: b for b, u in b2u.items()}

    # Decode each token to raw UTF-8 bytes
    tok_bytes = [b""] * vocab_size
    for tid in range(vocab_size):
        if tid in added_ids:
            tok_bytes[tid] = added_ids[tid].encode("utf-8")
        else:
            s = id_to_piece[tid]
            try:
                tok_bytes[tid] = bytes(u2b[ch] for ch in s)
            except KeyError:
                tok_bytes[tid] = s.encode("utf-8")

    # Build byte_to_id[256] (missing unused control/high bytes fall back to 0)
    byte_to_id = [0] * 256
    missing_bytes = 0
    for b in range(256):
        piece = b2u[b]
        if piece in vocab_map:
            byte_to_id[b] = int(vocab_map[piece])
        else:
            byte_to_id[b] = 0
            missing_bytes += 1
    if missing_bytes:
        print(f"Note: {missing_bytes} unused single bytes absent from vocab (mapped to 0)")

    # Build merges in rank order
    merges = []
    skipped = 0
    for m in merges_raw:
        if isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                skipped += 1
                continue
            a, b = parts
        else:
            a, b = m[0], m[1]
        ab = a + b
        if a in vocab_map and b in vocab_map and ab in vocab_map:
            merges.append((int(vocab_map[a]), int(vocab_map[b]), int(vocab_map[ab])))
        else:
            skipped += 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"STOK", vocab_size, len(merges)))
        f.write(struct.pack("<256I", *byte_to_id))
        for tb in tok_bytes:
            assert len(tb) <= 65535
            f.write(struct.pack("<H", len(tb)))
            f.write(tb)
        for l_id, r_id, m_id in merges:
            f.write(struct.pack("<III", l_id, r_id, m_id))

    print(
        f"Wrote {out_path}: {os.path.getsize(out_path) / 1024:.1f} KiB "
        f"(vocab={vocab_size}, merges={len(merges)}, skipped={skipped})"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--out", default=DEFAULT_Q4B)
    ap.add_argument("--tok-out", default=DEFAULT_TOK)
    args = ap.parse_args()

    try:
        import numpy as np  # noqa: F401
    except ImportError:
        print("numpy is required (try: uv run --with numpy python3 ...)", file=sys.stderr)
        sys.exit(1)

    cfg_path = download_if_missing("config.json", args.cache)
    tok_path = download_if_missing("tokenizer.json", args.cache)
    st_path = download_if_missing("model.safetensors", args.cache)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    vocab_size = int(cfg["vocab_size"])
    rope_theta = float(cfg.get("rope_theta", 100000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    assert not cfg.get("rope_interleaved", False), "Expected non-interleaved (half-split) RoPE"
    print(
        f"Config: dim={dim} hidden={hidden_dim} layers={n_layers} "
        f"heads={n_heads}/{n_kv_heads} vocab={vocab_size} theta={rope_theta} eps={rms_eps}"
    )

    hdr, data_start = load_safetensors_index(st_path)
    norm_chunks = []
    q4_chunks = []
    max_scale_q = 0
    max_groups = 0

    with open(st_path, "rb") as sf:
        # Section 1: FP32 norms
        for l in range(n_layers):
            p = f"model.layers.{l}"
            norm_chunks.append(read_tensor_f32(sf, hdr, data_start, f"{p}.input_layernorm.weight").tobytes())
            norm_chunks.append(read_tensor_f32(sf, hdr, data_start, f"{p}.post_attention_layernorm.weight").tobytes())
        norm_chunks.append(read_tensor_f32(sf, hdr, data_start, "model.norm.weight").tobytes())

        # Section 2: Q4G64 weights (embed_tokens first, then layer projections)
        print("Quantizing embed_tokens...", flush=True)
        emb = read_tensor_f32(sf, hdr, data_start, "model.embed_tokens.weight")
        qb, ms = quantize_q4g64(emb)
        q4_chunks.append(qb)
        max_scale_q = max(max_scale_q, ms)
        max_groups = max(max_groups, emb.shape[1] // 64)

        proj_names = (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
        for l in range(n_layers):
            if l % 5 == 0 or l == n_layers - 1:
                print(f"Quantizing layer {l:2d}/{n_layers - 1}...", flush=True)
            for proj in proj_names:
                t = read_tensor_f32(sf, hdr, data_start, f"model.layers.{l}.{proj}.weight")
                qb, ms = quantize_q4g64(t)
                q4_chunks.append(qb)
                max_scale_q = max(max_scale_q, ms)
                max_groups = max(max_groups, t.shape[1] // 64)

    norm_bytes = sum(len(c) for c in norm_chunks)
    q4_bytes = sum(len(c) for c in q4_chunks)

    # Worst-case |gdot| per group of 64 weights: 64 * 8 * 127 = 65024
    # Choose scale_shift starting at 10, auto-increment until strictly < 2^31 - 1
    scale_shift = 10
    worst_acc = max_groups * 65024 * max_scale_q
    while (worst_acc >> scale_shift) >= (1 << 31) - 1:
        scale_shift += 1
    print(
        f"Overflow check: max_groups={max_groups}, max_scale_q={max_scale_q} "
        f"(fp={max_scale_q / (1 << 20):.6f}), worst_acc={worst_acc}, "
        f"worst_out={worst_acc >> scale_shift}, chosen scale_shift={scale_shift}"
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    header = struct.pack(
        "<4sIIIIIIIffIII12s",
        b"SQ4B",
        2,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        vocab_size,
        rope_theta,
        rms_eps,
        q4_bytes,
        norm_bytes,
        scale_shift,
        b"\x00" * 12,
    )
    assert len(header) == 64, f"Header must be 64 bytes, got {len(header)}"

    with open(args.out, "wb") as f:
        f.write(header)
        for c in norm_chunks:
            f.write(c)
        for c in q4_chunks:
            f.write(c)

    total_sz = os.path.getsize(args.out)
    print(
        f"Wrote {args.out}: {total_sz} bytes ({total_sz / (1024*1024):.2f} MiB) "
        f"[hdr=64, norm={norm_bytes}, q4={q4_bytes}]"
    )
    export_tokenizer(tok_path, args.tok_out)


if __name__ == "__main__":
    main()
