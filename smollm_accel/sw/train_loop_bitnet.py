#!/usr/bin/env python3
"""
train_loop_bitnet.py — Train a real BitNet b1.58 12-Loop Transformer on TinyStories
and export it directly to EBAZ4205 V4 BRAM-Resident Ternary NPU format (T4B1 + STOK).

Exact V4 hardware config:
  dim=256, d_kv=128 (4Q / 2KV, head_dim=64), hidden=768, n_loops=12, vocab=1024
  Shared ternary weights: 786,432 weights = 192 KiB (fits 100% inside 48 RAMB36E1!)
  Per-loop FP32 norms + step embeddings: ~36 KiB (stay in ARM L2 cache!)
  Tied INT8 embeddings / lm_head: 262 KiB (stay in ARM L2 cache!)
"""
import argparse
import collections
import math
import os
import re
import struct
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
BASE_DIR = "/home/akshay/Projects/ebaz4205/smollm_accel/models"
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_TXT = os.path.join(DATA_DIR, "tinystories_valid.txt")
TOK_OUT = os.path.join(BASE_DIR, "loop_tinystories.tok")
T4B_OUT = os.path.join(BASE_DIR, "loop_tinystories_v4.t4b")
PT_OUT = os.path.join(BASE_DIR, "loop_tinystories_best.pt")
TRAIN_BIN = os.path.join(DATA_DIR, "tinystories_train_v1024.bin")
VAL_BIN = os.path.join(DATA_DIR, "tinystories_val_v1024.bin")

CHUNK_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""",
    re.IGNORECASE,
)


def download_dataset(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        print(f"Using cached dataset {path} ({os.path.getsize(path)/(1024*1024):.2f} MiB)")
        return
    print(f"Downloading {DATA_URL} ...")
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": "ebaz4205-bitnet-trainer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    with open(path, "wb") as f:
        f.write(data)
    print(f"Downloaded {len(data)/(1024*1024):.2f} MiB -> {path}")


def train_and_encode_bpe(txt_path, tok_out, train_bin, val_bin, vocab_size=1024):
    if (
        os.path.exists(tok_out)
        and os.path.exists(train_bin)
        and os.path.exists(val_bin)
        and os.path.getsize(train_bin) > 100_000
    ):
        print(f"Using cached tokenizer {tok_out} and encoded bins.")
        tok_bytes = load_stok_bytes(tok_out)
        return tok_bytes

    t0 = time.time()
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read()

    # Token layout: 0 = <|endoftext|>, 1..256 = raw bytes 0..255, 257..1023 = BPE merges
    num_merges = vocab_size - 257
    byte_to_id = [b + 1 for b in range(256)]
    tok_bytes = [b"<|endoftext|>"] + [bytes([b]) for b in range(256)]

    # Train BPE merges on 1.5 MB slice for speed
    sample_text = raw_text[:1_500_000].replace("<|endoftext|>", "")
    chunk_counts = collections.Counter(CHUNK_RE.findall(sample_text))
    words = []
    freqs = []
    for ch, cnt in chunk_counts.items():
        b = ch.encode("utf-8")
        if len(b) >= 2:
            words.append([x + 1 for x in b])
            freqs.append(cnt)

    # Incremental pair count index
    pair_counts = collections.Counter()
    for w, fr in zip(words, freqs):
        for i in range(len(w) - 1):
            pair_counts[(w[i], w[i + 1])] += fr

    merges = []
    for m_idx in range(num_merges):
        if not pair_counts:
            break
        best_pair, best_cnt = pair_counts.most_common(1)[0]
        if best_cnt < 2:
            break
        a, b = best_pair
        new_id = 257 + m_idx
        merges.append((a, b, new_id))
        tok_bytes.append(tok_bytes[a] + tok_bytes[b])
        del pair_counts[best_pair]

        # Apply merge and update pair counts in affected words
        for wi, w in enumerate(words):
            if len(w) < 2:
                continue
            # Quick membership check
            found = False
            for i in range(len(w) - 1):
                if w[i] == a and w[i + 1] == b:
                    found = True
                    break
            if not found:
                continue
            fr = freqs[wi]
            for i in range(len(w) - 1):
                pair_counts[(w[i], w[i + 1])] -= fr
                if pair_counts[(w[i], w[i + 1])] <= 0:
                    pair_counts.pop((w[i], w[i + 1]), None)
            nw = []
            i = 0
            ln = len(w)
            while i < ln:
                if i + 1 < ln and w[i] == a and w[i + 1] == b:
                    nw.append(new_id)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            words[wi] = nw
            for i in range(len(nw) - 1):
                pair_counts[(nw[i], nw[i + 1])] += fr

    # Save STOK binary
    os.makedirs(os.path.dirname(tok_out), exist_ok=True)
    with open(tok_out, "wb") as f:
        f.write(struct.pack("<4sII", b"STOK", len(tok_bytes), len(merges)))
        f.write(struct.pack("<256I", *byte_to_id))
        for tb in tok_bytes:
            f.write(struct.pack("<H", len(tb)))
            f.write(tb)
        for a, b, mid in merges:
            f.write(struct.pack("<III", a, b, mid))
    print(f"Trained BPE ({len(tok_bytes)} tokens, {len(merges)} merges) in {time.time()-t0:.1f}s -> {tok_out}")

    # Encode full corpus with chunk memoization
    t1 = time.time()
    merge_rank = {(a, b): (r, mid) for r, (a, b, mid) in enumerate(merges)}
    cache = {}

    def encode_chunk_fast(ch_str):
        res = cache.get(ch_str)
        if res is not None:
            return res
        seq = [x + 1 for x in ch_str.encode("utf-8")]
        while len(seq) >= 2:
            best_r = 1_000_000_000
            best_p = -1
            best_m = -1
            for i in range(len(seq) - 1):
                info = merge_rank.get((seq[i], seq[i + 1]))
                if info is not None and info[0] < best_r:
                    best_r, best_m = info
                    best_p = i
            if best_p < 0:
                break
            seq[best_p : best_p + 2] = [best_m]
        tup = tuple(seq)
        cache[ch_str] = tup
        return tup

    ids = []
    docs = raw_text.split("<|endoftext|>")
    for d_idx, doc in enumerate(docs):
        if d_idx > 0:
            ids.append(0)
        if not doc:
            continue
        for ch in CHUNK_RE.findall(doc):
            ids.extend(encode_chunk_fast(ch))

    arr = np.asarray(ids, dtype=np.uint16)
    split = int(len(arr) * 0.95)
    arr[:split].tofile(train_bin)
    arr[split:].tofile(val_bin)
    print(
        f"Encoded {len(arr):,} tokens (train={split:,}, val={len(arr)-split:,}, "
        f"ratio={len(raw_text)/len(arr):.2f} B/tok) in {time.time()-t1:.1f}s"
    )
    return tok_bytes


def load_stok_bytes(tok_path):
    with open(tok_path, "rb") as f:
        magic, vs, nm = struct.unpack("<4sII", f.read(12))
        assert magic == b"STOK"
        f.read(256 * 4)
        out = []
        for _ in range(vs):
            (ln,) = struct.unpack("<H", f.read(2))
            out.append(f.read(ln))
        return out


def encode_prompt_stok(tok_path, text):
    with open(tok_path, "rb") as f:
        magic, vs, nm = struct.unpack("<4sII", f.read(12))
        assert magic == b"STOK"
        b2i = struct.unpack("<256I", f.read(256 * 4))
        for _ in range(vs):
            (ln,) = struct.unpack("<H", f.read(2))
            f.read(ln)
        merge_rank = {}
        for r in range(nm):
            a, b, mid = struct.unpack("<III", f.read(12))
            merge_rank[(a, b)] = (r, mid)
    out = []
    for ch in CHUNK_RE.findall(text):
        seq = [b2i[x] for x in ch.encode("utf-8")]
        while len(seq) >= 2:
            best_r, best_p, best_m = 10**9, -1, -1
            for i in range(len(seq) - 1):
                info = merge_rank.get((seq[i], seq[i + 1]))
                if info is not None and info[0] < best_r:
                    best_r, best_m = info
                    best_p = i
            if best_p < 0:
                break
            seq[best_p : best_p + 2] = [best_m]
        out.extend(seq)
    return out


# -------------------------------------------------------------------------
# Exact BitNet b1.58 Looped Transformer (Hardware-matched to V4)
# -------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class BitLinear(nn.Module):
    """Exact BitNet b1.58 linear: per-row absmean ternary weights + per-token INT8 absmax activations."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x):
        # Activation INT8 dynamic quantization (STE)
        x_f = x.float()
        x_scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        x_q = (x_f / x_scale).round().clamp(-127.0, 127.0)
        x_ste = x + ((x_q * x_scale).to(x.dtype) - x).detach()

        # Weight 1.58-bit ternary per-row absmean quantization (STE)
        w = self.weight
        w_f = w.float()
        w_scale = w_f.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
        w_tern = (w_f / w_scale).round().clamp(-1.0, 1.0)
        w_ste = w + ((w_tern * w_scale).to(w.dtype) - w).detach()

        return F.linear(x_ste, w_ste)


class BitNetLoopedLM(nn.Module):
    def __init__(
        self,
        vocab_size=1024,
        dim=256,
        hidden=768,
        n_heads=4,
        n_kv_heads=2,
        n_loops=12,
        max_seq=256,
        rope_theta=10000.0,
        eps=1e-5,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.d_kv = self.head_dim * n_kv_heads
        self.n_loops = n_loops
        self.max_seq = max_seq
        self.rope_theta = rope_theta
        self.eps = eps

        # Tied INT8-quantized embeddings / lm_head
        self.embed_tokens = nn.Parameter(torch.empty(vocab_size, dim))
        nn.init.normal_(self.embed_tokens, mean=0.0, std=0.02)

        # Shared ternary transformer block (lives 100% in V4's 192 KiB W_BRAM!)
        self.q_proj = BitLinear(dim, dim)
        self.k_proj = BitLinear(dim, self.d_kv)
        self.v_proj = BitLinear(dim, self.d_kv)
        self.o_proj = BitLinear(dim, dim)
        self.gate_proj = BitLinear(dim, hidden)
        self.up_proj = BitLinear(dim, hidden)
        self.down_proj = BitLinear(hidden, dim)

        # Per-loop lightweight FP32 norms + step embeddings (~36 KB total)
        self.attn_norms = nn.ModuleList([RMSNorm(dim, eps) for _ in range(n_loops)])
        self.ffn_norms = nn.ModuleList([RMSNorm(dim, eps) for _ in range(n_loops)])
        self.loop_embs = nn.Parameter(torch.zeros(n_loops, dim))
        nn.init.normal_(self.loop_embs, mean=0.0, std=0.02)
        self.final_norm = RMSNorm(dim, eps)

        # Precompute half-split RoPE tables
        half = self.head_dim // 2
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / self.head_dim))
        pos = torch.arange(0, max_seq, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_tab", freqs.cos(), persistent=False)
        self.register_buffer("sin_tab", freqs.sin(), persistent=False)

    def apply_rope(self, x, T):
        # x: [B, nH, T, hd], half-split (non-interleaved)
        half = self.head_dim // 2
        c = self.cos_tab[:T].to(x.dtype).view(1, 1, T, half)
        s = self.sin_tab[:T].to(x.dtype).view(1, 1, T, half)
        x0 = x[..., :half]
        x1 = x[..., half:]
        return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)

    def _quant_embed_ste(self):
        e = self.embed_tokens
        ef = e.float()
        sc = ef.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / 127.0
        eq = (ef / sc).round().clamp(-127.0, 127.0)
        return e + ((eq * sc).to(e.dtype) - e).detach()

    def forward(self, idx, targets=None):
        B, T = idx.shape
        e_ste = self._quant_embed_ste()
        x = F.embedding(idx, e_ste)
        kv_rep = self.n_heads // self.n_kv_heads

        for l in range(self.n_loops):
            x = x + self.loop_embs[l].to(x.dtype)
            h = self.attn_norms[l](x)
            q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

            q = self.apply_rope(q, T)
            k = self.apply_rope(k, T)
            if kv_rep > 1:
                k = k.repeat_interleave(kv_rep, dim=1)
                v = v.repeat_interleave(kv_rep, dim=1)

            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(B, T, self.dim)
            x = x + self.o_proj(y)

            h = self.ffn_norms[l](x)
            x = x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

        x = self.final_norm(x)
        # Dynamic INT8 activation quantization on lm_head input to match C runtime
        xf = x.float()
        xs = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        xq = (xf / xs).round().clamp(-127.0, 127.0)
        x_ste = x + ((xq * xs).to(x.dtype) - x).detach()
        logits = F.linear(x_ste, e_ste)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt_ids, max_new=120, temp=0.7, top_p=0.9):
        self.eval()
        ids = list(prompt_ids)
        device = self.embed_tokens.device
        for _ in range(max_new):
            inp = torch.tensor([ids[-self.max_seq :]], dtype=torch.long, device=device)
            logits, _ = self.forward(inp)
            lg = logits[0, -1].float()
            if temp <= 0.0:
                nxt = int(torch.argmax(lg).item())
            else:
                probs = F.softmax(lg / temp, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_p, dim=-1)
                mask = cum - sorted_p > top_p
                sorted_p[mask] = 0.0
                sorted_p /= sorted_p.sum()
                nxt = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
            if nxt == 0:
                break
            ids.append(nxt)
        return ids


def pack_ternary_matrix(w_tensor):
    """Quantize [M, K] weight to BitNet b1.58 ternary & pack into V4 256-bit words (2-bit: 01=+1, 11=-1, 00=0)."""
    w = w_tensor.detach().cpu().float().numpy()
    M, K = w.shape
    assert K % 128 == 0
    chunks = K // 128
    w_scale = np.maximum(np.mean(np.abs(w), axis=1, keepdims=True), 1e-5)
    w_tern = np.clip(np.rint(w / w_scale), -1, 1).astype(np.int8)

    # Encode: +1 -> 1 (2'b01), -1 -> 3 (2'b11), 0 -> 0 (2'b00)
    code = np.where(w_tern > 0, 1, np.where(w_tern < 0, 3, 0)).astype(np.uint64)
    # Reshape to [M * chunks, 4, 32] -> pack 32 x 2-bit codes per uint64
    code = code.reshape(M * chunks, 4, 32)
    beats = np.zeros((M * chunks, 4), dtype=np.uint64)
    for k in range(32):
        beats[:, :] |= code[:, :, k] << np.uint64(k * 2)
    return beats.reshape(-1), w_scale.squeeze(-1).astype(np.float32)


def export_t4b(model, out_path, scale_shift=6):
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
        beats, sc = pack_ternary_matrix(wt)
        w_parts.append(beats)
        s_parts.append(sc)
        print(f"  Pack {name:9s}: shape={tuple(wt.shape)} beats={len(beats):5d} max_sc={sc.max():.5f}")

    all_w = np.concatenate(w_parts)
    all_s_fp = np.concatenate(s_parts)
    assert len(all_w) == 24576, f"Expected 24576 weight beats, got {len(all_w)}"
    assert len(all_s_fp) == 2560, f"Expected 2560 row scales, got {len(all_s_fp)}"

    # Pick largest scale_q_bits <= 14 fitting signed int16 and V4 int32 output without overflow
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
        f"  Scales: max_fp={max_sc_fp:.6f} scale_q_bits={scale_q_bits} "
        f"max_i16={int(all_s_i16.max())} scale_shift={scale_shift} "
        f"worst_y={(768 * 127 * int(all_s_i16.max())) >> scale_shift}"
    )

    # Norms + loop embeddings (FP32)
    attn_norms = np.stack([n.weight.detach().cpu().float().numpy() for n in model.attn_norms], axis=0)
    ffn_norms = np.stack([n.weight.detach().cpu().float().numpy() for n in model.ffn_norms], axis=0)
    loop_embs = model.loop_embs.detach().cpu().float().numpy()
    final_norm = model.final_norm.weight.detach().cpu().float().numpy()

    # Tied embeddings / lm_head -> per-row INT8
    emb = model.embed_tokens.detach().cpu().float().numpy()
    emb_sc = np.maximum(np.max(np.abs(emb), axis=1, keepdims=True), 1e-5) / 127.0
    emb_i8 = np.clip(np.rint(emb / emb_sc), -127, 127).astype(np.int8)
    emb_sc_f32 = emb_sc.squeeze(-1).astype(np.float32)

    w_bytes = all_w.tobytes()
    s_bytes = all_s_i16.tobytes()
    assert len(w_bytes) == 196608
    assert len(s_bytes) == 5120

    header = struct.pack(
        "<4sIIIIIIIIffIIII4s",
        b"T4B1",
        1,
        model.dim,
        model.d_kv,
        model.hidden,
        model.n_loops,
        model.n_heads,
        model.n_kv_heads,
        model.vocab_size,
        float(model.rope_theta),
        float(model.eps),
        int(scale_shift),
        int(scale_q_bits),
        len(w_bytes),
        len(s_bytes),
        b"\x00" * 4,
    )
    assert len(header) == 64

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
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

    sz = os.path.getsize(out_path)
    print(f"Wrote {out_path}: {sz:,} bytes ({sz/1024:.1f} KiB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--loops", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    download_dataset(DATA_TXT)
    tok_bytes = train_and_encode_bpe(DATA_TXT, TOK_OUT, TRAIN_BIN, VAL_BIN, vocab_size=1024)

    train_data = np.fromfile(TRAIN_BIN, dtype=np.uint16).astype(np.int64)
    val_data = np.fromfile(VAL_BIN, dtype=np.uint16).astype(np.int64)
    train_t = torch.from_numpy(train_data).to(device)
    val_t = torch.from_numpy(val_data).to(device)
    print(f"Tokens loaded on {device}: train={len(train_t):,} val={len(val_t):,}")

    def get_batch(src, bs, seq):
        ix = torch.randint(0, len(src) - seq - 1, (bs,), device=device)
        offsets = torch.arange(seq, device=device)
        x = src[ix.unsqueeze(1) + offsets.unsqueeze(0)]
        y = src[ix.unsqueeze(1) + offsets.unsqueeze(0) + 1]
        return x, y

    model = BitNetLoopedLM(
        vocab_size=1024,
        dim=256,
        hidden=768,
        n_heads=4,
        n_kv_heads=2,
        n_loops=args.loops,
        max_seq=args.seq,
    ).to(device)

    n_shared = sum(p.numel() for n, p in model.named_parameters() if "_proj." in n)
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"BitNetLoopedLM: shared_ternary={n_shared:,} (eff {n_shared*args.loops:,} over {args.loops} loops), "
        f"total_unique={n_tot:,}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = 100
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def eval_val(iters=20):
        model.eval()
        tot = 0.0
        for _ in range(iters):
            xb, yb = get_batch(val_t, args.batch, args.seq)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss = model(xb, yb)
            tot += float(loss.item())
        model.train()
        return tot / iters

    best_val = 1e9
    best_sd = None
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        xb, yb = get_batch(train_t, args.batch, args.seq)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 200 == 0 or step == args.steps:
            vl = eval_val(20)
            elapsed = time.time() - t0
            tok_s = (step * args.batch * args.seq) / max(elapsed, 1e-6)
            print(
                f"step {step:4d}/{args.steps} | lr={lr:.2e} | train={loss.item():.4f} | "
                f"val={vl:.4f} | {elapsed:5.1f}s | {tok_s/1e3:.1f}k tok/s",
                flush=True,
            )
            if vl < best_val:
                best_val = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(f"Training done! Best val loss = {best_val:.4f}")
    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    torch.save(model.state_dict(), PT_OUT)

    # Generate sample English story
    prompt = "Once upon a time, "
    p_ids = encode_prompt_stok(TOK_OUT, prompt)
    out_ids = model.generate(p_ids, max_new=120, temp=0.7, top_p=0.9)
    sample = b"".join(tok_bytes[i] for i in out_ids).decode("utf-8", errors="replace")
    print("\n=== PyTorch Sample Output (temp=0.7, top_p=0.9) ===")
    print(sample)
    print("===================================================\n")

    print("Exporting V4 T4B1 binary...")
    export_t4b(model, T4B_OUT, scale_shift=6)


if __name__ == "__main__":
    main()
