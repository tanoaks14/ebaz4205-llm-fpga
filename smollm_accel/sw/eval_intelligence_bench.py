#!/usr/bin/env python3
"""
eval_intelligence_bench.py — Comprehensive 7-Dimension Intelligence & Quality Benchmark

Compares:
  A. Looped-Base 1.06M       (BitNet b1.58, 12 loops, 494 KiB V4 BRAM-resident)
  B. Looped-MG+LoRA 1.35M    (BitNet b1.58, Causal Multigrid V-Cycle + FiLM + Rank-4 LoRA)
  C. SmolLM2-135M Ref        (135M BF16 HuggingFace reference, 100x larger)

Dimensions:
  D1. Commonsense & Cause-Effect        (20 forced-choice pairs, chance=50%)
  D2. Grammar & Syntax (BLiMP-Lite)     (20 minimal pairs,       chance=50%)
  D3. In-Context Memory & Tracking      (16 4-way prompts,       chance=25%)
  D4. Logic, Counting & Negation        (16 forced-choice pairs, chance=50%)
  D5. Generative Fluency & Lexicon      (20 prompts x 100 tok,   temp=0.7)
  D6. Anti-Repetition & Diversity       (Distinct-2/3, 4-gram rep, greedy non-collapse)
  D7. Compression & Context Gain (BPB)  (40 held-out 512-byte passages, tokenizer-agnostic)
"""
import collections
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

SW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SW_DIR)
import train_loop_bitnet as tlb  # noqa: E402
import ablation_loop_tricks as alt  # noqa: E402

BASE_PT = os.path.join(tlb.BASE_DIR, "loop_tinystories_best.pt")
MG_PT = os.path.join(tlb.BASE_DIR, "loop_multigrid_best.pt")
KD_PT = os.path.join(tlb.BASE_DIR, "loop_mg_distill_best.pt")
KD_S2_PT = os.path.join(tlb.BASE_DIR, "loop_mg_distill_s2_best.pt")
KD_MAP_JSON = os.path.join(tlb.BASE_DIR, "loop_distill_v8192_map.json")
HF_DIR = os.path.join(tlb.BASE_DIR, "hf_cache")
OUT_JSON = os.path.join(tlb.BASE_DIR, "intelligence_report.json")

# -------------------------------------------------------------------------
# Curated Evaluation Suites (child-story friendly & general English)
# -------------------------------------------------------------------------
D1_COMMONSENSE = [
    ("It started to rain very hard, so Tom opened his", " umbrella to stay dry.", " umbrella to get wet."),
    ("Lily was very tired after running all day, so she went to", " bed to sleep.", " the park to jump."),
    ("The soup was too hot to eat, so Sam waited for it to", " cool down.", " burn faster."),
    ("Ben dropped his glass cup on the hard floor and it", " broke into pieces.", " flew into the sky."),
    ("The baby was crying because she was hungry, so Mom gave her", " some warm milk.", " a heavy rock."),
    ("Mia wanted to see in the dark room, so she turned on the", " bright light.", " loud water."),
    ("The dog saw a shiny ball roll away, so he ran fast to", " catch it.", " forget the sky."),
    ("Leo forgot his coat on the cold snowy morning, so he felt", " very cold.", " very dry."),
    ("Anna watered the little flower every day and soon it", " grew tall and bloomed.", " turned into a chair."),
    ("The bird flapped its wings and flew high up into the", " blue sky.", " deep soup."),
    ("Tom bumped his knee on a rock and started to", " cry loudly.", " sing happily."),
    ("Sarah brushed her teeth before going to sleep so they would stay", " clean and healthy.", " muddy and broken."),
    ("The kitten climbed high up the tall tree and could not", " get back down.", " eat the clouds."),
    ("Max shared his red toy car with his sister, and she felt", " very happy.", " very broken."),
    ("The ice cream sat in the hot sun for an hour, so it", " melted away.", " froze harder."),
    ("Jack studied the map carefully because he did not want to get", " lost.", " sleepy."),
    ("The wind blew very strongly and pushed the little boat across the", " lake.", " carpet."),
    ("Emma planted a seed in the soft dirt because she wanted a", " flower to grow.", " shoe to sing."),
    ("The box was very heavy, so two friends worked together to", " lift it.", " drink it."),
    ("After playing in the thick mud, the puppy needed a", " warm bath.", " paper hat."),
]

D2_GRAMMAR = [
    ("The little dog", " runs very fast in the yard.", " run very fast in the yard."),
    ("Two happy cats", " are sleeping on the soft rug.", " is sleeping on the soft rug."),
    ("Yesterday, Tim", " walked to the store with his dad.", " walk to the store with his dad."),
    ("She gave the shiny apple to", " him.", " he."),
    ("There is", " an orange on the kitchen table.", " a orange on the kitchen table."),
    ("The boys", " were playing with their new kite.", " was playing with their new kite."),
    ("Yesterday, Lucy", " saw a bright rainbow in the sky.", " seed a bright rainbow in the sky."),
    ("Mom bought three", " red apples at the market.", " red apple at the market."),
    ("My friend", " does not like scary bugs.", " do not like scary bugs."),
    ("The bird built", " its nest high in the oak tree.", " it's nest high in the oak tree."),
    ("Ben and Maya", " love to read funny books.", " loves to read funny books."),
    ("The little girl", " ate all of her warm dinner.", " eated all of her warm dinner."),
    ("He put the book on", " the table.", " table the."),
    ("I wanted to go outside, so I put on", " my shoes.", " me shoes."),
    ("The children", " ran quickly across the green field.", " runned quickly across the green field."),
    ("That is", " a big yellow bus.", " an big yellow bus."),
    ("Tom always", " brushes his teeth at night.", " brush his teeth at night."),
    ("We", " were very proud of our painting.", " was very proud of our painting."),
    ("The frog jumped", " into the cool pond.", " into pond the cool."),
    ("Sara has two", " mice in her small cage.", " mouses in her small cage."),
]

D3_MEMORY = [
    ("Lily has a red ball. Sam has a blue kite. Mia has a green hat. The color of Lily's ball is",
     [" red.", " blue.", " green.", " yellow."]),
    ("Tom got a pet puppy named Max. Sara got a pet kitten named Luna. The puppy's name is",
     [" Max.", " Luna.", " Bob.", " Mia."]),
    ("Ben hid his toy car under the bed. He put his book on the desk. The toy car is under the",
     [" bed.", " desk.", " chair.", " tree."]),
    ("Emma loves apples. Jack loves bananas. Leo loves grapes. The fruit Jack loves is",
     [" bananas.", " apples.", " grapes.", " pears."]),
    ("Anna walked to the sunny park. Mark went to the quiet library. Pete stayed in the kitchen. Mark is at the",
     [" library.", " park.", " kitchen.", " beach."]),
    ("The big dog had a yellow collar. The small cat had a purple bow. The dog's collar is",
     [" yellow.", " purple.", " black.", " white."]),
    ("Noah saw a frog in the pond. Ella saw a bird in the tree. Zoe saw a fish in the lake. Ella saw a",
     [" bird.", " frog.", " fish.", " bear."]),
    ("Dad wore a brown coat. Mom wore a pink scarf. Tim wore a gray cap. The thing Mom wore was",
     [" pink.", " brown.", " gray.", " green."]),
    ("A tiny mouse lived in the barn. A big horse lived in the field. A duck lived by the river. The mouse lived in the",
     [" barn.", " field.", " river.", " forest."]),
    ("Sam found a silver coin. Nia found a gold ring. Gus found a smooth stone. Nia found a",
     [" gold ring.", " silver coin.", " smooth stone.", " red leaf."]),
    ("The blue train went fast. The red truck went slow. The green bike stopped. The vehicle that went slow was the",
     [" red truck.", " blue train.", " green bike.", " yellow bus."]),
    ("Omar packed a sandwich for lunch. Ava packed soup. Kai packed rice. Ava's lunch was",
     [" soup.", " sandwich.", " rice.", " cake."]),
    ("The rabbit had long white ears. The bear had thick brown fur. The fox had a bright orange tail. The fox's tail was",
     [" orange.", " white.", " brown.", " black."]),
    ("On Monday it was sunny. On Tuesday it rained. On Wednesday it snowed. The day it rained was",
     [" Tuesday.", " Monday.", " Wednesday.", " Friday."]),
    ("Bella plays the piano. Ryan plays the drum. Owen plays the flute. The instrument Bella plays is the",
     [" piano.", " drum.", " flute.", " guitar."]),
    ("The key was inside the jar. The pen was inside the bag. The cup was inside the box. The key was in the",
     [" jar.", " bag.", " box.", " pocket."]),
]

D4_LOGIC = [
    ("Tom had two apples. His mom gave him one more apple. Now Tom has", " three apples.", " one apple."),
    ("There were four birds on the branch. One bird flew away. Now there are", " three birds.", " five birds."),
    ("The big box was empty, so there were", " no toys inside it.", " ten toys inside it."),
    ("The sun shines during the day, and the moon shines at", " night.", " noon."),
    ("An elephant is very big, but a tiny ant is very", " small.", " giant."),
    ("If a cup is full of water, it is not", " empty.", " wet."),
    ("First you put on your socks, and then you put on your", " shoes.", " pillows."),
    ("Leo ate the whole cookie, so now there is", " none left.", " more left."),
    ("Sara had one toy. She got another toy. Now she has", " two toys.", " zero toys."),
    ("Ice is very cold, and fire is very", " hot.", " freezing."),
    ("A snail moves very slowly, while a rabbit runs very", " fast.", " slowly."),
    ("Maya did not like the bitter medicine because it tasted", " bad.", " delicious."),
    ("Before you eat dirty fruit, you should", " wash it first.", " drop it first."),
    ("Ben closed the door, so now the door is", " shut.", " open."),
    ("Three cats sat on the mat. Two more cats joined them. Then there were", " five cats.", " one cat."),
    ("She wanted to keep the room quiet, so she spoke very", " softly.", " loudly."),
]

GEN_PROMPTS = [
    "Once upon a time,",
    "One sunny morning, a little boy named Sam",
    "In a quiet forest, a tiny rabbit found",
    "Lily loved to paint pictures of",
    "The puppy ran across the yard because",
    "Mom baked a warm cake and",
    "On top of the tall hill, there was",
    "Max looked inside the wooden box and saw",
    "When the rain stopped, the two friends",
    "A bright yellow bird landed on",
    "Before going to bed, Maya always",
    "The old farmer smiled when he saw",
    "Inside the blue boat, Tim found",
    "The sleepy kitten climbed onto",
    "One day, a brave little girl decided to",
    "At the park, Ben shared his",
    "The wind blew the red kite high",
    "A funny frog jumped out of",
    "Sara asked her dad why the",
    "Every night, the stars in the sky",
]

SHOWCASE_PROMPTS = [
    "Once upon a time,",
    "Lily wanted to surprise her mom, so she",
    "A tiny frog got lost in the garden and",
]


# -------------------------------------------------------------------------
# Model Wrappers with Unified Byte-Normalized Scoring & Generation
# -------------------------------------------------------------------------
class LoopedWrapper:
    def __init__(self, name, model, tok_path, device):
        self.name = name
        self.model = model
        self.tok_path = tok_path
        self.tok_bytes = tlb.load_stok_bytes(tok_path)
        self.device = device
        self.use_vcycle = getattr(model, "use_vcycle", False)
        self.max_seq = model.max_seq
        self.n_params = sum(p.numel() for p in model.parameters())

    def encode(self, text):
        return tlb.encode_prompt_stok(self.tok_path, text)

    def decode(self, ids):
        return b"".join(self.tok_bytes[i] for i in ids if 0 < i < len(self.tok_bytes)).decode("utf-8", errors="replace")

    @torch.no_grad()
    def _forward_logits(self, ids):
        if self.use_vcycle and (len(ids) % 2 == 1):
            ids_in = [0] + ids
            pad = 1
        else:
            ids_in = ids
            pad = 0
        x = torch.tensor([ids_in], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            out = self.model(x)
            lg = out[0] if isinstance(out, tuple) else out
        return lg[0, pad:].float()  # [len(ids), V]

    def score_continuation(self, ctx, cand, length_norm=True):
        ctx_ids = self.encode(ctx)
        full_ids = self.encode(ctx + cand)
        if len(full_ids) <= len(ctx_ids):
            return -10.0
        # Keep within max_seq
        if len(full_ids) > self.max_seq:
            drop = len(full_ids) - self.max_seq
            ctx_ids = ctx_ids[drop:]
            full_ids = full_ids[drop:]
        lg = self._forward_logits(full_ids)
        logp = F.log_softmax(lg, dim=-1)
        start = len(ctx_ids) if full_ids[: len(ctx_ids)] == ctx_ids else max(1, len(ctx_ids) - 1)
        total = 0.0
        for pos in range(start, len(full_ids)):
            total += float(logp[pos - 1, full_ids[pos]].item())
        return total / max(1, len(cand.encode("utf-8"))) if length_norm else total

    def passage_bpb(self, text):
        raw_bytes = len(text.encode("utf-8"))
        ids = self.encode(text)[: self.max_seq]
        if len(ids) < 12:
            return None
        # Exact byte count covered by sliced tokens
        cov_bytes = len(b"".join(self.tok_bytes[i] for i in ids[1:]))
        if cov_bytes <= 0:
            return None
        lg = self._forward_logits(ids)
        logp = F.log_softmax(lg[:-1], dim=-1)
        tgt = torch.tensor(ids[1:], dtype=torch.long, device=self.device)
        nll = -logp.gather(1, tgt.unsqueeze(1)).squeeze(1)  # [T-1]
        T = nll.shape[0]
        bpb_all = float(nll.sum().item()) / (cov_bytes * math.log(2.0))
        t1 = max(1, T // 3)
        b_early = len(b"".join(self.tok_bytes[i] for i in ids[1 : 1 + t1]))
        b_late = len(b"".join(self.tok_bytes[i] for i in ids[1 + (T - t1) : 1 + T]))
        bpb_early = float(nll[:t1].sum().item()) / (max(1, b_early) * math.log(2.0))
        bpb_late = float(nll[T - t1 :].sum().item()) / (max(1, b_late) * math.log(2.0))
        _ = raw_bytes
        return bpb_all, bpb_early, bpb_late

    @torch.no_grad()
    def generate(self, prompt, max_new=100, temp=0.7, top_p=0.9, seed=42):
        torch.manual_seed(seed)
        p_ids = self.encode(prompt)
        ids = list(p_ids)
        stopped_eos = False
        for _ in range(max_new):
            seq = ids[-self.max_seq :]
            lg = self._forward_logits(seq)[-1]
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
                stopped_eos = True
                break
            ids.append(nxt)
        return self.decode(ids[len(p_ids) :]), stopped_eos


class PrunedSmolWrapper:
    """Wrapper for distilled Looped student using pruned SmolLM2 tokenizer (V=8,192)."""

    def __init__(self, name, model, hf_tok_path, map_json_path, device):
        self.name = name
        self.model = model
        self.device = device
        self.use_vcycle = getattr(model, "use_vcycle", False)
        self.max_seq = model.max_seq
        self.n_params = sum(p.numel() for p in model.parameters())
        self.tok = PreTrainedTokenizerFast(tokenizer_file=hf_tok_path)
        with open(map_json_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        self.s2t = m["student_to_teacher"]
        self.t2s = {int(tid): sid for sid, tid in enumerate(self.s2t)}
        self.ascii_char_to_sid = m["ascii_char_to_sid"]

    def encode(self, text):
        t_ids = self.tok.encode(text, add_special_tokens=False)
        out = []
        for tid in t_ids:
            sid = self.t2s.get(tid)
            if sid is not None:
                out.append(sid)
            else:
                piece = self.tok.decode([tid])
                for ch in piece:
                    out.append(self.ascii_char_to_sid.get(ch, self.ascii_char_to_sid.get(" ", 0)))
        return out

    def decode(self, ids):
        t_ids = [self.s2t[i] for i in ids if 0 < i < len(self.s2t)]
        return self.tok.decode(t_ids, skip_special_tokens=True)

    @torch.no_grad()
    def _forward_logits(self, ids):
        if self.use_vcycle and (len(ids) % 2 == 1):
            ids_in = [0] + ids
            pad = 1
        else:
            ids_in = ids
            pad = 0
        x = torch.tensor([ids_in], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            out = self.model(x)
            lg = out[0] if isinstance(out, tuple) else out
        return lg[0, pad:].float()

    def score_continuation(self, ctx, cand, length_norm=True):
        ctx_ids = self.encode(ctx)
        full_ids = self.encode(ctx + cand)
        if len(full_ids) <= len(ctx_ids):
            return -10.0
        if len(full_ids) > self.max_seq:
            drop = len(full_ids) - self.max_seq
            ctx_ids = ctx_ids[drop:]
            full_ids = full_ids[drop:]
        lg = self._forward_logits(full_ids)
        logp = F.log_softmax(lg, dim=-1)
        start = len(ctx_ids) if full_ids[: len(ctx_ids)] == ctx_ids else max(1, len(ctx_ids) - 1)
        total = 0.0
        for pos in range(start, len(full_ids)):
            total += float(logp[pos - 1, full_ids[pos]].item())
        return total / max(1, len(cand.encode("utf-8"))) if length_norm else total

    def passage_bpb(self, text):
        ids = self.encode(text)[: self.max_seq]
        if len(ids) < 12:
            return None
        cov_bytes = len(self.decode(ids[1:]).encode("utf-8"))
        if cov_bytes <= 0:
            return None
        lg = self._forward_logits(ids)
        logp = F.log_softmax(lg[:-1], dim=-1)
        tgt = torch.tensor(ids[1:], dtype=torch.long, device=self.device)
        nll = -logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        T = nll.shape[0]
        bpb_all = float(nll.sum().item()) / (cov_bytes * math.log(2.0))
        t1 = max(1, T // 3)
        b_early = max(1, len(self.decode(ids[1 : 1 + t1]).encode("utf-8")))
        b_late = max(1, len(self.decode(ids[1 + (T - t1) : 1 + T]).encode("utf-8")))
        bpb_early = float(nll[:t1].sum().item()) / (b_early * math.log(2.0))
        bpb_late = float(nll[T - t1 :].sum().item()) / (b_late * math.log(2.0))
        return bpb_all, bpb_early, bpb_late

    @torch.no_grad()
    def generate(self, prompt, max_new=100, temp=0.7, top_p=0.9, seed=42):
        torch.manual_seed(seed)
        p_ids = self.encode(prompt)
        ids = list(p_ids)
        stopped_eos = False
        for _ in range(max_new):
            seq = ids[-self.max_seq :]
            lg = self._forward_logits(seq)[-1]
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
                stopped_eos = True
                break
            ids.append(nxt)
        return self.decode(ids[len(p_ids) :]), stopped_eos


class HFWrapper:
    def __init__(self, name, model_dir, device):
        self.name = name
        self.device = device
        self.tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(model_dir, "tokenizer.json"))
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, local_files_only=True
        ).to(device)
        self.model.eval()
        self.eos_id = 0
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    @torch.no_grad()
    def score_continuation(self, ctx, cand, length_norm=True):
        ctx_ids = self.encode(ctx)
        full_ids = self.encode(ctx + cand)
        if len(full_ids) <= len(ctx_ids):
            return -10.0
        x = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        lg = self.model(x).logits[0].float()
        logp = F.log_softmax(lg, dim=-1)
        start = len(ctx_ids) if full_ids[: len(ctx_ids)] == ctx_ids else max(1, len(ctx_ids) - 1)
        total = 0.0
        for pos in range(start, len(full_ids)):
            total += float(logp[pos - 1, full_ids[pos]].item())
        return total / max(1, len(cand.encode("utf-8"))) if length_norm else total

    @torch.no_grad()
    def passage_bpb(self, text):
        ids = self.encode(text)[:256]
        if len(ids) < 12:
            return None
        cov_bytes = len(self.tok.decode(ids[1:]).encode("utf-8"))
        if cov_bytes <= 0:
            return None
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        lg = self.model(x).logits[0, :-1].float()
        logp = F.log_softmax(lg, dim=-1)
        tgt = torch.tensor(ids[1:], dtype=torch.long, device=self.device)
        nll = -logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        T = nll.shape[0]
        bpb_all = float(nll.sum().item()) / (cov_bytes * math.log(2.0))
        t1 = max(1, T // 3)
        b_early = max(1, len(self.tok.decode(ids[1 : 1 + t1]).encode("utf-8")))
        b_late = max(1, len(self.tok.decode(ids[1 + (T - t1) : 1 + T]).encode("utf-8")))
        bpb_early = float(nll[:t1].sum().item()) / (b_early * math.log(2.0))
        bpb_late = float(nll[T - t1 :].sum().item()) / (b_late * math.log(2.0))
        return bpb_all, bpb_early, bpb_late

    @torch.no_grad()
    def generate(self, prompt, max_new=100, temp=0.7, top_p=0.9, seed=42):
        torch.manual_seed(seed)
        p_ids = self.encode(prompt)
        x = torch.tensor([p_ids], dtype=torch.long, device=self.device)
        stopped_eos = False
        gen_ids = []
        past = None
        for _ in range(max_new):
            out = self.model(input_ids=x, past_key_values=past, use_cache=True)
            past = out.past_key_values
            lg = out.logits[0, -1].float()
            if temp <= 0.0:
                nxt = int(torch.argmax(lg).item())
            else:
                probs = F.softmax(lg / temp, dim=-1)
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                sp[cum - sp > top_p] = 0.0
                sp /= sp.sum()
                nxt = int(si[torch.multinomial(sp, 1)].item())
            if nxt in (0, 2):
                stopped_eos = True
                break
            gen_ids.append(nxt)
            x = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
        return self.decode(gen_ids), stopped_eos


# -------------------------------------------------------------------------
# Metrics Helpers
# -------------------------------------------------------------------------
def build_english_vocab(txt_path, min_freq=5):
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().lower()
    cnt = collections.Counter(re.findall(r"[a-z]+", text))
    return {w for w, c in cnt.items() if c >= min_freq}


def text_word_metrics(texts, eng_vocab):
    total_words, real_words = 0, 0
    all_bi, all_tri = [], []
    all_4g, rep_4g = 0, 0
    clean_end = 0
    for txt in texts:
        s = txt.strip()
        if s and (s[-1] in ".!?" or (s[-1] == '"' and len(s) >= 2 and s[-2] in ".!?")):
            clean_end += 1
        words = re.findall(r"[a-zA-Z']+", s.lower())
        for w in words:
            cw = w.strip("'")
            if not cw:
                continue
            total_words += 1
            if cw in eng_vocab or (len(cw) > 2 and cw.split("'")[0] in eng_vocab):
                real_words += 1
        if len(words) >= 2:
            all_bi.extend(zip(words, words[1:]))
        if len(words) >= 3:
            all_tri.extend(zip(words, words[1:], words[2:]))
        if len(words) >= 4:
            seen = set()
            for g in zip(words, words[1:], words[2:], words[3:]):
                all_4g += 1
                if g in seen:
                    rep_4g += 1
                else:
                    seen.add(g)
    return {
        "real_word_pct": 100.0 * real_words / max(1, total_words),
        "clean_end_pct": 100.0 * clean_end / max(1, len(texts)),
        "distinct_2_pct": 100.0 * len(set(all_bi)) / max(1, len(all_bi)),
        "distinct_3_pct": 100.0 * len(set(all_tri)) / max(1, len(all_tri)),
        "rep_4g_pct": 100.0 * rep_4g / max(1, all_4g),
    }


def single_rep4_pct(txt):
    words = re.findall(r"[a-zA-Z']+", txt.lower())
    if len(words) < 4:
        return 0.0
    seen, tot, rep = set(), 0, 0
    for g in zip(words, words[1:], words[2:], words[3:]):
        tot += 1
        if g in seen:
            rep += 1
        else:
            seen.add(g)
    return 100.0 * rep / max(1, tot)


def evaluate_model(wrapper, eng_vocab, passages):
    t0 = time.time()
    res = {"name": wrapper.name, "params": wrapper.n_params}

    # D1: Commonsense
    d1_ok, d1_m = 0, []
    for ctx, good, bad in D1_COMMONSENSE:
        sg = wrapper.score_continuation(ctx, good)
        sb = wrapper.score_continuation(ctx, bad)
        d1_ok += int(sg > sb)
        d1_m.append(sg - sb)
    res["d1_acc"] = 100.0 * d1_ok / len(D1_COMMONSENSE)
    res["d1_margin"] = sum(d1_m) / len(d1_m)

    # D2: Grammar
    d2_ok, d2_m = 0, []
    for ctx, good, bad in D2_GRAMMAR:
        sg = wrapper.score_continuation(ctx, good)
        sb = wrapper.score_continuation(ctx, bad)
        d2_ok += int(sg > sb)
        d2_m.append(sg - sb)
    res["d2_acc"] = 100.0 * d2_ok / len(D2_GRAMMAR)
    res["d2_margin"] = sum(d2_m) / len(d2_m)

    # D3: In-Context Memory (4-way, chance=25%, raw log-prob to avoid short-word bias)
    d3_ok = 0
    for ctx, opts in D3_MEMORY:
        scores = [wrapper.score_continuation(ctx, o, length_norm=False) for o in opts]
        if scores[0] == max(scores):
            d3_ok += 1
    res["d3_acc"] = 100.0 * d3_ok / len(D3_MEMORY)

    # D4: Basic Logic, Counting & Negation
    d4_ok, d4_m = 0, []
    for ctx, good, bad in D4_LOGIC:
        sg = wrapper.score_continuation(ctx, good)
        sb = wrapper.score_continuation(ctx, bad)
        d4_ok += int(sg > sb)
        d4_m.append(sg - sb)
    res["d4_acc"] = 100.0 * d4_ok / len(D4_LOGIC)
    res["d4_margin"] = sum(d4_m) / len(d4_m)

    # D5 & D6: Generative Fluency, Lexicon & Diversity (20 prompts x 100 tok, temp=0.7)
    sampled, eos_cnt = [], 0
    for i, pr in enumerate(GEN_PROMPTS):
        txt, stopped = wrapper.generate(pr, max_new=100, temp=0.7, top_p=0.9, seed=42 + i)
        sampled.append(txt)
        eos_cnt += int(stopped)
    wm = text_word_metrics(sampled, eng_vocab)
    res.update(wm)
    res["eos_stop_pct"] = 100.0 * eos_cnt / len(GEN_PROMPTS)

    # Greedy non-collapse (10 prompts x 80 tok, temp=0)
    non_col = 0
    for pr in GEN_PROMPTS[:10]:
        txt, _ = wrapper.generate(pr, max_new=80, temp=0.0, seed=0)
        if single_rep4_pct(txt) < 20.0:
            non_col += 1
    res["greedy_non_collapse_pct"] = 100.0 * non_col / 10.0

    # D7: Bits Per Byte (held-out validation passages)
    bpbs, earlys, lates = [], [], []
    for p in passages:
        out = wrapper.passage_bpb(p)
        if out is not None:
            bpbs.append(out[0])
            earlys.append(out[1])
            lates.append(out[2])
    res["bpb"] = sum(bpbs) / len(bpbs)
    res["bpb_early"] = sum(earlys) / len(earlys)
    res["bpb_late"] = sum(lates) / len(lates)
    res["context_gain_bpb"] = res["bpb_early"] - res["bpb_late"]

    # Composite Intelligence Score (0-100)
    def ca(acc, chance):
        return max(0.0, min(1.0, (acc - chance) / (100.0 - chance))) * 100.0

    disc_score = 0.25 * (ca(res["d1_acc"], 50.0) + ca(res["d2_acc"], 50.0) + ca(res["d3_acc"], 25.0) + ca(res["d4_acc"], 50.0))
    gen_score = 0.40 * res["real_word_pct"] + 0.30 * min(100.0, res["distinct_2_pct"] * 1.4) + 0.30 * res["greedy_non_collapse_pct"]
    comp_score = max(0.0, min(100.0, (4.0 - res["bpb"]) / (4.0 - 0.8) * 100.0))
    res["composite_score"] = 0.45 * disc_score + 0.30 * gen_score + 0.25 * comp_score
    res["subscores"] = {
        "discriminative": disc_score,
        "generative": gen_score,
        "compression": comp_score,
    }

    # Showcase stories
    showcase = {}
    for pr in SHOWCASE_PROMPTS:
        txt, _ = wrapper.generate(pr, max_new=110, temp=0.7, top_p=0.9, seed=7)
        showcase[pr] = pr + txt
    res["showcase"] = showcase
    res["eval_s"] = time.time() - t0
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Intelligence Benchmark Device: {device}")
    eng_vocab = build_english_vocab(tlb.DATA_TXT, min_freq=5)
    print(f"Reference English lexicon size: {len(eng_vocab):,} words")

    # 40 fixed held-out passages from last 5% of tinystories_valid.txt
    with open(tlb.DATA_TXT, "r", encoding="utf-8", errors="ignore") as f:
        full_txt = f.read()
    val_slice = full_txt[int(len(full_txt) * 0.95) :]
    docs = [d.strip() for d in val_slice.split("<|endoftext|>") if len(d.strip()) >= 520]
    passages = [d[:512] for d in docs[:40]]
    print(f"Held-out compression passages: {len(passages)} x 512 bytes")

    # Load all 3 models
    m_base = tlb.BitNetLoopedLM(
        vocab_size=1024, dim=256, hidden=768, n_heads=4, n_kv_heads=2, n_loops=12, max_seq=256
    ).to(device)
    m_base.load_state_dict(torch.load(BASE_PT, map_location=device))
    m_base.eval()

    m_mg = alt.FlexBitNetLoopedLM(
        variant="multigrid_film_lora", vocab_size=1024, dim=256, hidden=768,
        n_heads=4, n_kv_heads=2, n_loops=12, max_seq=256
    ).to(device)
    m_mg.load_state_dict(torch.load(MG_PT, map_location=device))
    m_mg.eval()

    wrappers = [
        LoopedWrapper("Looped-Base 1.06M", m_base, tlb.TOK_OUT, device),
        LoopedWrapper("Looped-MG+LoRA 1.35M", m_mg, tlb.TOK_OUT, device),
    ]
    if os.path.exists(KD_PT) and os.path.exists(KD_MAP_JSON):
        with open(KD_MAP_JSON, "r", encoding="utf-8") as f:
            kd_vs = int(json.load(f)["vocab_size"])
        m_kd = alt.FlexBitNetLoopedLM(
            variant="multigrid_film_lora", vocab_size=kd_vs, dim=256, hidden=768,
            n_heads=4, n_kv_heads=2, n_loops=12, max_seq=256
        ).to(device)
        m_kd.load_state_dict(torch.load(KD_PT, map_location=device))
        m_kd.eval()
        wrappers.append(
            PrunedSmolWrapper(
                f"Looped-MG+KD {sum(p.numel() for p in m_kd.parameters())/1e6:.2f}M",
                m_kd,
                os.path.join(HF_DIR, "tokenizer.json"),
                KD_MAP_JSON,
                device,
            )
        )
    if os.path.exists(KD_S2_PT) and os.path.exists(KD_MAP_JSON):
        with open(KD_MAP_JSON, "r", encoding="utf-8") as f:
            kd_vs = int(json.load(f)["vocab_size"])
        m_s2 = alt.FlexBitNetLoopedLM(
            variant="multigrid_film_lora", vocab_size=kd_vs, dim=256, hidden=768,
            n_heads=4, n_kv_heads=2, n_loops=12, max_seq=256
        ).to(device)
        m_s2.load_state_dict(torch.load(KD_S2_PT, map_location=device))
        m_s2.eval()
        wrappers.append(
            PrunedSmolWrapper(
                f"Looped-MG+KD-S2 {sum(p.numel() for p in m_s2.parameters())/1e6:.2f}M",
                m_s2,
                os.path.join(HF_DIR, "tokenizer.json"),
                KD_MAP_JSON,
                device,
            )
        )
    wrappers.append(HFWrapper("SmolLM2-135M Ref", HF_DIR, device))

    results = []
    for w in wrappers:
        print(f"\nEvaluating {w.name} ({w.n_params:,} params)...", flush=True)
        r = evaluate_model(w, eng_vocab, passages)
        results.append(r)
        print(
            f"  Done in {r['eval_s']:.1f}s | Composite={r['composite_score']:.1f}/100 | "
            f"D1={r['d1_acc']:.0f}% D2={r['d2_acc']:.0f}% D3={r['d3_acc']:.0f}% D4={r['d4_acc']:.0f}% | "
            f"BPB={r['bpb']:.3f}",
            flush=True,
        )

    print("\n" + "=" * 86)
    print("              7-DIMENSION INTELLIGENCE & OUTPUT QUALITY SCORECARD")
    print("=" * 86)
    hdr = f"{'Metric':<34}" + "".join(f"{r['name']:>17}" for r in results)
    print(hdr)
    print("-" * 86)
    rows = [
        ("Unique Parameters", lambda r: f"{r['params']/1e6:.2f}M"),
        ("D1 Commonsense (chance 50%)", lambda r: f"{r['d1_acc']:.1f}%"),
        ("D2 Grammar BLiMP (chance 50%)", lambda r: f"{r['d2_acc']:.1f}%"),
        ("D3 In-Context Memory (ch. 25%)", lambda r: f"{r['d3_acc']:.1f}%"),
        ("D4 Logic/Count/Neg (chance 50%)", lambda r: f"{r['d4_acc']:.1f}%"),
        ("D5 Real English Words", lambda r: f"{r['real_word_pct']:.1f}%"),
        ("D5 Clean Sentence Ending", lambda r: f"{r['clean_end_pct']:.1f}%"),
        ("D5 Natural EOS Stop", lambda r: f"{r['eos_stop_pct']:.1f}%"),
        ("D6 Distinct-2 Diversity", lambda r: f"{r['distinct_2_pct']:.1f}%"),
        ("D6 Distinct-3 Diversity", lambda r: f"{r['distinct_3_pct']:.1f}%"),
        ("D6 4-gram Repetition (lower=bet)", lambda r: f"{r['rep_4g_pct']:.1f}%"),
        ("D6 Greedy Non-Collapse", lambda r: f"{r['greedy_non_collapse_pct']:.1f}%"),
        ("D7 Overall BPB (lower=better)", lambda r: f"{r['bpb']:.3f}"),
        ("D7 Early -> Late BPB", lambda r: f"{r['bpb_early']:.2f}->{r['bpb_late']:.2f}"),
        ("D7 Context Gain (E-L, >0=good)", lambda r: f"{r['context_gain_bpb']:+.3f}"),
        ("--- Sub: Discriminative (45%)", lambda r: f"{r['subscores']['discriminative']:.1f}"),
        ("--- Sub: Generative (30%)", lambda r: f"{r['subscores']['generative']:.1f}"),
        ("--- Sub: Compression (25%)", lambda r: f"{r['subscores']['compression']:.1f}"),
        ("COMPOSITE INTELLIGENCE (0-100)", lambda r: f"{r['composite_score']:.1f}"),
    ]
    for label, fn in rows:
        print(f"{label:<34}" + "".join(f"{fn(r):>17}" for r in results))
    print("=" * 86)

    print("\n================ SIDE-BY-SIDE STORY SHOWCASE ================")
    for pr in SHOWCASE_PROMPTS:
        print(f"\n>>> PROMPT: {pr!r}")
        for r in results:
            print(f"  [{r['name']}]: {r['showcase'][pr].strip()}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2)
    print(f"\nSaved full intelligence report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
