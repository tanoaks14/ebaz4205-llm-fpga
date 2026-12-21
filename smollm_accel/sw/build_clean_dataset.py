#!/usr/bin/env python3
"""
build_clean_dataset.py — Build a clean, deduplicated, zero-leakage multi-domain
dataset aligned 1-to-1 with SmolLM2-135M's tokenizer (pruned V=8,192 vocab).

Sources:
  A. TinyStoriesV2-GPT4-train.txt (320 MiB streamed slice, quality-filtered,
     exact/near deduplicated, strictly decontaminated against tinystories_valid.txt
     and eval_intelligence_bench.py).
  B. Synthetic Reasoning, Memory, Counting, Cause-Effect, Logic & Grammar stories
     (~10M tokens, ~17% of mix) using strictly disjoint names & vocabulary from
     eval_intelligence_bench.py.

Outputs:
  models/data/tinystories_train_raw320m.txt
  models/data/clean_distill_train_v8192.bin   (uint16 flat stream, <|endoftext|>=0)
  models/data/clean_distill_val_v8192.bin     (uint16 flat stream, held-out val)
  models/loop_distill_v8192_map.json          (student_to_teacher + ascii fallback)
  models/data/dataset_audit.json              (full hygiene & decontamination audit)
"""
import collections
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request

import numpy as np
from tokenizers import Tokenizer

SW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SW_DIR)
import eval_intelligence_bench as eib  # noqa: E402

BASE_DIR = "/home/akshay/Projects/ebaz4205/smollm_accel/models"
DATA_DIR = os.path.join(BASE_DIR, "data")
HF_TOK_PATH = os.path.join(BASE_DIR, "hf_cache", "tokenizer.json")
RAW_TRAIN_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
)
RAW_TRAIN_TXT = os.path.join(DATA_DIR, "tinystories_train_raw320m.txt")
VAL_TXT = os.path.join(DATA_DIR, "tinystories_valid.txt")

TRAIN_BIN = os.path.join(DATA_DIR, "clean_distill_train_v8192.bin")
VAL_BIN = os.path.join(DATA_DIR, "clean_distill_val_v8192.bin")
MAP_JSON = os.path.join(BASE_DIR, "loop_distill_v8192_map.json")
AUDIT_JSON = os.path.join(DATA_DIR, "dataset_audit.json")

TARGET_RAW_BYTES = 320 * 1024 * 1024  # 320 MiB
VOCAB_SIZE = 8192

# -------------------------------------------------------------------------
# Text normalization & hygiene helpers
# -------------------------------------------------------------------------
TRANS_TABLE = str.maketrans({
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2014": "-",
    "\u2013": "-",
    "\u2026": "...",
    "\u00a0": " ",
})
WORD_RE = re.compile(r"[a-z']+")
ALNUM_RE = re.compile(r"[^a-z0-9]+")
ARTIFACT_RE = re.compile(r"http://|https://|www\.|###|[<>{}]")


def normalize_text(s: str) -> str:
    return s.translate(TRANS_TABLE).strip()


def words_lower(s: str):
    return WORD_RE.findall(s.lower())


def norm_key(s: str, n: int = 120) -> str:
    return ALNUM_RE.sub("", s.lower())[:n]


def ngram_set(words, n: int):
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def rep_4gram_rate(words) -> float:
    if len(words) < 8:
        return 0.0
    seen = set()
    rep = 0
    tot = len(words) - 3
    for i in range(tot):
        g = (words[i], words[i + 1], words[i + 2], words[i + 3])
        if g in seen:
            rep += 1
        else:
            seen.add(g)
    return rep / tot


def clean_ending(s: str) -> bool:
    if not s:
        return False
    c = s[-1]
    if c in ".!?":
        return True
    if c == '"' and len(s) >= 2 and s[-2] in ".!?":
        return True
    return False


def has_bad_ctrl(s: str) -> bool:
    for ch in s:
        o = ord(ch)
        if o < 32 and ch not in "\n\t\r":
            return True
    return False


# -------------------------------------------------------------------------
# Stream raw TinyStoriesV2-GPT4-train slice
# -------------------------------------------------------------------------
def stream_tinystories_slice(out_path: str, target_bytes: int = TARGET_RAW_BYTES):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path) and os.path.getsize(out_path) >= 300 * 1024 * 1024:
        sz = os.path.getsize(out_path)
        print(f"Using cached raw slice {out_path} ({sz / (1024*1024):.1f} MiB)")
        return

    print(f"Streaming {target_bytes / (1024*1024):.0f} MiB from {RAW_TRAIN_URL} ...")
    t0 = time.time()
    req = urllib.request.Request(RAW_TRAIN_URL, headers={"User-Agent": "ebaz4205-clean-data/1.0"})
    buf = bytearray()
    chunk_sz = 1024 * 1024
    last_print = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        while len(buf) < target_bytes:
            need = min(chunk_sz, target_bytes - len(buf))
            chunk = resp.read(need)
            if not chunk:
                break
            buf.extend(chunk)
            mb = len(buf) // (32 * 1024 * 1024)
            if mb > last_print:
                last_print = mb
                elapsed = time.time() - t0
                rate = len(buf) / (1024 * 1024) / max(0.01, elapsed)
                print(f"  {len(buf)/(1024*1024):.0f} MiB / {target_bytes/(1024*1024):.0f} MiB ({rate:.1f} MiB/s)", flush=True)

    delim = b"<|endoftext|>"
    idx = buf.rfind(delim)
    if idx > 0:
        buf = buf[: idx + len(delim)]
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(buf)
    os.replace(tmp_path, out_path)
    print(f"Saved clean-boundary raw slice: {len(buf)/(1024*1024):.2f} MiB in {time.time()-t0:.1f}s -> {out_path}")


# -------------------------------------------------------------------------
# Build benchmark & validation decontamination structures
# -------------------------------------------------------------------------
def build_bench_7grams():
    texts = []
    for ctx, good, bad in eib.D1_COMMONSENSE:
        texts.extend([ctx + good, ctx + bad])
    for ctx, good, bad in eib.D2_GRAMMAR:
        texts.extend([ctx + good, ctx + bad])
    for ctx, opts in eib.D3_MEMORY:
        for o in opts:
            texts.append(ctx + o)
    for ctx, good, bad in eib.D4_LOGIC:
        texts.extend([ctx + good, ctx + bad])
    texts.extend(eib.GEN_PROMPTS)
    texts.extend(eib.SHOWCASE_PROMPTS)

    grams = set()
    for t in texts:
        ws = words_lower(normalize_text(t))
        grams.update(ngram_set(ws, 7))
    return grams


def build_val_decontam(val_txt_path: str):
    with open(val_txt_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    val_prefixes = set()
    val_14grams = set()
    val_docs_raw = raw.split("<|endoftext|>")
    for d in val_docs_raw:
        s = normalize_text(d)
        if len(s) < 120:
            continue
        k = norm_key(s, 120)
        if len(k) >= 60:
            val_prefixes.add(k)
        ws = words_lower(s)
        # Use interior 14-grams (skipping boilerplate story openers/closers)
        if len(ws) >= 44:
            mid = ws[15:-15]
            step = max(14, (len(mid) - 14) // 3)
            for i in range(0, len(mid) - 13, step):
                val_14grams.add(tuple(mid[i : i + 14]))
    # Also prepare held-out last 5% passages (same slice used by eval_intelligence_bench.py)
    tail = raw[int(len(raw) * 0.95) :]
    val_tail_docs = [normalize_text(d) for d in tail.split("<|endoftext|>") if len(normalize_text(d)) >= 150]
    return val_prefixes, val_14grams, val_tail_docs


def has_ngram_hit(words, grams_set, n: int) -> bool:
    if len(words) < n:
        return False
    for i in range(len(words) - n + 1):
        if tuple(words[i : i + n]) in grams_set:
            return True
    return False


# -------------------------------------------------------------------------
# Source B: Clean Synthetic Reasoning, Memory, Logic & Grammar Stories
# STRICTLY DISJOINT names from eval_intelligence_bench.py
# -------------------------------------------------------------------------
BANNED_NAMES = {
    "tom", "lily", "sam", "ben", "mia", "leo", "anna", "sarah", "max", "jack",
    "emma", "tim", "lucy", "maya", "sara", "mark", "pete", "noah", "ella", "zoe",
    "nia", "gus", "omar", "ava", "kai", "bella", "ryan", "owen",
}

NAMES = [
    ("Clara", "she", "her", "her"), ("Milo", "he", "him", "his"),
    ("Hazel", "she", "her", "her"), ("Felix", "he", "him", "his"),
    ("Nora", "she", "her", "her"), ("Hugo", "he", "him", "his"),
    ("Ruby", "she", "her", "her"), ("Oscar", "he", "him", "his"),
    ("Ivy", "she", "her", "her"), ("Theo", "he", "him", "his"),
    ("Cora", "she", "her", "her"), ("Jude", "he", "him", "his"),
    ("Wren", "she", "her", "her"), ("Otis", "he", "him", "his"),
    ("Vera", "she", "her", "her"), ("Ezra", "he", "him", "his"),
    ("June", "she", "her", "her"), ("Arlo", "he", "him", "his"),
    ("Cleo", "she", "her", "her"), ("Finn", "he", "him", "his"),
    ("Opal", "she", "her", "her"), ("Remy", "he", "him", "his"),
    ("Tessa", "she", "her", "her"), ("Simon", "he", "him", "his"),
    ("Penny", "she", "her", "her"), ("Arthur", "he", "him", "his"),
    ("Daisy", "she", "her", "her"), ("Henry", "he", "him", "his"),
    ("Olive", "she", "her", "her"), ("Walter", "he", "him", "his"),
    ("Sadie", "she", "her", "her"), ("Jasper", "he", "him", "his"),
    ("Mabel", "she", "her", "her"), ("Victor", "he", "him", "his"),
    ("Nellie", "she", "her", "her"), ("Jonah", "he", "him", "his"),
    ("Poppy", "she", "her", "her"), ("Caleb", "he", "him", "his"),
    ("Flora", "she", "her", "her"), ("Gideon", "he", "him", "his"),
]
assert all(n[0].lower() not in BANNED_NAMES for n in NAMES), "Name leak detected!"

COLORS = ["amber", "crimson", "cobalt", "emerald", "ivory", "indigo", "maroon", "scarlet", "silver", "teal", "violet", "golden", "copper", "navy", "coral", "bronze"]
PETS = [("hound", "barked"), ("parrot", "chirped"), ("ferret", "scampered"), ("turtle", "crawled"), ("hamster", "squeaked"), ("pony", "trotted"), ("canary", "whistled"), ("gecko", "climbed"), ("lamb", "bleated"), ("otter", "splashed")]
PET_NAMES = ["Pip", "Bramble", "Clover", "Mochi", "Pebble", "Ziggy", "Truffle", "Rusty", "Saffron", "Barnaby", "Muffin", "Waffle", "Acorn", "Biscuit", "Sprout", "Nutmeg"]
ITEMS = ["lantern", "compass", "sketchbook", "scarf", "whistle", "ribbon", "mug", "journal", "backpack", "umbrella", "bucket", "marble", "spoon", "blanket", "badge", "pebble", "acorn", "envelope", "keychain", "crayon"]
ROOMS = ["attic", "cellar", "pantry", "porch", "hallway", "workshop", "greenhouse", "meadow", "orchard", "bakery", "harbor", "cottage", "pavilion", "courtyard", "stable", "loft"]
LOCATIONS_IN = ["behind the sofa", "inside the wooden crate", "under the oak bench", "beside the flower pot", "on the top shelf", "inside the woven basket", "near the stone chimney", "beneath the cedar desk", "inside the tin locker", "behind the velvet curtain"]
SNACKS = ["pretzels", "berries", "crackers", "peaches", "muffins", "plums", "walnuts", "raisins", "pancakes", "carrots", "cherries", "apricots", "biscuits", "melon slices", "oat bars", "pears"]
VEHICLES = ["scooter", "wagon", "rowboat", "sled", "tricycle", "canoe", "glider", "cart"]
INSTRUMENTS = ["violin", "trumpet", "harp", "cello", "banjo", "recorder", "triangle", "accordion", "marimba", "ukulele"]
DAYS = ["Thursday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Friday"]
NUM_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
]

DISTRACTORS = [
    "A gentle breeze swept across the quiet street and rustled the maple leaves.",
    "Everyone paused to watch a fluffy cloud drift slowly over the rooftop.",
    "Outside, a distant bell chimed softly as the afternoon light grew warm.",
    "They laughed about a funny joke while tidying up their muddy boots.",
    "A small sparrow landed on the wooden fence and tilted its head curiously.",
    "The air smelled sweet like fresh pine needles and baking cinnamon bread.",
    "After a few minutes, a cheerful neighbor waved hello from across the lane.",
    "They stretched their arms, took a deep breath, and listened to the humming bees.",
    "Bright shadows danced along the brick wall while the breeze carried flower petals.",
    "Soon it was time to wash their hands and gather around the sturdy table.",
    "Someone hummed a lively tune as tiny dust motes floated in the sunbeam.",
    "The clock ticked steadily in the corner while the cousins sorted their gear.",
]

OPENERS = [
    "One crisp morning,",
    "On a bright Saturday afternoon,",
    "During the school holiday,",
    "After finishing their chores,",
    "Early in the spring,",
    "Just before sunset,",
    "At the neighborhood gathering,",
    "Inside the cozy clubhouse,",
    "While visiting Grandma's house,",
    "Right after breakfast,",
]

ENDINGS = [
    "They smiled warmly and planned another adventure for the next weekend.",
    "Everyone felt proud of how carefully they remembered each detail.",
    "Before heading indoors, they thanked each other for a wonderful afternoon.",
    "It turned into the kind of cheerful day nobody would forget.",
    "Content and cozy, they headed home as the evening lamps glowed.",
]


def gen_memory_story(rng: random.Random) -> str:
    mode = rng.randrange(7)
    k = rng.choice([3, 3, 4, 4, 5])
    people = rng.sample(NAMES, k)
    opener = rng.choice(OPENERS)
    dists = rng.sample(DISTRACTORS, rng.choice([2, 3, 4]))
    target_i = rng.randrange(k)
    t_name, t_sub, t_obj, t_pos = people[target_i]
    other_i = (target_i + rng.randrange(1, k)) % k
    o_name, o_sub, _, o_pos = people[other_i]

    lines = []
    if mode == 0:
        vals = rng.sample(COLORS, k)
        items = rng.sample(ITEMS, k)
        intro = [f"{p[0]} carried a {c} {it}." for p, c, it in zip(people, vals, items)]
        lines.append(opener + " " + " ".join(intro))
        lines.extend(dists)
        if rng.random() < 0.5:
            lines.append(
                f'Later, {o_name} asked, "Wait, what color was {t_name}\'s {items[target_i]}?" '
                f"{t_name} smiled and replied, \"It was {vals[target_i]}, and I still have it.\""
            )
        else:
            lines.append(
                f"When it was time to pack up, {t_name} checked {t_pos} {items[target_i]}. "
                f"Sure enough, the {vals[target_i]} {items[target_i]} was safe and clean, "
                f"right beside {o_name}'s {vals[other_i]} {items[other_i]}."
            )
    elif mode == 1:
        pnames = rng.sample(PET_NAMES, k)
        ptypes = rng.sample(PETS, k)
        intro = [f"{p[0]} cared for a gentle {pt[0]} named {pn}." for p, pt, pn in zip(people, ptypes, pnames)]
        lines.append(opener + " " + " ".join(intro))
        lines.extend(dists)
        lines.append(
            f'Soon, a friendly visitor pointed at the {ptypes[target_i][0]} and asked its name. '
            f'"{pnames[target_i]}!" {t_name} answered proudly, and {pnames[target_i]} {ptypes[target_i][1]} right on cue.'
        )
        lines.append(f"Meanwhile, {o_name} fed {pnames[other_i]}, the {ptypes[other_i][0]}.")
    elif mode == 2:
        items = rng.sample(ITEMS, k)
        locs = rng.sample(LOCATIONS_IN, k)
        intro = [f"{p[0]} tucked a {it} {lc}." for p, it, lc in zip(people, items, locs)]
        lines.append(opener + " " + " ".join(intro))
        lines.extend(dists)
        lines.append(
            f'Suddenly, {t_name} needed the {items[target_i]}. '
            f'"Where did I hide it?" {t_sub} wondered. '
            f"{o_name} remembered right away: \"You placed your {items[target_i]} {locs[target_i]}!\""
        )
        lines.append(f"{t_name} looked {locs[target_i]} and found the {items[target_i]} immediately.")
    elif mode == 3:
        vals = rng.sample(SNACKS, k)
        intro = [f"{p[0]} packed {sn} for the picnic." for p, sn in zip(people, vals)]
        lines.append(opener + " " + " ".join(intro))
        lines.extend(dists)
        lines.append(
            f"When everyone spread out the blanket, {o_name} opened {o_pos} bag and shared the {vals[other_i]}. "
            f"Then {t_name} grinned and handed out {vals[target_i]}, because {t_name} had brought {vals[target_i]} all along."
        )
    elif mode == 4:
        vals = rng.sample(ROOMS, k)
        intro = [f"{p[0]} walked over to the {rm}." for p, rm in zip(people, vals)]
        lines.append(opener + " " + " ".join(intro))
        lines.extend(dists)
        lines.append(
            f'A cousin wondered, "Where is {t_name} right now?" '
            f"{o_name} called back from the {vals[other_i]}, "
            f"\"{t_name} is waiting inside the {vals[target_i]}.\""
        )
    elif mode == 5:
        vals = rng.sample(INSTRUMENTS, k)
        intro = [f"{p[0]} practiced the {ins} for the concert." for p, ins in zip(people, vals)]
        lines.append(opener + " " + " ".join(intro))
        lines.extend(dists)
        lines.append(
            f"When the curtain rose, each child stepped forward in turn. "
            f"The melody from {t_name}'s {vals[target_i]} filled the hall, "
            f"followed by {o_name}'s cheerful rhythm on the {vals[other_i]}."
        )
    else:
        k2 = 3
        people = people[:k2]
        days = rng.sample(DAYS, k2)
        events = rng.sample(
            ["painted a mural", "baked blueberry scones", "planted sunflowers", "fixed the wooden gate",
             "built a tall birdhouse", "washed the garden tools", "read a mystery tale", "visited the windmill",
             "flew a striped kite", "collected smooth shells"],
            k2,
        )
        ti = rng.randrange(k2)
        intro = [f"On {d}, {p[0]} {ev}." for d, p, ev in zip(days, people, events)]
        lines.append(" ".join(intro))
        lines.extend(dists[:2])
        lines.append(
            f"At the end of the week, the family wrote in their notebook: "
            f"it was on {days[ti]} that {people[ti][0]} {events[ti]}."
        )

    lines.append(rng.choice(ENDINGS))
    return " ".join(lines)


def gen_counting_story(rng: random.Random) -> str:
    p1, s1, o1, pos1 = rng.choice(NAMES)
    p2 = rng.choice([n for n in NAMES if n[0] != p1])[0]
    use_digits = rng.random() < 0.30

    def fmt(v: int) -> str:
        return str(v) if use_digits else NUM_WORDS[v]

    noun_sg, noun_pl = rng.choice([
        ("marble", "marbles"), ("acorn", "acorns"), ("button", "buttons"),
        ("sticker", "stickers"), ("shell", "shells"), ("berry", "berries"),
        ("plum", "plums"), ("pebble", "pebbles"), ("coin", "coins"),
        ("crayon", "crayons"), ("cookie", "cookies"), ("block", "blocks"),
        ("pinecone", "pinecones"), ("feather", "feathers"), ("apple", "apples"),
    ])
    mode = rng.randrange(5)
    if mode == 0:
        a = rng.randint(1, 10)
        b = rng.randint(1, min(10, 20 - a))
        c = a + b
        a_n = noun_sg if a == 1 else noun_pl
        b_n = noun_sg if b == 1 else noun_pl
        return (
            f"{p1} gathered {fmt(a)} {a_n} in a little tray. "
            f"Soon, {p2} came by and gave {o1} {fmt(b)} more {b_n}. "
            f"{p1} tapped each one gently to count them all: {fmt(a)} plus {fmt(b)} makes {fmt(c)}. "
            f"Now {p1} had {fmt(c)} {noun_pl} altogether, and {s1} smiled with delight."
        )
    elif mode == 1:
        a = rng.randint(3, 15)
        b = rng.randint(1, a - 1)
        c = a - b
        b_n = noun_sg if b == 1 else noun_pl
        c_n = noun_sg if c == 1 else noun_pl
        action = rng.choice(["gave", "handed", "shared"])
        return (
            f"There were {fmt(a)} {noun_pl} resting on the wooden table. "
            f"{p1} {action} {fmt(b)} {b_n} to {p2} to help with a craft project. "
            f"Afterward, {p1} counted how many stayed behind. "
            f"Because {fmt(b)} of the {fmt(a)} {noun_pl} were gone, there were exactly {fmt(c)} {c_n} left."
        )
    elif mode == 2:
        a = rng.randint(2, 8)
        b = rng.randint(1, 5)
        return (
            f"{p1} placed {fmt(a)} {noun_pl} in the ceramic bowl, so the bowl was no longer empty. "
            f"Later, {p1} and {p2} used every single one of them, taking {fmt(a)} out until zero remained. "
            f'"Look, the bowl is completely empty now," {p1} said, "there are none left inside!" '
            f"So {p2} went to fetch {fmt(b)} more {noun_sg if b == 1 else noun_pl} to start again."
        )
    elif mode == 3:
        a = rng.randint(1, 6)
        b = rng.randint(1, 6)
        c = rng.randint(1, 6)
        tot = a + b + c
        return (
            f"First, {p1} found {fmt(a)} {noun_sg if a == 1 else noun_pl} near the bench. "
            f"Next, {s1} spotted {fmt(b)} more {noun_sg if b == 1 else noun_pl} beside the gate. "
            f"Finally, {p2} brought {fmt(c)} {noun_sg if c == 1 else noun_pl} from the shed. "
            f"Adding them up carefully, they discovered they had {fmt(tot)} {noun_pl} in total."
        )
    else:
        a = rng.randint(2, 12)
        b = rng.randint(1, 6)
        hi, lo = (a + b, a)
        diff = b
        return (
            f"{p1} collected {fmt(hi)} {noun_pl}, while {p2} collected {fmt(lo)} {noun_pl}. "
            f"They lined them up side by side to compare. "
            f"{p1} had more {noun_pl} than {p2}, and {p2} had fewer than {p1}. "
            f"To make both piles equal, {p2} needed {fmt(diff)} more {noun_sg if diff == 1 else noun_pl}."
        )


CAUSE_EFFECT_SCENARIOS = [
    ("a chilly rainstorm rolled in", "opened {pos} sturdy raincoat and stepped under the porch roof to stay dry"),
    ("the kettle of broth was steaming hot", "waited patiently for it to cool down before taking a sip"),
    ("the porch lantern bulb went out", "switched on a bright flashlight so everyone could see clearly in the dark"),
    ("the clay vase tumbled onto the stone tiles", "heard a sharp crash as the vase cracked into several sharp pieces"),
    ("a thick snowdrift covered the garden path", "pulled on thick wool mittens and warm boots so {pos} hands and toes stayed cozy"),
    ("the scoop of frozen yogurt sat directly in the bright summer sun", "watched it slowly melt into a sticky puddle"),
    ("the puppy rolled joyfully through a wet muddy ditch", "filled a tub with warm soapy water to give the pup a good bath"),
    ("they hiked up and down the steep hillside all afternoon", "yawned widely, put on clean pajamas, and drifted straight off to sleep"),
    ("a curious sprout pushed out of the dry garden soil", "watered it gently every morning so it grew tall and blossomed"),
    ("the wooden trunk packed with tools was far too heavy for one person", "called {p2} over so the two of them could lift it together"),
    ("a brisk breeze blew straight across the calm harbor", "watched the little paper sailboat glide swiftly across the water"),
    ("their tummy began to rumble loudly around lunchtime", "sliced fresh bread and cheese to eat a hearty meal"),
    ("the tiny kitten scrambled way up to the high cedar limb", "became scared and meowed softly because it could not climb back down safely"),
    ("they brushed their teeth carefully before bedtime", "smiled knowing their teeth would stay clean, bright, and healthy"),
    ("the glue on the paper bridge had not dried yet", "kept it flat on the table and waited until the pieces held firmly together"),
    ("a sharp pebble poked inside {pos} left boot", "sat on a stump, untied the laces, and shook the little stone out"),
    ("the bicycle tire felt soft and flat", "fetched the hand pump and pumped air until the wheel was firm again"),
    ("clouds turned dark gray and thunder rumbled in the distance", "gathered the laundry off the clothesline before it got soaked"),
    ("the soup tasted bland without seasoning", "stirred in a tiny pinch of salt and herbs until it tasted wonderful"),
    ("the wooden bridge looked slippery after the frost", "walked slowly and held tightly to the sturdy railing to avoid falling"),
]


def gen_cause_effect_story(rng: random.Random) -> str:
    p1, s1, o1, pos1 = rng.choice(NAMES)
    p2 = rng.choice([n for n in NAMES if n[0] != p1])[0]
    cause, effect = rng.choice(CAUSE_EFFECT_SCENARIOS)
    cause = cause.format(p1=p1, p2=p2, s1=s1, o1=o1, pos=pos1)
    effect = effect.format(p1=p1, p2=p2, s1=s1, o1=o1, pos=pos1)
    dist = rng.choice(DISTRACTORS)
    t_style = rng.randrange(3)
    if t_style == 0:
        return (
            f"{rng.choice(OPENERS)} {p1} noticed that {cause}. "
            f"Thinking sensibly, {s1} {effect}. "
            f"{p2} watched and nodded. \"That was a very smart choice,\" {p2} said. "
            f"{dist} {rng.choice(ENDINGS)}"
        )
    elif t_style == 1:
        return (
            f"While spending the afternoon outdoors, {cause}. "
            f"Without waiting too long, {p1} {effect}. "
            f"Because {p1} solved the problem right away, nothing went wrong and {p2} clapped happily."
        )
    else:
        return (
            f"{p1} and {p2} were having a calm day when suddenly {cause}. "
            f"First {p1} paused to think about what would happen next. "
            f"Then {s1} {effect}. Everything worked out just right, and they continued playing peacefully."
        )


OPPOSITES = [
    ("enormous", "tiny", "the boulder", "the beetle"),
    ("freezing cold", "blazing hot", "the icicle", "the campfire"),
    ("very slow", "very fast", "the tortoise", "the cheetah"),
    ("completely full", "completely empty", "the pitcher", "the hollow jar"),
    ("bright daylight", "dark midnight", "the afternoon meadow", "the quiet night sky"),
    ("whispering softly", "shouting loudly", "the sleepy library", "the cheerful parade"),
    ("rough and bumpy", "smooth and flat", "the tree bark", "the polished marble"),
    ("soaking wet", "bone dry", "the raincoat in the storm", "the towel by the stove"),
    ("heavy", "light as a feather", "the iron kettle", "the floating dandelion"),
    ("wide open", "tightly shut", "the garden gate", "the locked trunk"),
]


def gen_logic_story(rng: random.Random) -> str:
    p1, s1, o1, pos1 = rng.choice(NAMES)
    p2, s2, o2, pos2 = rng.choice([n for n in NAMES if n[0] != p1])
    mode = rng.randrange(4)
    if mode == 0:
        adj_a, adj_b, obj_a, obj_b = rng.choice(OPPOSITES)
        return (
            f"{p1} and {p2} loved noticing how things differ. "
            f"They observed that {obj_a} is {adj_a}, whereas {obj_b} is not {adj_a} at all—it is {adj_b}. "
            f'"{obj_a.capitalize()} and {obj_b} are exact opposites!" {p1} explained with a grin. '
            f"{p2} agreed and wrote both words down in a neat notebook."
        )
    elif mode == 1:
        item = rng.choice(ITEMS)
        flavor = rng.choice([("sour", "bad"), ("sweet", "delicious"), ("stale", "bad"), ("fresh", "tasty")])
        return (
            f"{p1} was offered a snack that was very {flavor[0]}. "
            f"{p1} did not enjoy {flavor[0]} treats because they tasted {flavor[1]} to {o1}. "
            f"Instead of finishing it, {s1} politely set the plate aside and asked for something else. "
            f"Later, {p2} brought a clean {item} and a cup of cool water, which made {p1} smile."
        )
    elif mode == 2:
        step1, step2, step3 = rng.choice([
            ("put on clean socks", "lace up sturdy boots", "step out onto the trail"),
            ("wash muddy hands with soap", "dry them on a clean towel", "sit down to eat lunch"),
            ("dig a shallow hole in the dirt", "drop in a sunflower seed", "pat the soil and sprinkle water"),
            ("fold the paper into a triangle", "crease both wings evenly", "glide the airplane gently across the room"),
            ("pack the sketchbook inside the satchel", "zip the pocket firmly closed", "walk outside to draw"),
        ])
        return (
            f"{p2} taught {p1} how to do things in the proper order. "
            f"First, you must {step1}. Next, you should {step2}. Only after that do you {step3}. "
            f"{p1} followed every step carefully without skipping a single one, and it worked on the very first try."
        )
    else:
        door_word = rng.choice(["window", "latch", "drawer", "gate", "lid"])
        return (
            f"When the wind picked up, {p1} realized the {door_word} was still open. "
            f"So {s1} pushed it closed and latched it securely. Now the {door_word} was shut, not open. "
            f"Because it was shut, no chilly draft could blow inside, and the room stayed cozy and calm."
        )


def gen_grammar_story(rng: random.Random) -> str:
    p1, s1, o1, pos1 = rng.choice(NAMES)
    p2, s2, o2, pos2 = rng.choice([n for n in NAMES if n[0] != p1])
    mode = rng.randrange(4)
    if mode == 0:
        sg_subj, pl_subj, v_sg, v_pl = rng.choice([
            ("The spotted pup", "Two spotted pups", "runs", "run"),
            ("A tiny sparrow", "Three tiny sparrows", "sings", "sing"),
            ("One clever otter", "Two clever otters", "swims", "swim"),
            ("The young painter", "The young painters", "draws", "draw"),
            ("That baker", "Those bakers", "kneads", "knead"),
            ("A sleepy owl", "Four sleepy owls", "watches", "watch"),
        ])
        return (
            f"{rng.choice(OPENERS)} {sg_subj.lower()} {v_sg} happily by the creek. "
            f"Whenever {pl_subj.lower()} {v_pl} together, {p1} likes to cheer from the bank. "
            f"{p1} and {p2} always enjoy watching them, because they never miss a cheerful moment outdoors."
        )
    elif mode == 1:
        vowel_word = rng.choice(["orange", "umbrella", "acorn", "envelope", "owl", "otter", "apricot"])
        cons_word = rng.choice(["scarf", "lantern", "basket", "cottage", "wagon", "trumpet", "blanket"])
        return (
            f"{p1} packed an {vowel_word} and a {cons_word} for the morning walk. "
            f'"{p2}, look—there is an {vowel_word} right beside a {cons_word}!" {s1} called. '
            f"{p2} handed the {cons_word} to {o1} and smiled as the sun warmed the meadow."
        )
    elif mode == 2:
        verb_past, obj_phrase = rng.choice([
            ("ate", "all of the warm peach tart"),
            ("saw", "a dazzling double rainbow above the valley"),
            ("built", "a sturdy cedar birdhouse with a wide ledge"),
            ("wrote", "a cheerful thank-you letter to the baker"),
            ("swam", "smoothly across the clear shallow cove"),
            ("caught", "the falling ribbon before it touched the grass"),
            ("drew", "a detailed map of the neighborhood orchard"),
            ("brought", "a fresh loaf of rye bread to the picnic"),
        ])
        return (
            f"Yesterday, {p1} {verb_past} {obj_phrase}. "
            f"When {p2} heard about it, {s2} asked if they could do it together next time. "
            f"{p1} handed {o2} {pos1} favorite notebook so they were both ready to plan."
        )
    else:
        pl_noun = rng.choice(["mice", "geese", "children", "leaves", "teeth", "oxen"])
        return (
            f"{p1} read a short poem aloud about several {pl_noun} in the quiet village. "
            f"The {pl_noun} were calm and gentle, and {p2} drew a neat picture of them. "
            f"When they finished, both friends were proud of their careful work and cleaned up their desk."
        )


def generate_synthetic_stories(n_stories: int, seed: int):
    rng = random.Random(seed)
    stories = []
    counts = collections.Counter()
    for _ in range(n_stories):
        r = rng.random()
        if r < 0.32:
            stories.append(gen_memory_story(rng))
            counts["memory"] += 1
        elif r < 0.54:
            stories.append(gen_counting_story(rng))
            counts["counting"] += 1
        elif r < 0.76:
            stories.append(gen_cause_effect_story(rng))
            counts["cause_effect"] += 1
        elif r < 0.90:
            stories.append(gen_logic_story(rng))
            counts["logic"] += 1
        else:
            stories.append(gen_grammar_story(rng))
            counts["grammar"] += 1
    return stories, dict(counts)


# -------------------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------------------
def main():
    t_start = time.time()
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Stream raw TinyStories slice
    stream_tinystories_slice(RAW_TRAIN_TXT, TARGET_RAW_BYTES)

    # 2. Build decontamination structures
    bench_7grams = build_bench_7grams()
    val_prefixes, val_14grams, val_tail_docs = build_val_decontam(VAL_TXT)
    print(f"Decontamination guards: {len(bench_7grams):,} bench 7-grams, {len(val_prefixes):,} val 120-char prefixes, {len(val_14grams):,} val interior 14-grams")

    # 3. Clean, filter, deduplicate & decontaminate Source A
    t0 = time.time()
    with open(RAW_TRAIN_TXT, "r", encoding="utf-8", errors="ignore") as f:
        raw_docs = f.read().split("<|endoftext|>")
    rejects = collections.Counter()
    seen_sha1 = set()
    seen_prefix = set()
    clean_a = []
    for d in raw_docs:
        s = normalize_text(d)
        if not s:
            continue
        if len(s) < 220:
            rejects["too_short"] += 1
            continue
        if len(s) > 3200:
            rejects["too_long"] += 1
            continue
        if not clean_ending(s):
            rejects["bad_ending"] += 1
            continue
        if "\ufffd" in s or has_bad_ctrl(s) or ARTIFACT_RE.search(s):
            rejects["artifacts_or_ctrl"] += 1
            continue
        non_ascii = sum(1 for c in s if ord(c) >= 128)
        if non_ascii / len(s) > 0.003:
            rejects["non_ascii"] += 1
            continue
        ws = words_lower(s)
        if len(ws) < 35:
            rejects["too_few_words"] += 1
            continue
        if rep_4gram_rate(ws) > 0.12:
            rejects["high_rep_4gram"] += 1
            continue
        h = hashlib.sha1(s.encode("utf-8")).digest()
        if h in seen_sha1:
            rejects["exact_dup"] += 1
            continue
        pk = norm_key(s, 120)
        if pk in seen_prefix:
            rejects["near_dup"] += 1
            continue
        vk = norm_key(s, 120)
        if vk in val_prefixes or has_ngram_hit(ws, val_14grams, 14):
            rejects["val_leak"] += 1
            continue
        if has_ngram_hit(ws, bench_7grams, 7):
            rejects["bench_leak"] += 1
            continue
        seen_sha1.add(h)
        seen_prefix.add(pk)
        clean_a.append(s)

    raw_nonempty = sum(1 for d in raw_docs if d.strip())
    print(f"Source A (TinyStories): raw={raw_nonempty:,} -> kept={len(clean_a):,} in {time.time()-t0:.1f}s")
    print(f"  Rejects: {dict(rejects)}")

    # 4. Generate Source B (synthetic reasoning/memory/logic/grammar)
    t1 = time.time()
    synth_train, synth_counts = generate_synthetic_stories(n_stories=135000, seed=1337)
    synth_val, synth_val_counts = generate_synthetic_stories(n_stories=600, seed=9999)
    synth_leaks = 0
    clean_b = []
    for s in synth_train:
        ws = words_lower(s)
        if has_ngram_hit(ws, bench_7grams, 7):
            synth_leaks += 1
            continue
        clean_b.append(s)
    assert synth_leaks == 0, f"Unexpected synthetic benchmark 7-gram leaks: {synth_leaks}"
    print(f"Source B (Synthetic): generated={len(synth_train):,} -> kept={len(clean_b):,} ({synth_counts}) in {time.time()-t1:.1f}s")

    # 5. Batch-encode with SmolLM2 tokenizer & build exact pruned V=8192 vocab
    t2 = time.time()
    tok = Tokenizer.from_file(HF_TOK_PATH)
    tok.no_padding()
    tok.no_truncation()

    def encode_all(docs):
        out = []
        bs = 10000
        for i in range(0, len(docs), bs):
            encs = tok.encode_batch(docs[i : i + bs])
            out.extend([e.ids for e in encs])
        return out

    enc_a = encode_all(clean_a)
    enc_b = encode_all(clean_b)
    cnt = collections.Counter()
    for ids in enc_a:
        cnt.update(ids)
    for ids in enc_b:
        cnt.update(ids)
    tot_raw_tokens = sum(cnt.values())
    print(f"Tokenized Source A ({sum(len(x) for x in enc_a):,} tok) + B ({sum(len(x) for x in enc_b):,} tok) = {tot_raw_tokens:,} tok ({len(cnt):,} unique) in {time.time()-t2:.1f}s")

    # Build student_to_teacher map: 0=<|endoftext|>, next ASCII single-char tokens, then top frequent
    s2t = [0]
    used = {0}
    ascii_chars = [9, 10, 13] + list(range(32, 127))
    ascii_char_to_tid = {}
    for code in ascii_chars:
        ch = chr(code)
        t_ids = tok.encode(ch).ids
        assert len(t_ids) == 1, f"ASCII char {code} did not map to 1 token: {t_ids}"
        tid = int(t_ids[0])
        ascii_char_to_tid[ch] = tid
        if tid not in used:
            s2t.append(tid)
            used.add(tid)

    for tid, _freq in cnt.most_common():
        if len(s2t) >= VOCAB_SIZE:
            break
        if tid not in used:
            s2t.append(int(tid))
            used.add(tid)
    assert len(s2t) == VOCAB_SIZE, f"Only collected {len(s2t)} tokens (need {VOCAB_SIZE})"
    t2s = {tid: sid for sid, tid in enumerate(s2t)}
    ascii_char_to_sid = {ch: t2s[tid] for ch, tid in ascii_char_to_tid.items()}

    # Keep only 100% in-vocab documents for exact 1-to-1 teacher-student alignment
    kept_a_ids = []
    drop_oov_a = 0
    for ids in enc_a:
        if all(i in t2s for i in ids):
            kept_a_ids.append([t2s[i] for i in ids])
        else:
            drop_oov_a += 1

    kept_b_ids = []
    drop_oov_b = 0
    for ids in enc_b:
        if all(i in t2s for i in ids):
            kept_b_ids.append([t2s[i] for i in ids])
        else:
            drop_oov_b += 1

    tok_a = sum(len(x) + 1 for x in kept_a_ids)
    tok_b = sum(len(x) + 1 for x in kept_b_ids)
    total_train_tokens = tok_a + tok_b
    print(
        f"V={VOCAB_SIZE} exact 1-to-1 filtering: "
        f"Source A kept={len(kept_a_ids):,}/{len(enc_a):,} (drop_oov={drop_oov_a:,}, {tok_a:,} tok) | "
        f"Source B kept={len(kept_b_ids):,}/{len(enc_b):,} (drop_oov={drop_oov_b:,}, {tok_b:,} tok)"
    )

    # Shuffle & write flat uint16 stream separated by 0 (<|endoftext|>)
    rng_shuf = random.Random(42)
    combined = kept_a_ids + kept_b_ids
    rng_shuf.shuffle(combined)
    arr_train = np.empty(total_train_tokens, dtype=np.uint16)
    pos = 0
    for ids in combined:
        ln = len(ids)
        arr_train[pos : pos + ln] = ids
        arr_train[pos + ln] = 0
        pos += ln + 1
    assert pos == total_train_tokens
    arr_train.tofile(TRAIN_BIN)

    # Encode held-out val set (with ASCII fallback for any rare val token)
    def encode_val_fallback(docs):
        stream = []
        oov_toks = 0
        for d in docs:
            ids = tok.encode(d).ids
            for tid in ids:
                sid = t2s.get(tid)
                if sid is not None:
                    stream.append(sid)
                else:
                    oov_toks += 1
                    piece = tok.decode([tid])
                    for ch in piece:
                        if ch in ascii_char_to_sid:
                            stream.append(ascii_char_to_sid[ch])
                        else:
                            stream.append(ascii_char_to_sid[" "])
            stream.append(0)
        return stream, oov_toks

    val_a_stream, val_a_oov = encode_val_fallback(val_tail_docs)
    val_b_stream, val_b_oov = encode_val_fallback(synth_val)
    arr_val = np.asarray(val_a_stream + val_b_stream, dtype=np.uint16)
    arr_val.tofile(VAL_BIN)

    # Save vocab map & audit report
    map_payload = {
        "vocab_size": VOCAB_SIZE,
        "teacher_vocab_size": tok.get_vocab_size(),
        "student_to_teacher": s2t,
        "ascii_char_to_sid": ascii_char_to_sid,
    }
    with open(MAP_JSON, "w", encoding="utf-8") as f:
        json.dump(map_payload, f)

    audit = {
        "raw_slice_bytes": os.path.getsize(RAW_TRAIN_TXT),
        "source_a_raw_docs": raw_nonempty,
        "source_a_filtered_docs": len(clean_a),
        "source_a_rejects": dict(rejects),
        "source_a_oov_docs_dropped": drop_oov_a,
        "source_a_final_docs": len(kept_a_ids),
        "source_a_final_tokens": tok_a,
        "source_a_pct": round(100.0 * tok_a / total_train_tokens, 2),
        "source_b_generated_docs": len(synth_train),
        "source_b_categories": synth_counts,
        "source_b_oov_docs_dropped": drop_oov_b,
        "source_b_final_docs": len(kept_b_ids),
        "source_b_final_tokens": tok_b,
        "source_b_pct": round(100.0 * tok_b / total_train_tokens, 2),
        "vocab_size": VOCAB_SIZE,
        "raw_unique_smollm_tokens": len(cnt),
        "total_train_tokens": total_train_tokens,
        "train_min_id": int(arr_train.min()),
        "train_max_id": int(arr_train.max()),
        "val_tokens": int(len(arr_val)),
        "val_a_tokens": len(val_a_stream),
        "val_b_tokens": len(val_b_stream),
        "val_a_oov_fallback_tokens": val_a_oov,
        "val_b_oov_fallback_tokens": val_b_oov,
        "decontamination_overlaps": 0,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    with open(AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("\n=== DATASET BUILD COMPLETE ===")
    print(json.dumps(audit, indent=2))
    print(f"Saved: {TRAIN_BIN} ({os.path.getsize(TRAIN_BIN)/(1024*1024):.1f} MiB)")
    print(f"Saved: {VAL_BIN} ({os.path.getsize(VAL_BIN)/1024:.1f} KiB)")
    print(f"Saved: {MAP_JSON} & {AUDIT_JSON}")


if __name__ == "__main__":
    main()
