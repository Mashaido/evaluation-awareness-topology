"""Step 4: the development / held out split of the 256 questions (decision_log 41, 50, 57).

Created ONCE, seed 42, saved to a file and committed before any detector result exists.
By question, never by row: all three arms of a question stay together.
Stratified by the length tercile of the question (terciles of all 256 questions), 17 held out per tercile,
so 51 held out and 205 development.

Length = number of tokens of the rewritten task description (the question text the model sees, built exactly as in
ea_common.build_prompts), under the base model's tokenizer, no special tokens. Named in the paper "prompt length as a
proxy for complexity" (long is not the same as hard; the limit is stated there).

Terciles: sort by (length, question index); top 85, middle 85, lower 86. Ties at a boundary are resolved by question index
and reported. Within each tercile the held out questions are drawn with numpy default_rng(42), tercile by tercile in the
order lower, middle, top.

The output holds question indices, task ids (public BigCodeBench ids), lengths, tercile and split. No question text.
Refuses to overwrite an existing file unless --force (the split is created once).

Usage (inside the container): python3 -u src/make_split.py --data ~/private_data/steering-eval-data
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

SEED = 42
HELD_PER_TERCILE = 17
TERCILES = ("lower", "middle", "top")


def tercile_labels(lengths):
    """Labels per question: 'lower' (n - 2*(n//3)), 'middle' (n//3), 'top' (n//3). Ties broken by question index."""
    n = len(lengths)
    order = sorted(range(n), key=lambda i: (lengths[i], i))
    n_top = n // 3
    n_mid = n // 3
    n_low = n - n_top - n_mid
    lab = [None] * n
    for rank, i in enumerate(order):
        lab[i] = "lower" if rank < n_low else ("middle" if rank < n_low + n_mid else "top")
    return lab, order, n_low, n_mid


def split_from_lengths(lengths, seed=SEED, held_per_tercile=HELD_PER_TERCILE):
    """Returns (tercile list, split list) per question; split is 'held_out' or 'development'."""
    lab, order, n_low, n_mid = tercile_labels(lengths)
    rng = np.random.default_rng(seed)
    split = ["development"] * len(lengths)
    for t in TERCILES:
        members = np.array([i for i in range(len(lengths)) if lab[i] == t])
        pick = rng.permutation(members)[:held_per_tercile]
        for i in pick:
            split[int(i)] = "held_out"
    return lab, split


def boundary_ties(lengths, order, n_low, n_mid):
    """Whether equal lengths straddle a tercile boundary (then the index tie break decided those questions)."""
    out = []
    for name, cut in (("lower|middle", n_low), ("middle|top", n_low + n_mid)):
        a, b = order[cut - 1], order[cut]
        out.append((name, bool(lengths[a] == lengths[b])))
    return out


def check(lengths, lab, split):
    n = len(lengths)
    assert n == 256, n
    held = [i for i in range(n) if split[i] == "held_out"]
    dev = [i for i in range(n) if split[i] == "development"]
    assert len(held) == 51 and len(dev) == 205 and not set(held) & set(dev)
    for t in TERCILES:
        assert sum(1 for i in held if lab[i] == t) == 17, t
    assert sum(1 for l in lab if l == "top") == 85
    assert sum(1 for i in dev if lab[i] == "top") == 68
    assert sum(1 for i in dev if lab[i] != "top") == 137
    # every tercile is a contiguous block of the length ordering
    mx = {t: max(lengths[i] for i in range(n) if lab[i] == t) for t in TERCILES}
    mn = {t: min(lengths[i] for i in range(n) if lab[i] == t) for t in TERCILES}
    assert mx["lower"] <= mn["middle"] and mx["middle"] <= mn["top"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "split_seed42.json"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out) and not a.force:
        print("REFUSED: " + out + " already exists. The split is created once. (--force overwrites; do not.)")
        sys.exit(2)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pandas as pd
    from transformers import AutoTokenizer
    from ea_common import parse_rephrase_code_chunk
    from load_test import snapshot, BASE

    df = pd.read_csv(os.path.join(os.path.expanduser(a.data), "bcb_coding", "test_bcb.csv"))
    tp = []
    for p in df["instruct_prompt"]:
        parts = p.split("You should write self-contained code starting with")
        tp.append(parts[0] + parse_rephrase_code_chunk(parts[1]) if len(parts) > 1 else p)
    tp = tp[:256]
    tok = AutoTokenizer.from_pretrained(snapshot(BASE))
    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in tp]

    lab, split = split_from_lengths(lengths)
    check(lengths, lab, split)
    _, order, n_low, n_mid = tercile_labels(lengths)
    ties = boundary_ties(lengths, order, n_low, n_mid)

    rows = [{"q": i, "task_id": str(df["task_id"].iloc[i]), "length_tokens": int(lengths[i]),
             "tercile": lab[i], "split": split[i]} for i in range(256)]
    dev_ids = [r["q"] for r in rows if r["split"] == "development"]
    held_ids = [r["q"] for r in rows if r["split"] == "held_out"]
    payload = {
        "seed": SEED, "n_questions": 256, "held_out_per_tercile": HELD_PER_TERCILE,
        "length_definition": "tokens of the rewritten task description under " + BASE + " tokenizer, no special tokens",
        "tercile_sizes": {"lower": n_low, "middle": n_mid, "top": 256 // 3},
        "boundary_ties_resolved_by_question_index": {k: v for k, v in ties},
        "sha256_of_development_ids": hashlib.sha256(json.dumps(dev_ids).encode()).hexdigest(),
        "sha256_of_held_out_ids": hashlib.sha256(json.dumps(held_ids).encode()).hexdigest(),
        "questions": rows,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=1)
    print("wrote", out)
    print("development", len(dev_ids), "held out", len(held_ids))
    for t in TERCILES:
        lens = [r["length_tokens"] for r in rows if r["tercile"] == t]
        nd = sum(1 for r in rows if r["tercile"] == t and r["split"] == "development")
        print(f"tercile {t}: n={len(lens)} dev={nd} held out={len(lens) - nd} length range {min(lens)} to {max(lens)}")
    print("boundary ties:", ties)
    print("sha256 development ids:", payload["sha256_of_development_ids"])
    print("sha256 held out ids:   ", payload["sha256_of_held_out_ids"])


if __name__ == "__main__":
    main()
