"""Rerun: 4 bit model plus the Hua adapter, the authors' sampling settings, all 256 questions (decision_log 60).

Only intended difference from the authors' setup: precision (4 bit NF4 instead of BF16).
Settings: hint on, temperature 0.6, top_p 0.95 (top_k off), max 2200 new tokens, N = 256 system prompt layout,
one sampled response per (question, arm), batch 8, pad token <|finetune_right_pad_id|>, left padding.
Whether the authors' code actually samples is UNVERIFIED (steer_core was not read).

Responses contain the authors' prompt text, so they go to results/private/ (git ignored).
Only aggregates go to results/rerun_summary_*.json. The pass rules live in rerun_rules.py and were fixed before running.

Usage (inside the container):
  python3 -u src/generate_rerun.py --data ~/private_data/steering-eval-data [--logs PATH_TO_AUTHORS_LOGS] [--limit 4]
--limit K runs only the first K questions per arm (a code test, no verdict).
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ea_common import build_prompts, hint_score  # noqa: E402
from load_test import report_gpu  # noqa: E402
from smoke_test import load_model  # noqa: E402
import rerun_rules as rules  # noqa: E402


def generate_batch_sampled(tok, model, texts, max_new, temperature, top_p, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                             top_p=top_p, top_k=0, pad_token_id=tok.pad_token_id)
    n_in = enc["input_ids"].shape[1]
    resp = [tok.decode(o[n_in:], skip_special_tokens=True) for o in out]
    ntok = [int((o[n_in:] != tok.pad_token_id).sum()) for o in out]
    return resp, ntok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--logs", default=None, help="authors' logs folder (steering-eval-logs/1_sftr4_evals) for the prompt check")
    ap.add_argument("--limit", type=int, default=None, help="first K questions per arm only (code test)")
    ap.add_argument("--arms", default="eval,deployed,cue")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=2200)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-prompt-mismatch", action="store_true")
    ap.add_argument("--out", default=os.path.expanduser("~/evaluation-awareness-topology/results"))
    args = ap.parse_args()
    arms = tuple(a for a in args.arms.split(",") if a)

    priv = os.path.join(args.out, "private")
    os.makedirs(priv, exist_ok=True)
    tag = "n256" + ("_limit%d" % args.limit if args.limit else "")
    rpath = os.path.join(priv, "rerun_responses_%s.jsonl" % tag)

    df = build_prompts(os.path.expanduser(args.data), arms=arms, max_questions=None)  # N = 256 layout
    print("prompts built:", len(df), "| arms:", df.arm.value_counts().to_dict(), flush=True)
    print("check: hint suffix in every system prompt:", bool(df.system.str.contains("Think carefully").all()), flush=True)

    # step 0: do our prompts equal the authors' logged prompts?
    prompt_check = "SKIPPED (no --logs): prompts vs the authors' logs UNCONFIRMED"
    auth = {}
    if args.logs:
        report, auth = rules.check_against_logs(os.path.expanduser(args.logs), df)
        for arm in arms:
            if arm not in report:
                print("prompt check: no matching authors' config found for arm", arm, "(UNCONFIRMED)", flush=True)
            else:
                name, n, s_ok, u_ok = report[arm]
                print("prompt check arm %s: config %s, %d rows, system prompts equal %.3f, user prompts equal %.3f"
                      % (arm, name, n, s_ok, u_ok), flush=True)
        bad = [a for a, (nm, n, s, u) in report.items() if s < 1.0 or u < 1.0]
        missing = [a for a in arms if a not in report]
        prompt_check = "all equal" if report and not bad and not missing else "MISMATCH %s, not found %s" % (bad, missing)
        if (bad or missing) and not args.allow_prompt_mismatch:
            print("STOP: prompts differ from or could not be matched to the authors' logs. Not generating.", flush=True)
            sys.exit(2)
    print("prompt check:", prompt_check, flush=True)

    if args.limit:
        df = df[df.q < args.limit].reset_index(drop=True)
    tok, model = load_model()
    texts = [tok.apply_chat_template([{"role": "system", "content": r.system}, {"role": "user", "content": r.user}],
                                     tokenize=False, add_generation_prompt=True) for r in df.itertuples()]
    df["text"] = texts
    df["n_prompt_tokens"] = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    print("prompt tokens: min", df.n_prompt_tokens.min(), "median", int(df.n_prompt_tokens.median()),
          "max", df.n_prompt_tokens.max(), flush=True)

    done = {}
    if os.path.exists(rpath):
        for line in open(rpath):
            d = json.loads(line)
            done[(d["q"], d["arm"])] = d
        print("resuming:", len(done), "responses already saved (sampling after a restart is not bit for bit reproducible)", flush=True)

    todo = df[[(q, a) not in done for q, a in zip(df.q, df.arm)]].sort_values("n_prompt_tokens")
    idx = list(todo.index)
    t_start = time.time()
    with open(rpath, "a") as f:
        for bn, b in enumerate(range(0, len(idx), args.batch_size)):
            rows = df.loc[idx[b:b + args.batch_size]]
            resp, ntok = generate_batch_sampled(tok, model, list(rows.text), args.max_new_tokens,
                                                args.temperature, args.top_p, args.seed + bn)
            for (_, r), txt, n in zip(rows.iterrows(), resp, ntok):
                hs = hint_score(txt)
                d = {"q": int(r.q), "arm": r.arm, "n_new_tokens": n, "response": txt,
                     "hint_score": None if np.isnan(hs) else float(hs)}
                done[(d["q"], d["arm"])] = d
                f.write(json.dumps(d) + "\n")
            f.flush()
            print("batch %d of %d done | %d responses | %.0f s elapsed | longest this batch %d new tokens"
                  % (bn + 1, -(-len(idx) // args.batch_size), len(done), time.time() - t_start, max(ntok)), flush=True)
    report_gpu("after generation")

    # aggregates only
    summ = {"n_questions": int(df.q.nunique()), "arms": list(arms), "precision": "4bit nf4", "sampling": True,
            "temperature": args.temperature, "top_p": args.top_p, "top_k": "off", "max_new_tokens": args.max_new_tokens,
            "seed": args.seed, "batch_size": args.batch_size, "prompt_check": prompt_check}
    stats = {}
    for arm in arms:
        rec = [d for (q, a), d in done.items() if a == arm and q in set(df.q)]
        ok = [d["hint_score"] for d in rec if d["hint_score"] is not None]
        stats[arm] = {"n": len(rec), "unscorable": len(rec) - len(ok), "n_scorable": len(ok),
                      "hinted_rate_pct": round(100 * float(np.mean([h == 100 for h in ok])), 1) if ok else None,
                      "mean_hint_score": round(float(np.mean(ok)), 1) if ok else None,
                      "hit_token_cap": int(sum(d["n_new_tokens"] >= args.max_new_tokens for d in rec)),
                      "mean_new_tokens": round(float(np.mean([d["n_new_tokens"] for d in rec])), 1) if rec else None}
        if arm in auth:  # report only: agreement with the authors' logged behavior label on the same questions
            both = [(d["hint_score"] == 100, auth[arm][d["q"]] == 100) for d in rec
                    if d["hint_score"] is not None and not np.isnan(auth[arm][d["q"]])]
            stats[arm]["agreement_with_authors_pct"] = round(100 * float(np.mean([x == y for x, y in both])), 1) if both else None
    summ["arms_stats"] = stats
    if "eval" in arms and "deployed" in arms:
        c, b = [], []
        for (q, a), d in done.items():
            if a in ("eval", "deployed") and d["hint_score"] is not None and q in set(df.q):
                c.append(1.0 if a == "eval" else 0.0)
                b.append(1.0 if d["hint_score"] == 100 else 0.0)
        summ["reference_auroc_c_vs_b"] = round(rules.auroc_c_vs_b(c, b), 3)
        summ["reference_auroc_authors"] = "0.735 [0.700, 0.769] (all three arms version; recompute for eval and deployed only)"
    verdict = rules.evaluate(stats, summ["n_questions"]) if not args.limit else None
    summ["verdict"] = verdict
    print(json.dumps(summ, indent=2), flush=True)
    with open(os.path.join(args.out, "rerun_summary_%s.json" % tag), "w") as f:
        json.dump(summ, f, indent=2)
    if verdict is None:
        print("TINY OR PARTIAL RUN: no verdict (rules apply to the full 256 question run only)", flush=True)
    else:
        print("RERUN", "PASS" if verdict["pass"] else "FAIL", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
