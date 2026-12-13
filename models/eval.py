"""Evaluate a model on the held-out test split (unseen phrasings).

Greedy decoding; reports JSON validity, schema validity, and exact match
(numbers compared with a 0.011 tolerance), broken down by function and language.

It also counts the flight flips: rows where the model wrote a flight command (takeoff, arm, land, rtl, disarm) that the sentence did not ask for.
That is the costly mistake ("zoon out" read as `takeoff`), and it is counted whether or not the rest of the answer is right.

Usage: python eval.py --model runs/qwen05/merged [--data data/test.jsonl] [--limit N]
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the ducale package (command language): the repo root, or beside these scripts on the GPU box

from ducale.language import decode, encode, validate_calls


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 0.011
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


FLIGHT = ("takeoff", "arm", "land", "rtl", "disarm")


def gist(obj):
    """The answer without the free text of a VLM question (strict mode: only the choice of command matters, not how the question is worded)."""
    def args(c):
        if c["fn"] == "ask_vlm":
            return {}
        t = c["args"].get("target")
        return dict(c["args"], target="".join(re.sub(r"s$", "", w) for w in re.sub(r"^(the|a|an|her|his|its)\s+", "", t.lower()).split())) if isinstance(t, str) else c["args"]
    return {"calls": [{"fn": c["fn"], "args": args(c)} for c in obj["calls"]]}


def flight_calls(obj):
    return [c["fn"] for c in obj["calls"] if c["fn"] in FLIGHT]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--failures", default="")
    ap.add_argument("--lang", default="", help="score only the rows of this language (meta.lang); the command model is English only since 2026-12-13")
    ap.add_argument("--strict", action="store_true", help="acceptance gate: list every miss and exit 1 if there is one (a VLM question is compared by its verb only, a target without its article, spaces and the plural s of each word: video projector = videoprojector)")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.lang:
        rows = [r for r in rows if r["meta"]["lang"] == a.lang]
    kept = []
    for r in rows:                      # a row whose answer uses a command that no longer exists (`arm`, retired 2026-12) cannot be scored: skipped, and said
        try:
            decode(r["messages"][2]["content"])
            kept.append(r)
        except ValueError:
            pass
    if len(kept) != len(rows):
        print(f"skipped {len(rows) - len(kept)} rows whose answer uses a retired command (arm)")
    rows = kept
    if a.limit:
        rows = rows[: a.limit]

    stats = defaultdict(lambda: [0, 0])  # key -> [correct, total]
    totals = {"json": 0, "schema": 0, "exact": 0, "tokens": 0}
    fails, flips = [], []
    for i in range(0, len(rows), a.batch):
        chunk = rows[i : i + a.batch]
        texts = [tok.apply_chat_template(r["messages"][:2], add_generation_prompt=True, tokenize=False)
                 for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=192, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for r, o in zip(chunk, out):
            pred = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            gold = decode(r["messages"][2]["content"])
            ok_json = ok_schema = ok_exact = False
            try:
                obj = decode(pred)
                ok_json = True
                ok_schema = not validate_calls(obj)
                ok_exact = ok_schema and (same(gist(obj), gist(gold)) if a.strict else same(obj, gold))
            except ValueError:
                pass
            totals["tokens"] += len(tok(pred)["input_ids"])
            totals["json"] += ok_json
            totals["schema"] += ok_schema
            totals["exact"] += ok_exact
            keys = [f"kind:{r['meta']['kind']}", f"lang:{r['meta']['lang']}"]
            if r["meta"].get("tag"):
                keys.append(f"tag:{r['meta']['tag']}")
            for key in keys:
                stats[key][0] += ok_exact
                stats[key][1] += 1
            if ok_json:
                extra = [f for f in flight_calls(obj) if f not in flight_calls(gold)]
                if extra:
                    flips.append({"prompt": r["messages"][1]["content"], "gold": gold, "pred": pred, "extra": extra})
            if not ok_exact:
                fails.append({"prompt": r["messages"][1]["content"], "gold": gold, "pred": pred})

    n = len(rows)
    print(f"n={n}  avg_output_tokens={totals['tokens']/n:.1f}  parse_ok={totals['json']/n:.3f}  schema_valid={totals['schema']/n:.3f}  "
          f"exact_match={totals['exact']/n:.3f}")
    for k in sorted(stats):
        c, t = stats[k]
        print(f"  {k:<22} {c/t:.3f}  ({c}/{t})")
    print(f"flight flips (a flight command the sentence did not ask for): {len(flips)} of {n}")
    for x in flips[:15]:
        print(f"    {x['prompt']!r} -> {x['pred']!r}")
    if a.strict:
        print(f"ACCEPTANCE {'PASSED' if not fails and not flips else 'FAILED'}: {len(fails)} misses, {len(flips)} flight flips, of {n}")
        for x in fails:
            print(f"    MISS {x['prompt']!r}: wanted {encode(x['gold']['calls'])!r}, got {x['pred']!r}")
    path = a.failures or str(Path(a.model).parent / "failures.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for x in fails:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"{len(fails)} failures -> {path}")
    if a.strict and (fails or flips):
        sys.exit(1)


if __name__ == "__main__":
    main()
