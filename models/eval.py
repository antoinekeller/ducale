"""Evaluate a model on the held-out test split (unseen phrasings).

Greedy decoding; reports JSON validity, schema validity, and exact match
(numbers compared with a 0.011 tolerance), broken down by function and language.

Usage: python eval.py --model runs/qwen05/merged [--data data/test.jsonl] [--limit N]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the ducale package (command language): the repo root, or beside these scripts on the GPU box

from ducale.language import decode, validate_calls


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--failures", default="")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]

    stats = defaultdict(lambda: [0, 0])  # key -> [correct, total]
    totals = {"json": 0, "schema": 0, "exact": 0, "tokens": 0}
    fails = []
    for i in range(0, len(rows), a.batch):
        chunk = rows[i : i + a.batch]
        texts = [tok.apply_chat_template(r["messages"][:2], add_generation_prompt=True, tokenize=False)
                 for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=80, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for r, o in zip(chunk, out):
            pred = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            gold = decode(r["messages"][2]["content"])
            ok_json = ok_schema = ok_exact = False
            try:
                obj = decode(pred)
                ok_json = True
                ok_schema = not validate_calls(obj)
                ok_exact = ok_schema and same(obj, gold)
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
            if not ok_exact:
                fails.append({"prompt": r["messages"][1]["content"], "gold": gold, "pred": pred})

    n = len(rows)
    print(f"n={n}  avg_output_tokens={totals['tokens']/n:.1f}  parse_ok={totals['json']/n:.3f}  schema_valid={totals['schema']/n:.3f}  "
          f"exact_match={totals['exact']/n:.3f}")
    for k in sorted(stats):
        c, t = stats[k]
        print(f"  {k:<22} {c/t:.3f}  ({c}/{t})")
    path = a.failures or str(Path(a.model).parent / "failures.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for x in fails:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"{len(fails)} failures -> {path}")


if __name__ == "__main__":
    main()
