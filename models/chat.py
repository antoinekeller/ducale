"""Interactive CLI: type a drone command, get the model's JSON back.

Usage:
  python chat.py [--model runs/qwen05_v22/merged]        # interactive (Ctrl-D or 'quit' to exit)
  python chat.py "go forward by 10m"                 # one-shot
  echo "land" | python chat.py                       # piped
"""
import argparse
import atexit
import os
import readline  # noqa: F401  (importing it enables arrow-key editing/history in input())
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the ducale package (command language): the repo root, or beside these scripts on the GPU box

from generate_dataset import SYSTEM
from ducale.commands import decode, validate_calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="*", help="one-shot prompt; omit for interactive mode")
    ap.add_argument("--model", default="runs/qwen05_v22/merged")
    ap.add_argument("--raw", action="store_true",
                    help="machine mode for ducale (ducale/__main__.py): print READY, then one 'OUT:<compact output>' line per stdin line")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()

    def run(text, stream=True):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True).to(dev)
        streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=192, do_sample=False,
                                 pad_token_id=tok.pad_token_id, streamer=streamer)
        raw = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if not stream:
            return raw
        dt = time.time() - t0
        try:
            errs = validate_calls(decode(raw))
            status = "valid" if not errs else "INVALID: " + "; ".join(errs)
        except ValueError as e:
            status = f"INVALID: {e}"
        print(f"  [{status}, {dt * 1000:.0f} ms]")

    if a.raw:
        print("READY", flush=True)
        for line in sys.stdin:
            if line.strip():
                print("OUT:" + run(line.strip(), stream=False), flush=True)
        return
    if a.prompt:
        run(" ".join(a.prompt))
        return
    tty = sys.stdin.isatty()
    hist = os.path.expanduser("~/.ducale_model_history")
    try:
        readline.read_history_file(hist)
    except OSError:
        pass
    readline.set_history_length(500)
    atexit.register(readline.write_history_file, hist)
    while True:
        try:
            line = input("> " if tty else "").strip()
        except EOFError:
            break
        if line.lower() in ("quit", "exit", "q"):
            break
        if line:
            run(line)


if __name__ == "__main__":
    main()
