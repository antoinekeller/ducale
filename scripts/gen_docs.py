#!/usr/bin/env python3
"""Regenerate the parts of the docs that come from the code (run from the repo root: `make docs`).

  python3 scripts/gen_docs.py           rewrite them
  python3 scripts/gen_docs.py --check   exit 1 if a file is out of date (tests/test_registry.py does the same check)

A generated block sits between <!-- NAME:begin --> and <!-- NAME:end --> markers; everything outside is hand-written.
"""
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale.registry import markdown_table  # noqa: E402

BLOCKS = [("docs/ducale.md", "tools", markdown_table)]


def block(text, name):
    m = re.search(rf"(<!-- {name}:begin -->\n)(.*?)(\n<!-- {name}:end -->)", text, re.S)
    if not m:
        sys.exit(f"markers for {name!r} not found")
    return m


def main(check):
    stale = []
    for path, name, make in BLOCKS:
        full = os.path.join(ROOT, path)
        text = open(full, encoding="utf-8").read()
        m = block(text, name)
        want = make()
        if m.group(2) != want:
            stale.append(path)
            if not check:
                open(full, "w", encoding="utf-8").write(text[:m.start(2)] + want + text[m.end(2):])
    for path in stale:
        print(("out of date: " if check else "rewrote ") + path)
    return 1 if check and stale else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
