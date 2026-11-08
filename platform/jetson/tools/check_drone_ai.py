#!/usr/bin/env python3
"""Smoke test of the running model server, from the Jetson (stdlib only): the Qwen endpoint, then the VLM health.

  python3 platform/jetson/tools/check_drone_ai.py [--llm http://127.0.0.1:8091] [--api http://127.0.0.1:8080]

Exit code 0 when every expected command came back and the VLM reports ready. The expected outputs are what the
current model (runs/qwen05_v10) answers; after a retrain a changed answer shows up here as a MISMATCH to look at,
not necessarily as a bug. Nothing here moves the camera or touches the vehicle.
"""
import argparse
import json
import sys
import time
import urllib.request

CASES = [
    ("Go forward by 10m", "mv 10 0 0"),
    ("avance de 5 metres", "mv 5 0 0"),
    ("décolle", "takeoff"),
    ("take off then zoom on the tree", "takeoff;zoomon the tree"),
    ("zoom x2", "zoom 2"),
    ("zoom out", "zoom 1"),
    ("zoom on the shoes", "zoomon the shoes"),
    ("zoom sur les fleurs", "zoomon the flowers"),
    ("what is my altitude", "q altitude"),
    ("hello 100m", "no scope"),
]


def get(url):
    return json.load(urllib.request.urlopen(url, timeout=10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="http://127.0.0.1:8091")
    ap.add_argument("--api", default="http://127.0.0.1:8080")
    a = ap.parse_args()
    bad = 0
    print(f"LLM health: {get(a.llm + '/llm/health')}")
    times = []
    for text, want in CASES:
        req = urllib.request.Request(a.llm + "/llm", data=json.dumps({"text": text}).encode(), method="POST")
        t = time.time()
        out = json.load(urllib.request.urlopen(req, timeout=60))["out"]
        times.append((time.time() - t) * 1000)
        ok = out == want
        bad += not ok
        print(f"  {'ok      ' if ok else 'MISMATCH'} {times[-1]:5.0f} ms  {text!r:36s} -> {out!r}" + ("" if ok else f"   (expected {want!r})"))
    times.sort()
    print(f"  median {times[len(times) // 2]:.0f} ms, max {times[-1]:.0f} ms")
    h = get(a.api + "/vlm/health")
    print(f"VLM health: state={h['vlm']['state']} socket={h['vlm_socket']} video_api={h['video_api']} ok={h['ok']}")
    bad += not h["ok"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
