"""PyTorch (bf16) vs TensorRT end to end.

Pass 1 free-running greedy decoding: are the strings identical?
Pass 2 teacher forcing: the candidate replays the baseline's token path (its own logits are recorded, but the baseline's
       token is fed back), so logits are compared on the same context at every step and a single near-tie flip does
       not hide everything after it.
`--control` replaces the candidate with PyTorch itself using another SDPA kernel: the disagreement of torch with torch,
i.e. what "the same output" can mean in bf16.

    python compare_e2e.py PLAN_DIR|--control IMAGE [IMAGE ...]
"""
import sys
import time

import torch
from PIL import Image
from torch.nn.attention import sdpa_kernel, SDPBackend

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import GREEDY, QUESTIONS, load_model
from runtime import attach

control = sys.argv[1] == "--control"
paths = sys.argv[2:]
m = load_model()
mod = sys.modules[type(m).__module__]
images = {p: Image.open(p).convert("RGB") for p in paths}
ANSWER_ID = m.config.tokenizer.answer_id
real_lm_head = mod.lm_head


class Spy:
    """Wraps moondream's module-level lm_head: records the logits of every call (the prompt prefill, then every decode
    step) and, when `force` holds the baseline's tokens, makes the generation loop follow them."""
    def __init__(self):
        self.logits, self.force, self.calls = [], None, 0

    def __call__(self, hidden, w):
        logits = real_lm_head(hidden, w)
        self.logits.append(logits.detach().float().cpu()[0])
        if self.force is not None and self.calls < len(self.force):
            forced = logits.clone()
            forced[:, self.force[self.calls]] = logits.max() + 1000.0
            logits = forced
        self.calls += 1
        return logits

    def reset(self, force=None):
        self.logits, self.force, self.calls = [], force, 0


spy = Spy()
mod.lm_head = spy


def tasks():
    for p, img in images.items():
        for q in QUESTIONS:
            yield (p, q), lambda img=img, q=q: m.query(img, q, settings=GREEDY)["answer"]
        yield (p, "caption"), lambda img=img: m.caption(img, length="normal", settings=GREEDY)["caption"]


def path_of(logits):
    """token chosen after each lm_head call: argmax, with the 'answer' token masked after the first call (as the loop does)."""
    out = []
    for i, l in enumerate(logits):
        l = l.clone()
        if i:
            l[ANSWER_ID] = float("-inf")
        out.append(int(l.argmax()))
    return out


def run_all(force=None, kernel=None):
    res = {}
    for key, fn in tasks():
        spy.reset(None if force is None else force[key])
        if kernel is None:
            ans = fn()
        else:
            with sdpa_kernel(kernel):
                ans = fn()
        res[key] = (ans, list(spy.logits))
    return res


def detect_point():
    out = {}
    for p, img in images.items():
        spy.reset()
        out[(p, "detect")] = str(m.detect(img, "person"))
        out[(p, "point")] = str(m.point(img, "person"))
    return out


def timed(f):
    torch.cuda.synchronize(); t = time.time(); r = f(); torch.cuda.synchronize(); return r, time.time() - t


base, t_base = timed(run_all)
base_dp = detect_point()
paths_ = {k: path_of(v[1]) for k, v in base.items()}

if control:
    free, _ = timed(lambda: run_all(kernel=SDPBackend.MATH))
    forced, _ = timed(lambda: run_all(force=paths_, kernel=SDPBackend.MATH))
    cand_dp = None
    label = "torch (math SDPA)"
else:
    attach(m, sys.argv[1])
    free, t_cand = timed(run_all)
    forced, _ = timed(lambda: run_all(force=paths_))
    cand_dp = detect_point()
    label = "TensorRT"

same = flips = tokens = 0
rows = []
for key in base:
    a, la = base[key]
    b = free[key][0]
    fl = forced[key][1]
    n = min(len(la), len(fl))
    p = paths_[key]
    top1 = [int(fl[i].argmax() != la[i].argmax()) if i == 0 else int(torch.where(torch.arange(len(fl[i])) == ANSWER_ID, float("-inf"), fl[i]).argmax() != p[i]) for i in range(n)]
    top5 = [la[i].topk(5).indices for i in range(n)]
    dl = max([float((fl[i][top5[i]] - la[i][top5[i]]).abs().max()) for i in range(n)] or [0.0])
    # margin of the baseline where the candidate disagrees
    marg = [float(la[i].topk(2).values.diff().abs()) for i in range(n) if top1[i]]
    same += a == b; flips += sum(top1); tokens += n
    rows.append((key, a == b, n, sum(top1), dl, marg))
    print(f"{'SAME' if a == b else 'DIFF'} {key[0].split('/')[-1]:12s} {key[1][:30]:30s} tokens={n:3d} flips={sum(top1)} "
          f"max|dlogit| (top5)={dl:.3f}" + (f" margin at flip={marg}" if marg else ""))
    if a != b:
        print(f"      baseline : {a!r}\n      {label}: {b!r}")
if cand_dp is not None:
    for k in base_dp:
        print(("SAME" if base_dp[k] == cand_dp[k] else "DIFF"), k[0].split("/")[-1], k[1], "" if base_dp[k] == cand_dp[k] else f"\n      {base_dp[k]}\n      {cand_dp[k]}")
print(f"\n{label} vs torch default: identical strings {same}/{len(base)}; teacher-forced top-1 flips {flips}/{tokens} tokens "
      f"({100*flips/max(tokens,1):.2f}%); largest top-5 logit difference {max(r[4] for r in rows):.3f}")
