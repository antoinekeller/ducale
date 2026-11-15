"""decode_graph.enable with a fake model: the replay gives what the eager step gives, falls back on other shapes, and the
outputs it hands out are not overwritten by the next replay. Needs a CUDA GPU (skipped without)."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "platform", "jetson", "services", "drone-ai"))

try:
    import torch
    HAVE_CUDA = torch.cuda.is_available()
except ImportError:                                           # pragma: no cover
    HAVE_CUDA = False


@unittest.skipUnless(HAVE_CUDA, "needs a CUDA GPU")
class DecodeGraph(unittest.TestCase):
    DIM, CTX = 64, 128

    def model(self):
        """a decode step that depends on its inputs and on a cache it updates in place, like the real one"""
        torch.manual_seed(0)
        w = torch.randn(self.DIM, self.DIM, device="cuda", dtype=torch.bfloat16)
        cache = torch.zeros(self.CTX, self.DIM, device="cuda", dtype=torch.bfloat16)
        calls = []

        def step(x, mask, pos_ids, lora):
            calls.append(1)
            cache[pos_ids] = x[0].to(cache.dtype)                                              # an in-place write at a device-side index
            seen = (cache.float() * mask.reshape(-1, 1).float()).sum(0, keepdim=True)
            hidden = (x[0].float() @ w.float() + seen).to(torch.bfloat16).reshape(1, 1, -1)
            return hidden[0] * 2, hidden

        m = types.SimpleNamespace(_decode_one_tok=step, config=types.SimpleNamespace(
            text=types.SimpleNamespace(dim=self.DIM, max_context=self.CTX)))
        return m, cache, calls

    def inputs(self, pos):
        x = torch.randn(1, 1, self.DIM, device="cuda", dtype=torch.bfloat16)
        mask = torch.zeros(1, 1, self.CTX, device="cuda", dtype=torch.bool)
        mask[..., : pos + 1] = True
        return x, mask, torch.tensor([pos], device="cuda", dtype=torch.long)

    def test_replay_equals_eager_and_outputs_are_not_aliased(self):
        import decode_graph
        torch.manual_seed(1)
        steps = [self.inputs(p) for p in range(5)]
        ref_model, ref_cache, _ = self.model()
        want = [ref_model._decode_one_tok(*s, None) for s in steps]
        m, cache, _ = self.model()
        decode_graph.enable(m, log=lambda *a: None)
        got = [m._decode_one_tok(*s, None) for s in steps]                     # every result kept: replays must not overwrite them
        for (wl, wh), (gl, gh) in zip(want, got):
            self.assertTrue(torch.equal(wl, gl) and torch.equal(wh, gh))
        self.assertTrue(torch.equal(ref_cache, cache))                         # the cache writes happened on replay too
        self.assertIsNot(got[0][0], got[1][0])

    def test_other_shapes_and_lora_run_eagerly_and_enable_is_idempotent(self):
        import decode_graph
        m, _, calls = self.model()
        decode_graph.enable(m, log=lambda *a: None)
        first = m._decode_one_tok
        decode_graph.enable(m, log=lambda *a: None)
        self.assertIs(m._decode_one_tok, first)
        x, mask, pos = self.inputs(3)
        m._decode_one_tok(x, mask, pos, None)                                  # captures (eager warm-ups + the capture run)
        n = len(calls)
        m._decode_one_tok(x, mask, pos, "lora")                                # a LoRA variant: eager, one call
        self.assertEqual(len(calls), n + 1)
        m._decode_one_tok(x.float(), mask, pos, None)                          # another dtype: eager (no graph replay)
        self.assertEqual(len(calls), n + 2)


if __name__ == "__main__":
    unittest.main()
