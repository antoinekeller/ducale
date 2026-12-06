"""Int8Linear (platform/jetson/services/drone-ai/int8_loader.py): quantisation error and forward pass. Needs torch, skipped without it."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "platform", "jetson", "services", "drone-ai"))

try:
    import torch
    import torch.nn.functional as F
    from int8_loader import Int8Linear
except ImportError:                      # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class Int8(unittest.TestCase):
    def layer(self, out_f, in_f, bias):
        torch.manual_seed(0)
        w = torch.randn(out_f, in_f, dtype=torch.bfloat16)
        b = torch.randn(out_f, dtype=torch.bfloat16) if bias else None
        shell = Int8Linear(in_f, out_f, bias, torch.bfloat16)
        self.assertEqual(shell.q.device.type, "meta")           # an empty shell until the weight is streamed in
        shell.set_weight(w)
        if bias:
            shell.bias = torch.nn.Parameter(b, requires_grad=False)
        return shell, w, b

    def test_weight_error_is_half_a_quantisation_step_per_row(self):
        # 1030 rows: more than two 512-row chunks, so the chunk boundary is exercised
        shell, w, _ = self.layer(1030, 64, bias=False)
        self.assertEqual(shell.q.dtype, torch.int8)
        step = w.float().abs().amax(1, keepdim=True) / 127
        err = (shell.weight.float() - w.float()).abs()
        # half a step from rounding, plus the bf16 rounding of scale and product
        self.assertTrue(bool((err <= step * 0.51 + w.float().abs() * 0.01).all()))

    def test_the_chunk_size_does_not_change_the_result(self):
        torch.manual_seed(1)
        w = torch.randn(1030, 70, dtype=torch.bfloat16)
        a, b, c = (Int8Linear(70, 1030, False, torch.bfloat16) for _ in range(3))
        a.set_weight(w, rows=64)
        b.set_weight(w, rows=512)
        c.set_weight(w)                                          # the default
        self.assertTrue(torch.equal(a.q, b.q) and torch.equal(a.q, c.q))
        self.assertTrue(torch.equal(a.scale, b.scale) and torch.equal(a.scale, c.scale))

    def test_forward_matches_the_dense_layer(self):
        shell, w, b = self.layer(48, 96, bias=True)
        x = torch.randn(3, 96, dtype=torch.bfloat16)
        want = F.linear(x, w, b).float()
        got = shell(x).float()
        self.assertLess(((got - want).norm() / want.norm()).item(), 0.02)

    def test_all_zero_row_does_not_divide_by_zero(self):
        shell = Int8Linear(8, 2, False, torch.bfloat16)
        w = torch.zeros(2, 8, dtype=torch.bfloat16)
        w[1] = 1.0
        shell.set_weight(w)
        self.assertTrue(bool(torch.isfinite(shell.weight.float()).all()))
        self.assertEqual(shell.weight[0].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
