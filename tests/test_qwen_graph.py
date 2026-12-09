import os
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models/runs/qwen05_v21/merged")
try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    torch, CUDA = None, False

PROMPTS = ["go forward 10 m", "take off", "describe", "zoom on the car", "land", "go up 5 m and turn right 90 degrees", "avance de 10 m"]


@unittest.skipUnless(CUDA and os.path.isdir(MODEL), "needs a CUDA GPU and the trained model (models/runs/qwen05_v21/merged)")
class GraphMatchesGenerate(unittest.TestCase):
    """The graph must give exactly the answers generate() gives (greedy), or the speed-up is not allowed."""

    @classmethod
    def setUpClass(cls):
        from ducale.backends import LocalModel
        cls.model = LocalModel(MODEL)

    def test_the_graph_is_on_and_gives_the_same_answers_as_generate(self):
        m = self.model
        self.assertIsNotNone(m.graph)
        graph_out = [m.translate(p) for p in PROMPTS]
        self.assertTrue(m.graph.graph is not None and not m.graph.broken)
        saved, m.graph = m.graph, None
        try:
            eager_out = [m.translate(p) for p in PROMPTS]
        finally:
            m.graph = saved
        self.assertEqual(graph_out, eager_out)

    def test_a_prompt_too_long_for_the_cache_falls_back_to_generate(self):
        m = self.model
        long = "go forward " + "very " * 400 + "far"
        ids = m.tok.apply_chat_template([{"role": "system", "content": m.system}, {"role": "user", "content": long}],
                                        add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(m.dev)
        self.assertGreater(ids.shape[1] + m.graph.max_new, m.graph.cache_len)
        self.assertIsNone(m.graph.generate(ids))
        self.assertIsInstance(m.translate(long), str)                 # generate() answered

    def test_a_graph_that_fails_is_given_up_and_generate_answers(self):
        m = self.model
        saved = m.graph
        from ducale.qwen_graph import GraphDecoder
        m.graph = GraphDecoder(m.model, saved.eos)
        try:
            with mock.patch.object(GraphDecoder, "_generate", side_effect=RuntimeError("capture failed")):
                out = m.translate("take off")
            self.assertTrue(m.graph.broken)
            self.assertEqual(out, "takeoff")
        finally:
            m.graph = saved

    def test_the_capture_does_not_break_another_thread_using_the_gpu(self):
        """One-process server (2026-12-09): Qwen captured its graph while the VLM thread streamed weights to the GPU; a global capture made
        the VLM's copy fail ('operation not permitted when stream is capturing') and the whole server died."""
        import threading
        import time
        from ducale.backends import LocalModel
        m = LocalModel(MODEL)
        stop, errors = threading.Event(), []

        def other_thread():
            src = torch.randn(4_000_000)
            while not stop.is_set():
                try:
                    torch.empty(1_000_000, device="cuda")
                    src.to("cuda")
                except Exception as e:
                    errors.append(str(e)[:80])
                    return

        t = threading.Thread(target=other_thread)
        t.start()
        time.sleep(0.2)
        try:
            out = m.translate("go forward 10 m")
        finally:
            stop.set()
            t.join()
        self.assertEqual(errors, [])
        self.assertFalse(m.graph.broken)
        self.assertEqual(out, "mv 10 0 0")

    def test_the_environment_switch_turns_it_off(self):
        from ducale.backends import LocalModel
        with mock.patch.dict(os.environ, {"DUCALE_QWEN_GRAPH": "0"}):
            self.assertIsNone(LocalModel(MODEL).graph)


if __name__ == "__main__":
    unittest.main()
