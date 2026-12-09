import importlib.util
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "platform/jetson/services/drone-ai/bench_qwen.py")


def load():
    spec = importlib.util.spec_from_file_location("bench_qwen", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)          # torch is imported inside main(): this works anywhere
    return m


class BenchQwen(unittest.TestCase):
    def test_summary_is_the_median_per_prompt_and_per_token(self):
        m = load()
        rows = [{"prompt": "a", "tokens": 4, "ms": 400.0}, {"prompt": "a", "tokens": 4, "ms": 440.0}, {"prompt": "a", "tokens": 4, "ms": 480.0}]
        s = m.summarise(rows)
        self.assertEqual((s["median_ms"], s["median_ms_per_token"], s["median_tokens"], s["n"]), (440.0, 110.0, 4, 3))
        self.assertEqual(m.summarise([]), {})

    def test_it_refuses_to_run_when_the_memory_is_short(self):
        """Two Qwens do not fit next to the VLM: the out-of-memory killer would take drone-ai, so the script stops first."""
        m = load()
        m.mem_available_mb = lambda: 900
        old = sys.argv
        sys.argv = ["bench_qwen.py"]
        try:
            with self.assertRaises(SystemExit) as cm:
                m.main()
        finally:
            sys.argv = old
        self.assertIn("stop drone-ai", str(cm.exception))

    def test_help_works_without_a_gpu(self):
        r = subprocess.run([sys.executable, PATH, "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("--modes", r.stdout)

    def test_it_is_in_the_bench_target(self):
        manifest = open(os.path.join(ROOT, "scripts/manifest.sh")).read()
        self.assertIn("bench|platform/jetson/services/drone-ai/bench_qwen.py|/home/nano/drone-ai/bench_qwen.py", manifest)


if __name__ == "__main__":
    unittest.main()
