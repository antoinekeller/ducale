"""platform/jetson/services/ducale/wait-for-vlm: Qwen starts loading once the VLM has its weights ("warming_up"), not before, and never waits forever."""
import json
import os
import subprocess
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "platform", "jetson", "services", "ducale", "wait-for-vlm")


class WaitForVlm(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.status = os.path.join(self.tmp, "status.json")
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.bin)
        self.set_service(True)

    def set_service(self, running):
        with open(os.path.join(self.bin, "systemctl"), "w") as f:
            f.write("#!/bin/sh\nexit %d\n" % (0 if running else 3))
        os.chmod(os.path.join(self.bin, "systemctl"), 0o755)

    def run_script(self, state, **env):
        if state is not None:
            with open(self.status, "w") as f:
                json.dump({"state": state, "pid": 1}, f)
        e = dict(os.environ, PATH=self.bin + ":" + os.environ["PATH"], VLM_STATUS=self.status, VLM_WAIT_TRIES="3", VLM_WAIT_STEP="0.2", **env)
        t = time.time()
        r = subprocess.run(["bash", SCRIPT], env=e, capture_output=True, timeout=10)
        return r.returncode, time.time() - t

    def test_it_goes_on_as_soon_as_the_weights_are_loaded(self):
        for state in ("warming_up", "ready"):
            rc, took = self.run_script(state)
            self.assertEqual(rc, 0)
            self.assertLess(took, 0.15, state)

    def test_it_keeps_waiting_while_the_weights_are_loading_and_then_gives_up(self):
        for state in ("loading", "failed", None):
            if state is None and os.path.exists(self.status):
                os.remove(self.status)
            rc, took = self.run_script(state)
            self.assertEqual(rc, 0)                                   # never blocks ducale's model for good
            self.assertGreaterEqual(took, 0.5, state)                 # 3 tries x 0.2 s

    def test_it_can_be_told_to_wait_for_ready_only(self):
        rc, took = self.run_script("warming_up", VLM_WAIT_FOR="ready")
        self.assertGreaterEqual(took, 0.5)
        rc, took = self.run_script("ready", VLM_WAIT_FOR="ready")
        self.assertLess(took, 0.15)

    def test_nothing_to_wait_for_when_the_vlm_service_is_not_running(self):
        self.set_service(False)
        rc, took = self.run_script("loading")
        self.assertEqual(rc, 0)
        self.assertLess(took, 0.15)


if __name__ == "__main__":
    unittest.main()
