"""platform/jetson/boot/one-process.sh with a fake systemctl and a copy of the unit; and the guards of drone_ai_server.py's one-process mode."""
import os
import re
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SCRIPT = os.path.join(ROOT, "platform", "jetson", "boot", "one-process.sh")
UNIT = os.path.join(ROOT, "platform", "jetson", "services", "drone-ai", "drone-ai.service")
SERVER = os.path.join(ROOT, "platform", "jetson", "services", "drone-ai", "drone_ai_server.py")


class OneProcess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.log = os.path.join(self.tmp, "calls")
        fake = os.path.join(self.tmp, "systemctl")
        with open(fake, "w") as f:
            f.write('#!/bin/sh\necho "$@" >> %s\n[ "$1" = is-enabled ] && echo enabled\nexit 0\n' % self.log)
        os.chmod(fake, 0o755)
        self.env = dict(os.environ, UNIT_FILE=UNIT, DROPIN_DIR=os.path.join(self.tmp, "drone-ai.service.d"), SYSTEMCTL=fake, QWEN_MODELS="/models")
        self.dropin = os.path.join(self.env["DROPIN_DIR"], "one-process.conf")

    def run_script(self, *args):
        return subprocess.run(["bash", SCRIPT, *args], env=self.env, capture_output=True, text=True)

    def calls(self):
        return open(self.log).read().splitlines() if os.path.exists(self.log) else []

    def test_on_adds_qwen_models_to_the_installed_exec_start_and_disables_ducale(self):
        r = self.run_script("on")
        self.assertEqual(r.returncode, 0, r.stderr)
        text = open(self.dropin).read()
        orig = [l for l in open(UNIT).read().splitlines() if l.startswith("ExecStart=")][0]
        self.assertEqual(text, "[Service]\nExecStart=\n" + orig + " --qwen-models /models\n")      # the empty ExecStart= resets the unit's own
        self.assertIn("--no-llm", text)                                                              # the installed unit keeps passing it (the server accepts and ignores it)
        self.assertIn("disable ducale.service", self.calls())
        self.assertIn("daemon-reload", self.calls())
        self.assertNotIn("restart drone-ai.service", self.calls())                                # not without --now

    def test_now_restarts_the_services_and_off_undoes_everything(self):
        self.run_script("on", "--now")
        self.assertIn("stop ducale.service", self.calls())
        self.assertIn("restart drone-ai.service", self.calls())
        open(self.log, "w").close()
        r = self.run_script("off", "--now")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(self.dropin))
        self.assertIn("enable ducale.service", self.calls())
        self.assertIn("start ducale.service", self.calls())

    def test_status_says_which_layout_is_on(self):
        self.assertIn("off", self.run_script("status").stdout)
        self.run_script("on")
        self.assertIn("one process: on", self.run_script("status").stdout)

    def test_it_refuses_a_unit_that_is_not_the_vlm_only_one(self):
        bad = os.path.join(self.tmp, "bad.service")
        with open(bad, "w") as f:
            f.write("[Service]\nExecStart=/usr/bin/python3 drone_ai_server.py\n")
        self.env["UNIT_FILE"] = bad
        r = self.run_script("on")
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(os.path.exists(self.dropin))


class NoWallClockDurations(unittest.TestCase):
    """The Jetson's clock is set by clock-sync a minute into the boot (it jumped 113 min on 12-06 and 44 h on 12-08): a duration measured with time.time() across that is garbage
    ("model skeleton built on meta in 159358.5s"). Durations use time.monotonic(); the wall clock is only for timestamps."""
    FILES = ["platform/jetson/services/drone-ai/drone_ai_server.py", "platform/jetson/services/drone-ai/int8_loader.py",
             "ducale/qwen_server.py", "platform/jetson/services/vision-api/vision-api.py"]

    def test_no_duration_is_taken_from_the_wall_clock(self):
        for f in self.FILES:
            for n, line in enumerate(open(os.path.join(ROOT, f)).read().splitlines(), 1):
                code = line.split("#")[0]
                if re.search(r"time\.time\(\)\s*-", code) and "started" not in code:           # the one allowed: the wall-clock fallback for an older server's status file
                    self.fail(f"{f}:{n}: a duration from time.time(): {line.strip()}")
                if re.search(r"\bt\w*\s*=\s*time\.time\(\)", code) and not code.strip().startswith("T0"):
                    self.fail(f"{f}:{n}: a start time from time.time(): {line.strip()}")

    def test_the_server_writes_the_monotonic_start_for_the_vision_api(self):
        src = open(os.path.join(ROOT, self.FILES[0])).read()
        self.assertIn('"started_mono": T0M', src)


class ServerGuards(unittest.TestCase):
    def test_the_one_process_mode_waits_for_qwen_before_the_cuda_graph(self):
        src = open(SERVER).read()
        self.assertNotIn('llm_generate', src)                                                      # the older in-process bf16 Qwen path is gone
        self.assertLess(src.index("qwen_warmed.wait("), src.index('set_status("warming_up")'))     # no GPU work from the Qwen thread during the VLM warm-up (graph capture)
        # Qwen's first generation (the CUDA graph capture) starts only when the VLM thread has finished loading and is waiting for it
        self.assertIn("warm_after=vlm_idle", src)
        self.assertLess(src.index("vlm = load_moondream_int8("), src.index("vlm_idle.set()"))
        self.assertLess(src.index("vlm_idle.set()"), src.index("qwen_warmed.wait("))
        self.assertLess(src.index('set_status("ready")'), src.index("qwen_gate.set()"))            # /llm is served only once the VLM is ready
        self.assertLess(src.index("import transformers"), src.index("threading.Thread(target=_start_qwen"))   # transformers is imported once, before the thread
        self.assertIn("on_skeleton=start_qwen_once", src)                                          # Qwen starts when the VLM skeleton is built, not at the same time as it

    def test_the_loader_calls_on_skeleton_after_the_model_is_built_and_before_the_weights_stream(self):
        src = open(os.path.join(os.path.dirname(SERVER), "int8_loader.py")).read()
        call = src.index("\n        on_skeleton()\n")                                         # the call itself, not the docstring
        self.assertLess(src.index("from_config(config"), call)
        self.assertLess(src.index("swapped for int8 shells"), call)
        self.assertLess(call, src.index("safe_open(f"))


class WarmupPicture(unittest.TestCase):
    """The VLM warm-up used /tmp/latest.jpg, written by the video service later than the VLM starts (so it often ran on noise). It is a fixed picture now."""

    def test_the_warmup_picture_is_a_1280x720_jpeg_shipped_with_the_server(self):
        from PIL import Image
        path = os.path.join(os.path.dirname(SERVER), "warmup.jpg")
        im = Image.open(path)
        self.assertEqual((im.format, im.size), ("JPEG", (1280, 720)))                 # the size the vision API's snapshots have

    def test_the_server_defaults_to_that_picture_and_the_deploy_installs_it(self):
        src = open(SERVER).read()
        self.assertIn('os.path.join(os.path.dirname(os.path.abspath(__file__)), "warmup.jpg")', src)
        self.assertNotIn("latest.jpg", src)
        manifest = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts/manifest.sh")).read()
        self.assertIn("ai|platform/jetson/services/drone-ai/warmup.jpg|/home/nano/drone-ai/warmup.jpg", manifest)


if __name__ == "__main__":
    unittest.main()
