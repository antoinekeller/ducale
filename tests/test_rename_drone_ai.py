"""platform/jetson/boot/rename-drone-ai.sh (vlm-server.service -> drone-ai.service) in a fake /etc/systemd/system with a fake systemctl; and that the repo no longer uses the old unit name."""
import os
import re
import subprocess
import subprocess as sp
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SCRIPT = os.path.join(ROOT, "platform", "jetson", "boot", "rename-drone-ai.sh")
NEW_UNIT = os.path.join(ROOT, "platform", "jetson", "services", "drone-ai", "drone-ai.service")


class Rename(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.sysd, self.bin = os.path.join(self.tmp, "systemd"), os.path.join(self.tmp, "bin")
        os.makedirs(self.sysd)
        os.makedirs(self.bin)
        self.log = os.path.join(self.tmp, "calls")
        self.active = "active"
        self.write("vlm-server.service", "[Service]\nExecStart=/x/python drone_ai_server.py --no-llm\n")
        os.makedirs(os.path.join(self.sysd, "vlm-server.service.d"))
        self.write("vlm-server.service.d/one-process.conf", "[Service]\nExecStart=\nExecStart=/x/python drone_ai_server.py --no-llm --qwen-models /m\n")
        self.write("ducale.service", "After=network.target vlm-server.service\n# skipped when vlm-server is not running\n")
        self.write("vision-api.service", "After=network.target video-streaming.service vlm-server.service\n")
        self.bin_write("wait-for-vlm", "systemctl is-active --quiet vlm-server || exit 0\n")
        self.bin_write("ducale", "systemctl cat vlm-server.service | grep -q -e '--qwen-models'\n# the old vlm-server.py is not a unit\n")

    def write(self, name, text):
        with open(os.path.join(self.sysd, name), "w") as f:
            f.write(text)

    def bin_write(self, name, text):
        with open(os.path.join(self.bin, name), "w") as f:
            f.write(text)

    def run_script(self, active="active"):
        fake = os.path.join(self.tmp, "systemctl")
        with open(fake, "w") as f:
            f.write('#!/bin/sh\necho "$@" >> %s\n[ "$1" = is-active ] && echo %s\nexit 0\n' % (self.log, active))
        os.chmod(fake, 0o755)
        env = dict(os.environ, SYSTEMD_DIR=self.sysd, BIN_DIR=self.bin, SYSTEMCTL=fake)
        return sp.run(["bash", SCRIPT, NEW_UNIT], env=env, capture_output=True, text=True)

    def calls(self):
        return open(self.log).read().splitlines() if os.path.exists(self.log) else []

    def test_the_old_unit_is_stopped_before_the_new_one_exists_and_started_again_after(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = [c for c in self.calls() if not c.startswith("is-active")]
        self.assertEqual(calls, ["stop vlm-server.service", "disable vlm-server.service", "daemon-reload", "enable drone-ai.service", "start drone-ai.service"])
        self.assertTrue(os.path.exists(os.path.join(self.sysd, "drone-ai.service")))
        self.assertFalse(os.path.exists(os.path.join(self.sysd, "vlm-server.service")))                  # nothing left that systemd would load
        self.assertTrue(os.path.exists(os.path.join(self.sysd, "vlm-server.service.replaced.bak")))
        self.assertEqual(open(os.path.join(self.sysd, "drone-ai.service")).read(), open(NEW_UNIT).read())

    def test_the_one_process_drop_in_follows_the_unit(self):
        self.run_script()
        self.assertFalse(os.path.exists(os.path.join(self.sysd, "vlm-server.service.d")))
        self.assertIn("--qwen-models /m", open(os.path.join(self.sysd, "drone-ai.service.d", "one-process.conf")).read())

    def test_the_files_that_name_the_unit_are_renamed_and_the_old_script_name_is_not_touched(self):
        self.run_script()
        self.assertEqual(open(os.path.join(self.sysd, "ducale.service")).read(), "After=network.target drone-ai.service\n# skipped when drone-ai is not running\n")
        self.assertIn("drone-ai.service", open(os.path.join(self.sysd, "vision-api.service")).read())
        self.assertEqual(open(os.path.join(self.bin, "wait-for-vlm")).read(), "systemctl is-active --quiet drone-ai || exit 0\n")
        launcher = open(os.path.join(self.bin, "ducale")).read()
        self.assertIn("systemctl cat drone-ai.service", launcher)
        self.assertIn("the old vlm-server.py is not a unit", launcher)

    def test_a_server_that_was_not_running_is_not_started(self):
        self.run_script(active="inactive")
        self.assertNotIn("start drone-ai.service", self.calls())
        self.assertIn("enable drone-ai.service", self.calls())

    def test_running_it_again_does_nothing(self):
        self.run_script()
        open(self.log, "w").close()
        r = self.run_script()
        self.assertEqual(r.returncode, 0)
        self.assertIn("already migrated", r.stdout)
        self.assertEqual(self.calls(), [])


class NoOldName(unittest.TestCase):
    def test_the_repo_names_the_unit_drone_ai_service_everywhere(self):
        """vlm-server.py (the old fp16 script) and the historical .fp16.bak file name are the only things still called vlm-server."""
        out = sp.run("grep -rIn 'vlm-server' --exclude-dir=.git --exclude-dir=.venv --exclude-dir=mavlink --exclude-dir=20261128 --exclude-dir=__pycache__ .",
                     shell=True, cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        allowed = re.compile(r"vlm-server\.py|vlm-server\.service\.fp16\.bak")
        allowed_files = ("tests/test_rename_drone_ai.py", "platform/jetson/boot/rename-drone-ai.sh", "docs/drone-ai.md", "docs/backlog.md", "platform/jetson/README.md")   # the migration itself and the history of the rename
        bad = [l for l in out if not allowed.sub("", l) .count("vlm-server") == 0 and not l.lstrip("./").startswith(allowed_files)]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
