"""Command-line behaviour of `python -m ducale` that is not about a single prompt: the history file and the flags."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def run(args, stdin="/quit\n", home=None):
    with tempfile.TemporaryDirectory() as tmp:
        home = home or tmp
        env = dict(os.environ, HOME=home, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=ROOT)
        for var in ("DRONE_LLM", "DRONE_MAVLINK", "DRONE_CAMERA_URL"):
            env.pop(var, None)
        return subprocess.run([sys.executable, "-m", "ducale"] + args, input=stdin, capture_output=True, text=True,
                              env=env, timeout=60)


class TerminalTitle(unittest.TestCase):
    def test_the_tab_is_named_ducale_on_a_terminal_and_nothing_is_written_to_a_pipe(self):
        import io
        from ducale.__main__ import set_terminal_title

        class Tty(io.StringIO):
            def isatty(self):
                return True
        tty, pipe = Tty(), io.StringIO()
        set_terminal_title("ducale", tty)
        set_terminal_title("ducale", pipe)
        self.assertEqual(tty.getvalue(), "\x1b]0;ducale\x07")
        self.assertEqual(pipe.getvalue(), "")                      # piped output (tests, scripts) stays clean


class Cli(unittest.TestCase):
    def test_the_history_file_is_ducale_history_and_the_old_one_is_migrated_once(self):
        with tempfile.TemporaryDirectory() as home:
            open(os.path.join(home, ".drone_exec_history"), "w").write("zoom 2\ntake off\n")
            self.assertEqual(run(["--dry-run", "--llm", "none"], home=home).returncode, 0)
            new = os.path.join(home, ".ducale_history")
            self.assertIn("take off", open(new).read())
            self.assertTrue(os.path.exists(os.path.join(home, ".drone_exec_history")))      # the old file is left alone
            open(new, "w").write("only this\n")                                              # never overwritten afterwards
            run(["--dry-run", "--llm", "none"], home=home)
            self.assertNotIn("zoom 2", open(new).read())

    def test_no_camera_cannot_be_combined_with_a_camera_or_with_no_drone(self):
        for args in (["--no-camera", "--camera", "http://127.0.0.1:8080"], ["--no-camera", "--no-drone"]):
            r = run(args + ["--llm", "none"])
            self.assertEqual(r.returncode, 2, args)
            self.assertIn("--no-camera", r.stderr)

    def test_bare_ducale_with_no_simulator_starts_quickly_and_says_what_is_missing(self):
        import time
        try:
            import pymavlink  # noqa: F401
        except ImportError:
            self.skipTest("pymavlink is not installed")
        t = time.time()
        r = run(["--no-camera", "--connect", "udpin:0.0.0.0:14599", "--connect-timeout", "1", "--llm", "none"], stdin='{"calls":[{"fn":"land","args":{}}]}\n/quit\n')
        self.assertLess(time.time() - t, 8)
        self.assertEqual(r.returncode, 0)
        self.assertIn("drone: none", r.stdout)
        self.assertIn("no drone connected", r.stdout)

    def test_manual_flag_asks_before_a_flight_action(self):
        take = '{"calls":[{"fn":"takeoff","args":{"alt_m":10}}]}\n'
        no = run(["--dry-run", "--manual", "--llm", "none"], stdin=take + "n\n/quit\n")
        self.assertIn("run it? [y/N]", no.stdout)
        self.assertIn("cancelled: nothing was run", no.stdout)
        self.assertNotIn("MAV_CMD_NAV_TAKEOFF", no.stdout)
        yes = run(["--dry-run", "--manual", "--llm", "none"], stdin=take + "y\n/quit\n")
        self.assertIn("MAV_CMD_NAV_TAKEOFF", yes.stdout)

    def test_the_header_names_the_lora_version_and_never_a_url(self):
        from ducale.__main__ import model_label

        class Served:
            run = "qwen05_v9"                                        # what the Jetson's server reports on /llm/health
        self.assertEqual(model_label("local", "models/runs/qwen05_v9/merged"), "Qwen2.5-0.5B LoRA v9")
        self.assertEqual(model_label("thor", "runs/qwen05_v10/merged"), "Qwen2.5-0.5B LoRA v10 on thor")
        self.assertEqual(model_label("http://127.0.0.1:8091", "x", Served()), "Qwen2.5-0.5B LoRA v9")
        self.assertNotIn("http", model_label("http://127.0.0.1:8091", "x", object()))

        class Old:
            run = "models"                                           # the Jetson's older server reported its parent folder
        self.assertEqual(model_label("http://127.0.0.1:8091", "x", Old()), "Qwen2.5-0.5B LoRA")
        self.assertEqual(model_label("none", "x"), "no model (JSON only)")

    def test_the_banner_says_when_there_is_no_camera(self):
        self.assertIn("ready (dry-run, no camera)", run(["--dry-run", "--no-camera", "--llm", "none"]).stdout)
        self.assertIn("ready (dry-run)", run(["--dry-run", "--llm", "none"]).stdout)


if __name__ == "__main__":
    unittest.main()


class PlainPlanChanged(unittest.TestCase):
    def test_the_plain_prompt_says_which_steps_were_added(self):
        import contextlib
        import io
        from ducale import __main__ as cli
        from ducale.events import PlanChanged
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.render(PlanChanged(2, ["look in the whole field of view", "detect 'the beer' in the whole view"]))
        self.assertEqual(out.getvalue(), "  plan, added: look in the whole field of view -> detect 'the beer' in the whole view\n")
