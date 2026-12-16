"""The model helper process: READY, then one OUT: line per prompt; a worker that dies says why instead of hanging."""
import os
import sys
import unittest
from unittest import mock

from ducale.qwen.backends import ProcessModel, WorkerModel, make_model

GOOD = "import sys\nprint('loading noise')\nprint('READY', flush=True)\nfor l in sys.stdin: print('OUT:echo ' + l.strip(), flush=True)\n"
DIES_AT_START = "import sys\nsys.stderr.write('CUDA out of memory\\n')\nsys.exit(1)\n"
DIES_LATER = "print('READY', flush=True)\nimport sys\nsys.stdin.readline()\nsys.stderr.write('killed\\n')\nsys.exit(3)\n"


class Process(unittest.TestCase):
    def test_a_worker_answers_line_by_line_and_is_stopped_on_close(self):
        m = ProcessModel([sys.executable, "-u", "-c", GOOD])
        self.assertEqual(m.translate("take off"), "echo take off")
        self.assertEqual(m.translate("two\nlines"), "echo two lines")           # a newline cannot split a prompt
        m.close()
        self.assertIsNotNone(m.p.poll())

    def test_a_worker_that_cannot_load_says_why(self):
        with self.assertRaises(RuntimeError) as cm:
            ProcessModel([sys.executable, "-u", "-c", DIES_AT_START])
        self.assertIn("did not start", str(cm.exception))
        self.assertIn("CUDA out of memory", str(cm.exception))

    def test_a_worker_that_dies_later_is_reported_not_waited_for(self):
        m = ProcessModel([sys.executable, "-u", "-c", DIES_LATER])
        with self.assertRaises(RuntimeError) as cm:
            m.translate("hello")
        self.assertIn("stopped", str(cm.exception))
        self.assertIn("killed", str(cm.exception))
        m.close()

    def test_local_uses_the_worker_when_a_model_python_is_set(self):
        with mock.patch.dict(os.environ, {"DUCALE_MODEL_PYTHON": "/some/python"}), \
                mock.patch("ducale.qwen.backends.WorkerModel") as worker, mock.patch("ducale.qwen.backends.LocalModel") as local:
            make_model("local", "/models/qwen05_v10")
            worker.assert_called_once_with("/some/python", "/models/qwen05_v10")
            local.assert_not_called()
        env = {k: v for k, v in os.environ.items() if k != "DUCALE_MODEL_PYTHON"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch("ducale.qwen.backends.LocalModel") as local:
            make_model("local", "/models/x")
            local.assert_called_once_with("/models/x")

    def test_the_worker_command_runs_the_worker_module_from_the_package_folder(self):
        with mock.patch("ducale.qwen.backends.ProcessModel.__init__", return_value=None) as init:
            WorkerModel("/vlm/env/bin/python3", "/models/qwen05_v10")
        cmd = init.call_args.args[0]
        self.assertEqual(cmd, ["/vlm/env/bin/python3", "-u", "-m", "ducale.qwen.worker", "/models/qwen05_v10"])
        self.assertTrue(os.path.isfile(os.path.join(init.call_args.kwargs["cwd"], "ducale", "qwen", "worker.py")))


if __name__ == "__main__":
    unittest.main()
