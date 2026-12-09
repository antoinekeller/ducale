import os
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def snippet():
    """The block of the remote apply script that maps a ducale restart onto drone-ai in the one-process layout."""
    src = open(os.path.join(ROOT, "scripts/deploy.sh")).read()
    start = src.index("# one-process layout")
    return src[start:src.index("\nfi\n", start) + 4]


def run(unit_text):
    script = f'''
declare -A restart
restart[ducale]=1
systemctl() {{ if [ "$1" = cat ]; then printf '%s\\n' "$FAKE_UNIT"; fi; }}
{snippet()}
echo "restart: ${{!restart[@]}}"
'''
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={**os.environ, "FAKE_UNIT": unit_text})
    return r.stdout


class DeployOneProcess(unittest.TestCase):
    def test_a_qwen_deploy_restarts_drone_ai_not_ducale_when_the_model_is_in_drone_ai(self):
        out = run("ExecStart=/x/python3 drone_ai_server.py --no-llm --qwen-models /home/nano/drone-ai/models")
        self.assertIn("restart: drone-ai", out)
        self.assertNotIn("ducale", out.split("restart:")[1])

    def test_in_the_two_process_layout_ducale_is_restarted_as_before(self):
        out = run("ExecStart=/x/python3 drone_ai_server.py --no-llm")
        self.assertIn("restart: ducale", out)


if __name__ == "__main__":
    unittest.main()
