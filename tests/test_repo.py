"""Repository consistency: what deploy.sh deploys matches what is in the tree."""
import os
import re
import subprocess
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def manifest():
    out = subprocess.run(
        ["bash", "-c", 'source scripts/manifest.sh; printf "%s\\n" "${MANIFEST[@]}"; '
                       'echo ---; for k in "${!RESTART[@]}"; do echo "$k=${RESTART[$k]}"; done'],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    i = out.index("---")
    entries = [tuple(l.split("|")) for l in out[:i]]
    restart = dict(l.split("=", 1) for l in out[i + 1:])
    return entries, restart


class Repo(unittest.TestCase):
    def test_every_manifest_source_exists_and_is_well_formed(self):
        entries, _ = manifest()
        self.assertGreater(len(entries), 10)
        for target, src, dest, mode, owner in entries:
            self.assertTrue(os.path.isfile(os.path.join(ROOT, src)), src)
            self.assertTrue(dest.startswith("/"), dest)
            self.assertRegex(mode, r"^[0-7]{3}$")
            self.assertIn(owner, ("root", "nano"))

    def test_every_unit_and_service_file_is_deployed(self):
        entries, _ = manifest()
        deployed = {e[1] for e in entries}
        for folder in ("platform/jetson/services", "platform/jetson/network", "ducale"):
            for dirpath, _, files in os.walk(os.path.join(ROOT, folder)):
                for f in files:
                    rel = os.path.relpath(os.path.join(dirpath, f), ROOT)
                    if f.endswith((".service", ".py", ".sh")) or f == "vlm" or f.endswith(".conf"):
                        self.assertIn(rel, deployed, f"{rel} is in the repo but never deployed")

    def test_destinations_are_unique(self):
        entries, _ = manifest()
        dests = [e[2] for e in entries]
        self.assertEqual(len(dests), len(set(dests)))

    def test_every_target_has_a_restart_entry_and_services_exist(self):
        entries, restart = manifest()
        units = {os.path.basename(e[2])[:-8] for e in entries if e[2].endswith(".service")}
        units |= {"systemd-journald"}              # a system unit: the "journal" target installs its config and restarts it
        for target in {e[0] for e in entries}:
            self.assertIn(target, restart, target)
        for target, services in restart.items():
            for svc in services.split():
                self.assertIn(svc, units, f"{target} restarts {svc} but no such unit is deployed")

    def test_the_server_holds_only_the_vlm_and_ducale_brings_its_own_model(self):
        out = subprocess.run(["bash", "-c", 'source scripts/manifest.sh; echo "$QWEN_RUN $MODEL_DIR"; echo "[${RESTART[model]}]"'],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(out[2], "[]")                               # copying the model restarts nothing
        with open(os.path.join(ROOT, "platform/jetson/services/drone-ai/vlm-server.service")) as f:
            unit = [l for l in f.read().splitlines() if l.startswith("ExecStart=")][0]
        self.assertIn("--no-llm", unit)                              # Qwen is loaded by ducale, not by the service
        self.assertNotIn("--llm-path", unit)
        with open(os.path.join(ROOT, "scripts/deploy.sh")) as f:
            deploy = f.read()
        self.assertIn("ai model qwen ducale", deploy)                # the model and its service are deployed by default
        self.assertIn("want ducale && ! want model", deploy)         # and always together with ducale
        self.assertIn("/current", deploy)                            # the run the launcher loads is written next to the model
        with open(os.path.join(ROOT, "ducale/bin/ducale")) as f:
            launcher = f.read()
        self.assertIn('models/current', launcher.replace('"$models/current"', "models/current"))
        self.assertIn("DUCALE_MODEL_PYTHON", launcher)
        self.assertNotIn("DRONE_LLM=\"${DRONE_LLM:-http://", launcher)  # no unconditional endpoint default: only when ducale.service is up
        self.assertIn("ActiveState --value ducale.service", launcher)

    def test_ducale_service_loads_the_model_once_after_the_vlm_and_restarts_only_on_its_own_target(self):
        with open(os.path.join(ROOT, "platform/jetson/services/ducale/ducale.service")) as f:
            unit = f.read()
        self.assertIn("After=network.target vlm-server.service", unit)
        self.assertIn("ExecStartPre=/home/nano/drone-ai/bin/wait-for-vlm", unit)     # the two big loads never overlap
        self.assertIn("-m ducale.qwen_server /home/nano/drone-ai/models --port 8091", unit)
        self.assertIn("/home/nano/vlm/env/bin/python3", unit)                        # the python that has torch
        self.assertIn("WantedBy=multi-user.target", unit)
        self.assertRegex(unit, r"TimeoutStartSec=(\d+)")
        wait = int(re.search(r"TimeoutStartSec=(\d+)", unit).group(1))
        with open(os.path.join(ROOT, "platform/jetson/services/ducale/wait-for-vlm")) as f:
            script = f.read()
        self.assertIn("VLM_WAIT_TRIES:-150", script)                                              # 150 x 2 s = 300 s, inside the start timeout
        self.assertGreater(wait, 300)
        self.assertTrue(os.access(os.path.join(ROOT, "platform/jetson/services/ducale/wait-for-vlm"), os.X_OK))
        out = subprocess.run(["bash", "-c", 'source scripts/manifest.sh; echo "[${RESTART[qwen]}] [${RESTART[ducale]}] [${RESTART[model]}]"'],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, "[ducale] [] []")               # only the qwen target restarts the model service

    def test_keepalive_is_bound_to_the_video_service(self):
        with open(os.path.join(ROOT, "platform/jetson/services/video-streaming/video-keepalive.service")) as f:
            unit = f.read()
        self.assertIn("BindsTo=video-streaming.service", unit)
        self.assertIn("After=video-streaming.service", unit)
        self.assertIn("Restart=always", unit)
        self.assertIn("rtsp://127.0.0.1:8554/video", unit)
        with open(os.path.join(ROOT, "platform/jetson/services/video-streaming/video-streaming.service")) as f:
            self.assertNotIn("ExecStartPost", f.read())       # the one-shot prime is gone

    def test_scripts_are_valid_bash(self):
        for s in ("scripts/deploy.sh", "scripts/manifest.sh", "scripts/wifi-revert.sh",
                  "platform/jetson/network/hotspot-net-fix.sh"):
            r = subprocess.run(["bash", "-n", s], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{s}: {r.stderr}")


if __name__ == "__main__":
    unittest.main()
