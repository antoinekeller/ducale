"""Repository consistency: what deploy.sh deploys matches what is in the tree."""
import os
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
        for target in {e[0] for e in entries}:
            self.assertIn(target, restart, target)
        for target, services in restart.items():
            for svc in services.split():
                self.assertIn(svc, units, f"{target} restarts {svc} but no such unit is deployed")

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
