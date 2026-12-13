"""Tests for platform/jetson/network/hotspot-watchdog.py (stdlib only; sysfs, systemctl, journalctl and the clock are faked)."""
import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
spec = importlib.util.spec_from_file_location("hotspot_watchdog", os.path.join(ROOT, "platform", "jetson", "network", "hotspot-watchdog.py"))
hw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hw)

STORM_LINE = "mt7921u 2-1.1:1.0: tx urb failed: -71"


class Fake:
    """A Jetson: a sysfs tree, a systemd that knows hotspot.service's state, a kernel log, a clock."""

    def __init__(self):
        self.tmp = tempfile.mkdtemp()
        self.t = 1000.0
        self.state = "inactive"
        self.kernel_log = ""
        self.commands, self.writes, self.logs = [], [], []
        self.fail = None
        self.macs = []              # clients associated to wlan1
        self.neigh = {}             # MAC -> IP known to the kernel
        self.ping_ok = True
        self.pings = []

    def plug(self, usb="2-1.1"):
        """wlan1 appears: /sys/class/net/wlan1/device -> .../usb2/2-1/<usb>/<usb>:1.0"""
        target = os.path.join(self.tmp, "devices", "usb2", "2-1", usb, usb + ":1.0")
        os.makedirs(target, exist_ok=True)
        os.makedirs(os.path.join(self.tmp, "class", "net", "wlan1"), exist_ok=True)
        os.symlink(target, os.path.join(self.tmp, "class", "net", "wlan1", "device"))

    def unplug(self):
        shutil.rmtree(os.path.join(self.tmp, "class", "net", "wlan1"), ignore_errors=True)

    def run(self, cmd, **kw):
        self.commands.append(cmd)
        if self.fail:
            raise self.fail
        out = ""
        if cmd[0] == "systemctl" and cmd[1] == "show":
            out = self.state + "\n"
        elif cmd[0] == "systemctl" and cmd[1] == "start":
            self.state = "active"
        elif cmd[0] == "journalctl":
            out = self.kernel_log
        elif cmd[0] == "iw":
            out = "".join(f"Station {m} (on wlan1)\n\tinactive time:\t200 ms\n" for m in self.macs)
        elif cmd[0] == "ip":
            out = "".join(f"{ip} lladdr {m} REACHABLE\n" for m, ip in self.neigh.items())
        elif cmd[0] == "ping":
            self.pings.append(cmd[-1])
            return subprocess.CompletedProcess(cmd, 0 if self.ping_ok else 1, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    def watchdog(self):
        return hw.Watchdog(run=self.run, sysfs=self.tmp, clock=lambda: self.t, write=lambda p, s: self.writes.append((os.path.basename(p), s)),
                           sleep=lambda s: None, log=self.logs.append)

    def started(self):
        return [c for c in self.commands if c[:2] == ["systemctl", "start"]]

    def advance(self, wd, seconds, step=2.0):
        end = self.t + seconds
        while self.t < end:
            self.t += step
            wd.tick()

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class HotspotWatchdog(unittest.TestCase):
    def setUp(self):
        self.f = Fake()
        self.addCleanup(self.f.close)

    def test_the_usb_device_behind_wlan1_is_found(self):
        self.f.plug("2-1.1")
        self.assertEqual(self.f.watchdog().usb_device(), "2-1.1")

    def test_a_wlan1_that_is_not_usb_has_no_usb_device(self):
        os.makedirs(os.path.join(self.f.tmp, "devices", "pci0000:00", "0001:01:00.0"))
        os.makedirs(os.path.join(self.f.tmp, "class", "net", "wlan1"))
        os.symlink(os.path.join(self.f.tmp, "devices", "pci0000:00", "0001:01:00.0"), os.path.join(self.f.tmp, "class", "net", "wlan1", "device"))
        self.assertIsNone(self.f.watchdog().usb_device())
        self.assertIsNone(hw.Watchdog(sysfs=self.f.tmp + "/nothing").usb_device())

    def test_a_healthy_hotspot_is_left_alone(self):
        self.f.plug()
        self.f.state = "active"
        wd = self.f.watchdog()
        self.f.advance(wd, 60)
        self.assertEqual(self.f.started(), [])
        self.assertEqual(self.f.writes, [])

    def test_the_hotspot_is_started_again_when_wlan1_comes_back(self):
        """The 2026-12-06 incident: the dongle resets, systemd stops hotspot.service (BindsTo), wlan1 returns, nothing restarts it."""
        self.f.plug()
        self.f.state = "active"
        wd = self.f.watchdog()
        self.f.advance(wd, 10)                                   # all is well
        self.f.unplug()
        self.f.state = "inactive"                                # systemd stopped it with the device
        self.f.advance(wd, 10)
        self.assertEqual(self.f.started(), [])                   # no wlan1: nothing to start
        self.f.plug()
        self.f.advance(wd, 2)
        self.assertEqual(self.f.started(), [])                   # not yet: a short grace, the boot may be starting it
        self.f.advance(wd, 6)
        self.assertEqual(self.f.started(), [["systemctl", "start", "hotspot-dhcp.service", "hotspot.service"]])
        self.assertTrue(any("starting it" in m for m in self.f.logs))
        self.f.advance(wd, 30)
        self.assertEqual(len(self.f.started()), 1)               # it is up now: no more attempts

    def test_it_keeps_trying_every_few_seconds_while_the_start_does_not_work(self):
        self.f.plug()
        orig = self.f.run
        self.f.run = lambda cmd, **kw: (orig(cmd, **kw), setattr(self.f, "state", "failed"))[0]     # starting does not help
        wd = self.f.watchdog()
        wd.lost = True
        self.f.advance(wd, 40)
        self.assertGreaterEqual(len(self.f.started()), 3)
        self.assertLessEqual(len(self.f.started()), 4)           # spaced by START_COOLDOWN, not every tick

    def test_a_hotspot_stopped_on_purpose_is_not_restarted(self):
        self.f.plug()
        self.f.state = "active"
        wd = self.f.watchdog()
        self.f.advance(wd, 10)
        self.f.state = "inactive"                                # systemctl stop hotspot, wlan1 still there
        self.f.advance(wd, 120)
        self.assertEqual(self.f.started(), [])

    def test_at_boot_a_hotspot_that_is_still_starting_is_not_started_twice(self):
        self.f.plug()
        self.f.state = "activating"
        wd = self.f.watchdog()
        self.f.advance(wd, 30)
        self.assertEqual(self.f.started(), [])

    def test_a_usb_error_storm_resets_the_port_once(self):
        self.f.plug("2-1.1")
        self.f.state = "active"
        self.f.kernel_log = "\n".join([STORM_LINE] * 15 + ["tegra-xusb 3610000.usb: ERROR Transfer event TRB DMA ptr not part of current TD ep_index 8"] * 10)
        wd = self.f.watchdog()
        self.f.advance(wd, 20)
        self.assertEqual(self.f.writes, [("unbind", "2-1.1"), ("bind", "2-1.1")])
        self.assertTrue(any("resetting the port" in m for m in self.f.logs))

    def test_the_port_is_reset_again_only_after_the_cooldown(self):
        self.f.plug("2-1.1")
        self.f.state = "active"
        self.f.kernel_log = "\n".join([STORM_LINE] * 30)
        wd = self.f.watchdog()
        self.f.advance(wd, hw.RESET_COOLDOWN - 4)
        self.assertEqual(len(self.f.writes), 2)
        self.f.advance(wd, 10)
        self.assertEqual(len(self.f.writes), 4)

    def test_a_few_errors_or_other_messages_are_not_a_storm(self):
        self.f.plug()
        self.f.state = "active"
        self.f.kernel_log = "\n".join([STORM_LINE] * 5 + ["usb 1-2: new high-speed USB device"] * 50 + ["IPv6: ADDRCONF(NETDEV_CHANGE): wlan1: link becomes ready"] * 50)
        self.f.advance(self.f.watchdog(), 30)
        self.assertEqual(self.f.writes, [])

    def test_a_storm_without_a_usb_device_behind_wlan1_resets_nothing(self):
        os.makedirs(os.path.join(self.f.tmp, "class", "net", "wlan1"))                    # no device link at all
        self.f.state = "active"
        self.f.kernel_log = "\n".join([STORM_LINE] * 30)
        self.f.advance(self.f.watchdog(), 10)
        self.assertEqual(self.f.writes, [])

    # -- the silent stall of 2026-12-13: associated, no USB error, but nothing gets through
    def client(self, mac="98:bd:80:b3:fd:53", ip="10.42.0.32"):
        self.f.plug("2-1.1")
        self.f.state = "active"
        self.f.macs, self.f.neigh = [mac], {mac: ip}

    def test_a_client_that_answered_and_then_goes_silent_gets_the_port_reset(self):
        self.client()
        wd = self.f.watchdog()
        self.f.advance(wd, 20)                                   # it answers: all is well
        self.assertEqual(self.f.writes, [])
        self.assertIn("10.42.0.32", self.f.pings)
        self.f.ping_ok = False                                   # the radio is stuck: the laptop still looks associated
        self.f.advance(wd, hw.STALL_SECONDS - 6)
        self.assertEqual(self.f.writes, [])                      # not yet
        self.f.advance(wd, 16)
        self.assertEqual(self.f.writes, [("unbind", "2-1.1"), ("bind", "2-1.1")])
        self.assertTrue(any("radio stalled" in m and "resetting the port" in m for m in self.f.logs))

    def test_a_client_that_never_answers_pings_is_left_alone(self):
        self.client()
        self.f.ping_ok = False                                   # a firewall: no ping ever came back
        self.f.advance(self.f.watchdog(), 300)
        self.assertEqual(self.f.writes, [])

    def test_a_client_that_left_is_not_a_stall(self):
        self.client()
        wd = self.f.watchdog()
        self.f.advance(wd, 20)
        self.f.macs = []                                         # out of range: no longer associated (the neighbour entry lingers)
        self.f.ping_ok = False
        self.f.advance(wd, 120)
        self.assertEqual(self.f.writes, [])

    def test_a_short_silence_is_not_a_stall(self):
        self.client()
        wd = self.f.watchdog()
        self.f.advance(wd, 20)
        self.f.ping_ok = False
        self.f.advance(wd, 10)
        self.f.ping_ok = True
        self.f.advance(wd, 60)
        self.assertEqual(self.f.writes, [])

    def test_the_stall_reset_waits_for_the_cooldown_and_a_new_answer(self):
        self.client()
        wd = self.f.watchdog()
        self.f.advance(wd, 20)
        self.f.ping_ok = False
        self.f.advance(wd, 40)
        self.assertEqual(len(self.f.writes), 2)
        self.f.advance(wd, 200)                                  # still silent: it has to answer once more before it is watched again
        self.assertEqual(len(self.f.writes), 2)

    def test_tools_that_fail_do_not_kill_the_watchdog(self):
        self.f.plug()
        wd = self.f.watchdog()
        self.f.fail = FileNotFoundError("systemctl")
        self.f.advance(wd, 20)                                   # no exception
        self.f.fail = subprocess.TimeoutExpired("journalctl", 5)
        self.f.advance(wd, 20)

    def test_the_loop_survives_an_unexpected_error(self):
        wd = self.f.watchdog()
        calls = []

        def boom():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("surprise")
            raise KeyboardInterrupt
        wd.tick = boom
        with self.assertRaises(KeyboardInterrupt):
            wd.loop()
        self.assertEqual(len(calls), 2)
        self.assertTrue(any("RuntimeError: surprise" in m for m in self.f.logs))

    def test_the_unit_runs_the_deployed_script_as_root_and_restarts(self):
        with open(os.path.join(ROOT, "platform", "jetson", "network", "hotspot-watchdog.service")) as f:
            unit = f.read()
        self.assertIn("ExecStart=/usr/bin/python3 /usr/local/sbin/hotspot-watchdog.py", unit)
        self.assertIn("Restart=always", unit)
        self.assertNotIn("User=", unit)                           # it starts units and writes to sysfs


if __name__ == "__main__":
    unittest.main()
