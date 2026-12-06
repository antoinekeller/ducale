"""Tests for platform/jetson/services/wifi-monitor/wifi-monitor.py (stdlib only; iw, nvpmodel and journalctl are faked)."""
import importlib.util
import json
import os
import queue
import re
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
spec = importlib.util.spec_from_file_location(
    "wifi_monitor", os.path.join(ROOT, "platform", "jetson", "services", "wifi-monitor", "wifi-monitor.py"))
wm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wm)

STATION = """Station 3c:22:fb:aa:bb:cc (on wlan1)
\tinactive time:\t40 ms
\trx bytes:\t1000000
\trx packets:\t5000
\ttx bytes:\t4000000
\ttx packets:\t10000
\ttx retries:\t500
\ttx failed:\t3
\trx drop misc:\t12
\tsignal:  \t-52 [-54, -55] dBm
\tsignal avg:\t-53 [-55, -56] dBm
\ttx bitrate:\t866.7 MBit/s VHT-MCS 9 80MHz short GI VHT-NSS 2
\trx bitrate:\t780.0 MBit/s VHT-MCS 8 80MHz short GI VHT-NSS 2
\texpected throughput:\t250.5Mbps
\tauthorized:\tyes
\tconnected time:\t135 seconds
Station aa:bb:cc:dd:ee:ff (on wlan1)
\tinactive time:\t900 ms
\tsignal:  \t-71 dBm
\ttx bitrate:\t6.0 MBit/s
"""

SURVEY = """Survey data from wlan1
\tfrequency:\t\t\t5170 MHz
\tnoise:\t\t\t\t-97 dBm
\tchannel active time:\t\t1000 ms
Survey data from wlan1
\tfrequency:\t\t\t5180 MHz [in use]
\tnoise:\t\t\t\t-95 dBm
\tchannel active time:\t\t10000 ms
\tchannel busy time:\t\t2500 ms
\tchannel receive time:\t\t1000 ms
\tchannel transmit time:\t\t500 ms
"""

INFO = """Interface wlan1
\tifindex 4
\ttype AP
\tchannel 36 (5180 MHz), width: 80 MHz, center1: 5210 MHz
\ttxpower 3.00 dBm
"""


class Parsing(unittest.TestCase):
    def test_stations(self):
        a, b = wm.parse_stations(STATION)
        self.assertEqual(a["mac"], "3c:22:fb:aa:bb:cc")
        self.assertEqual((a["signal"], a["signal_avg"]), (-52, -53))
        self.assertEqual((a["tx_mbit"], a["rx_mbit"]), (866.7, 780.0))
        self.assertIn("VHT-NSS 2", a["tx_desc"])
        self.assertEqual((a["tx_packets"], a["tx_retries"], a["tx_failed"], a["rx_drop_misc"]), (10000, 500, 3, 12))
        self.assertEqual((a["inactive_ms"], a["connected_s"], a["expected_mbps"]), (40, 135, 250.5))
        self.assertEqual((b["mac"], b["signal"], b["tx_mbit"]), ("aa:bb:cc:dd:ee:ff", -71, 6.0))

    def test_no_station(self):
        self.assertEqual(wm.parse_stations(""), [])

    def test_survey_picks_the_channel_in_use(self):
        self.assertEqual(wm.parse_survey(SURVEY), {"freq": 5180.0, "noise": -95, "active_ms": 10000, "busy_ms": 2500,
                                                    "rx_ms": 1000, "tx_ms": 500})
        self.assertEqual(wm.parse_survey("Survey data from wlan1\n"), {})

    def test_info(self):
        self.assertEqual(wm.parse_info(INFO), {"channel": 36, "freq": 5180, "width": 80, "txpower_dbm": 3.0, "type": "AP"})

    def test_link(self):
        self.assertEqual(wm.parse_link("Not connected.\n"), {"connected": False})
        self.assertEqual(wm.parse_link("Connected to aa:bb (on wlP1p1s0)\n\tfreq: 5240\n\tsignal: -58 dBm\n"),
                         {"connected": True, "signal": -58, "freq": 5240})

    def test_power_mode(self):
        self.assertEqual(wm.parse_power_mode("NV Power Mode: 7W\n3\n"), "7W")
        self.assertEqual(wm.parse_power_mode("NV Power Mode: MAXN_SUPER\n2\n"), "MAXN_SUPER")
        self.assertIsNone(wm.parse_power_mode(""))


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Sampling(unittest.TestCase):
    def make(self):
        self.clock, self.out = Clock(), {}

        def runner(cmd, timeout=3):
            if cmd[:2] == ["nvpmodel", "-q"]:
                return "NV Power Mode: 7W\n3\n"
            if cmd[:3] == ["iw", "dev", "lo"] and cmd[3] == "info":
                return INFO
            if cmd[:3] == ["iw", "dev", "lo"] and cmd[3:5] == ["station", "dump"]:
                return self.out["station"]
            if cmd[:3] == ["iw", "dev", "lo"] and cmd[3:5] == ["survey", "dump"]:
                return self.out["survey"]
            return "Not connected.\n"

        # the interface is "lo": it exists everywhere, so the sampler takes the "present" branch
        return wm.Sampler("lo", "nonexistent0", runner=runner, clock=self.clock, mono=self.clock)

    def test_rates_come_from_the_difference_between_two_samples(self):
        sm = self.make()
        self.out["station"], self.out["survey"] = STATION, SURVEY
        first = sm.sample()
        self.assertNotIn("tx_retry_pct", first["sta"][0])
        self.assertNotIn("busy_pct", first["air"])
        self.clock.t += 2.0
        self.out["station"] = STATION.replace("rx bytes:\t1000000", "rx bytes:\t1500000").replace(
            "tx bytes:\t4000000", "tx bytes:\t5000000").replace("tx packets:\t10000", "tx packets:\t10200").replace(
            "tx retries:\t500", "tx retries:\t520")
        self.out["survey"] = SURVEY.replace("10000 ms", "12000 ms").replace("2500 ms", "3000 ms")
        second = sm.sample()
        st = second["sta"][0]
        self.assertEqual(st["tx_retry_pct"], 10.0)                       # 20 retries over 200 packets
        self.assertEqual(st["tx_mbps"], 4.0)                              # 1 MB in 2 s
        self.assertEqual(st["rx_mbps"], 2.0)
        self.assertEqual(second["air"]["busy_pct"], 25.0)                 # 500 ms busy over 2000 ms
        self.assertEqual(second["air"]["noise"], -95)
        self.assertEqual(second["ap"]["channel"], 36)
        self.assertTrue(second["ap"]["present"])

    def test_a_counter_that_went_backwards_gives_no_rate(self):
        sm = self.make()
        self.out["station"], self.out["survey"] = STATION, SURVEY
        sm.sample()
        self.clock.t += 2
        self.out["station"] = STATION.replace("tx packets:\t10000", "tx packets:\t5")      # the client reconnected
        self.assertNotIn("tx_retry_pct", sm.sample()["sta"][0])

    def test_power_mode_is_asked_rarely(self):
        sm = self.make()
        self.out["station"], self.out["survey"] = "", ""
        calls = []
        real = sm.run
        sm.run = lambda cmd, timeout=3: (calls.append(cmd[0]) or real(cmd, timeout))
        for _ in range(5):
            s = sm.sample()
            self.clock.t += 2
        self.assertEqual(s["power"]["mode"], "7W")
        self.assertEqual(calls.count("nvpmodel"), 1)

    def test_a_missing_interface_is_a_sample_not_a_crash(self):
        sm = wm.Sampler("nonexistent0", "nonexistent1", runner=lambda c, timeout=3: "", clock=Clock(), mono=Clock())
        s = sm.sample()
        self.assertEqual(s["ap"], {"iface": "nonexistent0", "present": False})
        self.assertNotIn("sta", s)


class Robustness(unittest.TestCase):
    def test_a_sysfs_file_that_answers_try_again_is_just_unreadable(self):
        """On the Jetson a thermal zone made Python's text layer raise TypeError ("can't concat NoneType to bytes")."""
        from unittest import mock
        with mock.patch("builtins.open", side_effect=TypeError("can't concat NoneType to bytes")):
            self.assertEqual(wm.read("/sys/class/thermal/thermal_zone3/temp", "gone"), "gone")
        self.assertEqual(wm.read("/nonexistent/file", 7), 7)

    def test_a_failing_sensor_becomes_an_error_event_not_a_crash(self):
        class Boom:
            def sample(self):
                raise RuntimeError("sensor on fire")
        s, err = wm.safe_sample(Boom(), clock=lambda: 1000.0, mono=lambda: 5.0)
        self.assertIsNone(s)
        self.assertEqual((err["ev"], err["mono"]), ("error", 5.0))
        self.assertIn("sensor on fire", err["msg"])
        ok, none = wm.safe_sample(type("Fine", (), {"sample": lambda self: {"ap": {}}})())
        self.assertEqual((ok, none), ({"ap": {}}, None))


class Logging(unittest.TestCase):
    def test_every_start_is_a_new_file(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = wm.Log(d), wm.Log(d)
            self.addCleanup(a.close)
            self.addCleanup(b.close)
            self.assertTrue(a.path.endswith("wifi-0001.jsonl"))
            self.assertTrue(b.path.endswith("wifi-0002.jsonl"))

    def test_prune_removes_the_oldest_but_never_the_current_file(self):
        with tempfile.TemporaryDirectory() as d:
            for i in (1, 2, 3):
                with open(os.path.join(d, f"wifi-{i:04d}.jsonl"), "w") as f:
                    f.write("x" * 1000)
            log = wm.Log(d, max_mb=0.0015)                               # room for one 1000-byte file
            self.addCleanup(log.close)
            log.prune()
            self.assertEqual(sorted(os.listdir(d)), ["wifi-0003.jsonl", "wifi-0004.jsonl"])
            log2 = wm.Log(d, max_mb=0)
            self.addCleanup(log2.close)
            log2.prune()
            self.assertIn(os.path.basename(log2.path), os.listdir(d))

    def test_the_log_is_json_lines(self):
        with tempfile.TemporaryDirectory() as d:
            log = wm.Log(d)
            self.addCleanup(log.close)
            log.write({"a": 1}, sync=True)
            with open(log.path) as f:
                self.assertEqual([json.loads(x) for x in f], [{"a": 1}])

    def test_stream_keeps_only_matching_lines(self):
        q = queue.Queue()
        st = wm.Stream("kernel", ["printf", "usb 1-2.1: reset\nrandom noise\nmt7921u: firmware crash\n"], q, wm.KERNEL_RE,
                       mono=lambda: 5.0, clock=lambda: 1000.0)
        st.run()                                                           # synchronously, no thread
        msgs = []
        while not q.empty():
            msgs.append(q.get()["msg"])
        self.assertEqual(msgs, ["usb 1-2.1: reset", "mt7921u: firmware crash"])

    def test_a_missing_command_is_not_fatal(self):
        wm.Stream("x", ["definitely-not-a-command"], queue.Queue()).run()


class Display(unittest.TestCase):
    SAMPLE = {"t": 1.0, "mono": 5.0, "ap": {"iface": "wlan1", "present": True, "oper": "UP", "channel": 36, "width": 80},
              "sta": [{"mac": "a", "signal": -52, "tx_mbit": 866.7, "rx_mbit": 780.0, "tx_retry_pct": 2.5}],
              "net": {"tx_mbps": 3.1, "rx_mbps": 1.2}, "air": {"busy_pct": 15.0},
              "cpu": {"pct": 63, "mhz": [960, 960, 960, 960]}, "temp": {"cpu": 55.0, "gpu": 58.5},
              "power": {"mode": "7W", "vin_mv": 4992, "vin_ma": 1112}}

    def test_a_wrong_power_mode_is_flagged(self):
        line = wm.render_line(self.SAMPLE, "25W")
        self.assertIn("7W  !! expected 25W", line)
        self.assertIn("sig -52 dBm", line)
        self.assertIn("retry 2.5%", line)
        self.assertIn("58.5 C", line)
        self.assertIn("4.99 V 1112 mA", line)
        self.assertNotIn("!!", wm.render_line({**self.SAMPLE, "power": {"mode": "25W"}}, "25W"))

    def test_a_missing_dongle_is_loud(self):
        s = {**self.SAMPLE, "ap": {"iface": "wlan1", "present": False}}
        s.pop("sta")
        self.assertTrue(wm.render_line(s).startswith("wlan1 MISSING"))
        self.assertIn("no client", wm.render_line(s))


class Report(unittest.TestCase):
    def rows(self):
        def smp(mono, sig=-50, present=True, mode="7W", retry=1.0):
            return {"t": 1.0, "mono": mono, "ap": {"iface": "wlan1", "present": present},
                    "sta": [{"mac": "a", "signal": sig, "tx_mbit": 400.0, "tx_retry_pct": retry}] if present else [],
                    "net": {"rx_mbps": 5.0, "tx_mbps": 20.0}, "cpu": {"pct": 90, "mhz": [960] * 4},
                    "temp": {"cpu": 60.0}, "power": {"mode": mode, "vin_mv": 4990}, "mem_avail_mb": 500}
        rows = [{"hdr": {"version": 1}}]
        rows += [smp(m) for m in (0, 2, 4, 6)]
        rows += [smp(8, present=False), smp(10, present=False)]
        rows += [{"ev": "kernel", "t": 1.0, "mono": 7.0, "msg": "usb 1-2.1: USB disconnect, device number 4"}]
        rows += [smp(100, sig=-80, retry=30.0)]                           # after a 90 s hole in the log
        return rows

    def test_report_finds_the_gap_the_missing_dongle_the_mode_and_the_events(self):
        text = wm.report(self.rows(), "25W")
        self.assertIn("gaps in the log (monitor or Jetson down): 10->100 s (90 s)", text)
        self.assertIn("hotspot interface missing in 2 samples", text)
        self.assertIn("client signal dBm: min -80", text)
        self.assertIn("tx retries %: median 1.0 p95 30.0 max 30.0", text)
        self.assertIn("power mode(s): 7W   !! expected 25W", text)
        self.assertIn("usb 1-2.1: USB disconnect", text)
        self.assertIn("VDD_IN V: min 4.990", text)
        self.assertNotIn("!!", wm.report(self.rows(), "7W").split("power mode(s):")[1].split("\n")[0])

    def test_load_survives_a_half_written_last_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "wifi-0001.jsonl")
            with open(p, "w") as f:
                f.write('{"hdr":{}}\n{"mono":1,"ap":{"iface":"wlan1","present":true}}\n{"mono":3,"ap":{"ifa')
            self.assertEqual(len(wm.load([p])), 2)

    def test_empty(self):
        self.assertEqual(wm.report([]), "no samples")


class Files(unittest.TestCase):
    def test_unit_and_journal_config(self):
        with open(os.path.join(ROOT, "platform/jetson/services/wifi-monitor/wifi-monitor.service")) as f:
            unit = f.read()
        self.assertIn("User=nano", unit)
        self.assertIn("LogsDirectory=wifi-monitor", unit)
        self.assertIn("ExecStart=/usr/bin/python3 /usr/local/bin/wifi-monitor.py daemon --dir /var/log/wifi-monitor", unit)
        with open(os.path.join(ROOT, "platform/jetson/services/journald/persistent.conf")) as f:
            conf = f.read()
        self.assertIn("Storage=persistent", conf)
        self.assertTrue(re.search(r"^SyncIntervalSec=\d+s$", conf, re.M))


if __name__ == "__main__":
    unittest.main()
