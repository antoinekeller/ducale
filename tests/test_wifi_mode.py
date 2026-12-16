"""platform/jetson/network/wifi-mode.sh: the hotspot's radio mode (5 GHz / 2.4 GHz), written into a copy of hostapd.conf (nothing is restarted)."""
import os
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "platform", "jetson", "network", "wifi-mode.sh")
SECRET = "correct-horse-battery-staple"
CONF = f"""interface=wlan1
driver=nl80211
ssid=JetsonNano5GHz
hw_mode=a
channel=36
ieee80211n=1
ieee80211ac=1
wmm_enabled=1
ht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]
vht_oper_chwidth=1
vht_oper_centr_freq_seg0_idx=42
auth_algs=1
wpa=2
wpa_key_mgmt=WPA-PSK
wpa_passphrase={SECRET}
rsn_pairwise=CCMP
"""


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class WifiMode(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.conf = os.path.join(self.dir, "hostapd.conf")
        with open(self.conf, "w") as f:
            f.write(CONF)
        self.env = dict(os.environ, WIFI_MODE_CONF=self.conf, WIFI_MODE_NO_RESTART="1")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_script(self, *args):
        return subprocess.run(["bash", SCRIPT, *args], env=self.env, capture_output=True, text=True)

    def lines(self):
        with open(self.conf) as f:
            return f.read().splitlines()

    def test_24_writes_a_2_4_ghz_20_mhz_config_and_keeps_everything_else(self):
        r = self.run_script("24", "11")
        self.assertEqual(r.returncode, 0, r.stderr)
        L = self.lines()
        for want in ("ssid=JetsonNano24GHz", "hw_mode=g", "channel=11", "ieee80211ac=0", "ht_capab=[SHORT-GI-20]"):
            self.assertIn(want, L)
        self.assertFalse([x for x in L if x.startswith("vht_")])                  # no VHT on 2.4 GHz
        for kept in ("interface=wlan1", "wpa=2", f"wpa_passphrase={SECRET}", "ieee80211n=1", "rsn_pairwise=CCMP"):
            self.assertIn(kept, L)
        self.assertEqual(sum(x.startswith("channel=") for x in L), 1)             # no duplicated key
        self.assertEqual(sum(x.startswith("ssid=") for x in L), 1)

    def test_default_channel_is_6_and_5_goes_back_to_the_original_radio_setup(self):
        self.run_script("24")
        self.assertIn("channel=6", self.lines())
        r = self.run_script("5")
        self.assertEqual(r.returncode, 0, r.stderr)
        L = self.lines()
        for want in ("ssid=JetsonNano5GHz", "hw_mode=a", "channel=36", "ieee80211ac=1", "ht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]",
                     "vht_oper_chwidth=1", "vht_oper_centr_freq_seg0_idx=42", f"wpa_passphrase={SECRET}"):
            self.assertIn(want, L)
        self.assertEqual(sorted(x for x in L if x.split("=")[0] in ("ssid", "hw_mode", "channel", "ieee80211ac", "ht_capab", "vht_oper_chwidth",
                                                                    "vht_oper_centr_freq_seg0_idx")),
                         sorted(x for x in CONF.splitlines() if x.split("=")[0] in ("ssid", "hw_mode", "channel", "ieee80211ac", "ht_capab", "vht_oper_chwidth",
                                                                                      "vht_oper_centr_freq_seg0_idx")))

    def test_5_149_is_the_outdoor_channel_with_40_mhz(self):
        r = self.run_script("5", "149")
        self.assertEqual(r.returncode, 0, r.stderr)
        L = self.lines()
        for want in ("ssid=JetsonNano5GHz", "hw_mode=a", "channel=149", "vht_oper_chwidth=0", "vht_oper_centr_freq_seg0_idx=151"):
            self.assertIn(want, L)
        self.assertNotEqual(self.run_script("5", "100").returncode, 0)             # DFS does not work as an AP on this dongle

    def test_the_previous_config_is_kept_and_the_files_stay_private(self):
        self.run_script("24", "1")
        with open(self.conf + ".before-wifi-mode") as f:
            self.assertEqual(f.read(), CONF)
        self.assertEqual(os.stat(self.conf + ".before-wifi-mode").st_mode & 0o077, 0)

    def test_bad_channels_and_words_change_nothing(self):
        for args in (("24", "0"), ("24", "14"), ("24", "x"), ("24", "-1"), ("5", "40"), ("7",), ()):
            r = self.run_script(*args)
            self.assertNotEqual(r.returncode, 0, args)
        with open(self.conf) as f:
            self.assertEqual(f.read(), CONF)

    def test_status_shows_the_radio_lines_and_never_the_passphrase(self):
        r = self.run_script("status")
        self.assertIn("ssid=JetsonNano5GHz", r.stdout)
        self.assertIn("channel=36", r.stdout)
        self.assertNotIn(SECRET, r.stdout + r.stderr)

    def test_a_missing_config_is_an_error(self):
        os.remove(self.conf)
        self.assertNotEqual(self.run_script("5").returncode, 0)

    def test_the_scan_table_groups_by_channel(self):
        fake = os.path.join(self.dir, "bin")
        os.mkdir(fake)
        with open(os.path.join(fake, "iw"), "w") as f:
            f.write("""#!/bin/sh
cat <<'OUT'
BSS aa:aa:aa:aa:aa:01(on wlan1)
	freq: 2437
	signal: -70.00 dBm
BSS aa:aa:aa:aa:aa:02(on wlan1)
	freq: 2437
	signal: -55.00 dBm
BSS aa:aa:aa:aa:aa:03(on wlan1)
	freq: 2412
	signal: -80.00 dBm
BSS aa:aa:aa:aa:aa:04(on wlan1)
	freq: 5180
	signal: -60.00 dBm
OUT
""")
        os.chmod(os.path.join(fake, "iw"), 0o755)
        env = dict(self.env, PATH=fake + os.pathsep + os.environ["PATH"])
        r = subprocess.run(["bash", SCRIPT, "scan"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = [l.split() for l in r.stdout.splitlines()[1:]]
        self.assertEqual(rows, [["1", "1", "-80.00"], ["6", "2", "-55.00"], ["36", "1", "-60.00"]])


if __name__ == "__main__":
    unittest.main()
