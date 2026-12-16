"""The network quality shown in the status bar: signal from /proc/net/wireless, link rate from iw, camera round trip."""
import subprocess
import unittest
from unittest import mock

from ducale.tui import netlink

WIRELESS = """Inter-| sta-|   Quality        |   Discarded packets               | Missed | WE
 face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22
wlp2s0: 0000   60.  -50.  -256        0      0      0      0      0        0
wlan9: 0000    0.    0.  -256        0      0      0      0      0        0
"""


def run_returning(text):
    return lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=text, stderr="")


class Netlink(unittest.TestCase):
    def test_the_route_to_a_host_names_its_interface(self):
        self.assertEqual(netlink.route_dev("10.42.0.1", run_returning("10.42.0.1 dev wlp2s0 src 10.42.0.50 uid 1000 \\ cache\n")), "wlp2s0")
        self.assertIsNone(netlink.route_dev("x", run_returning("")))
        self.assertIsNone(netlink.route_dev("x", mock.Mock(side_effect=FileNotFoundError)))

    def test_the_signal_is_read_for_that_interface_only(self):
        self.assertEqual(netlink.wifi_dbm("wlp2s0", lambda: WIRELESS), -50)
        self.assertIsNone(netlink.wifi_dbm("wlan9", lambda: WIRELESS))              # reports 0: not a usable level
        self.assertIsNone(netlink.wifi_dbm("enx1", lambda: WIRELESS))               # wired: not listed
        self.assertIsNone(netlink.wifi_dbm("wlp2s0", mock.Mock(side_effect=FileNotFoundError)))

    def test_the_link_rate_comes_from_iw_when_it_is_there(self):
        out = "Connected to aa:bb\n\tsignal: -50 dBm\n\trx bitrate: 433.3 MBit/s VHT-MCS 9\n\ttx bitrate: 390.0 MBit/s\n"
        self.assertEqual(netlink.link_mbps("wlp2s0", run_returning(out)), 433.3)
        self.assertIsNone(netlink.link_mbps("wlp2s0", run_returning("Not connected.\n")))
        self.assertIsNone(netlink.link_mbps("wlp2s0", mock.Mock(side_effect=FileNotFoundError)))

    def test_a_good_link_is_described_without_a_warning(self):
        self.assertEqual(netlink.describe("h", 12.4, dev="wlp2s0", dbm=-58.0, mbps=433.3), ("Wi-Fi -58 dBm 433 Mb/s", False))

    def test_a_weak_signal_or_no_answer_is_a_warning(self):
        self.assertTrue(netlink.describe("h", 12, dev="w", dbm=-80.0)[1])
        self.assertFalse(netlink.describe("h", 900, dev="w", dbm=-50.0)[1])          # the round-trip time is not shown nor judged
        text, warn = netlink.describe("h", None, dev="w", dbm=-50.0)
        self.assertTrue(warn)
        self.assertIn("no answer", text)

    def test_wired_and_local_routes_show_no_signal(self):
        with mock.patch.object(netlink, "wifi_dbm", return_value=None):
            self.assertEqual(netlink.describe("h", 3, dev="enx1"), ("", False))
        self.assertEqual(netlink.describe("127.0.0.1", 3, dev="lo"), ("", False))


if __name__ == "__main__":
    unittest.main()
