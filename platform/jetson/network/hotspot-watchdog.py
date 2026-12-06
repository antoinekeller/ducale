#!/usr/bin/env python3
"""Keep the hotspot alive when its USB Wi-Fi dongle drops off the bus.

On 2026-12-06 at 16:17:48, in flight, the MT7921U dongle (wlan1) started failing on the USB link (a flood of "tx urb failed: -71" and xHCI errors).
The kernel reset the device 53 s later and wlan1 came back, but hotspot.service has BindsTo=wlan1.device: systemd had *stopped* it when the interface
vanished, and nothing started it again. No Wi-Fi until the next power cycle.

This does two things, as root, every 2 s:
  1. when wlan1 comes back after having been gone, start the hotspot (and its DHCP server) again. A hotspot that was stopped on purpose while wlan1 was
     there is left alone.
  2. when the USB error storm starts (STORM_LINES errors in STORM_WINDOW s), reset the dongle's USB port right away instead of waiting for the kernel;
     at most once per RESET_COOLDOWN s. wlan1 then disappears and comes back, which brings us to 1.

Needs only the standard library. See platform/jetson/README.md ("Hotspot watchdog").
"""
import os
import re
import subprocess
import sys
import time

IFACE = "wlan1"
UNITS = ["hotspot-dhcp.service", "hotspot.service"]    # starting the first one pulls the second (Requires=)
TICK = 2.0              # seconds between checks
GRACE = 3.0             # wlan1 back and the hotspot still down for this long before it is started
START_COOLDOWN = 10.0   # do not try to start it more often than this
STORM_WINDOW = 5        # seconds of kernel log looked at
STORM_LINES = 20        # errors in that window that make a storm (a healthy boot has none)
RESET_COOLDOWN = 60.0
STORM_RE = re.compile(r"mt7921u .*failed:\s*-71|tegra-xusb .*ERROR Transfer event")
USB_DEV_RE = re.compile(r"^\d+-\d+(\.\d+)*$")          # "2-1.1": bus 2, hub port 1, port 1


def write_file(path, text):
    with open(path, "w") as f:
        f.write(text)


class Watchdog:
    def __init__(self, run=subprocess.run, sysfs="/sys", clock=time.monotonic, write=write_file, sleep=time.sleep, log=None):
        self.run, self.sysfs, self.clock, self.write, self.sleep = run, sysfs, clock, write, sleep
        self.log = log or (lambda msg: print(msg, flush=True))
        self.lost = True            # wlan1 is not known to be up: at boot this also starts the hotspot, which is harmless
        self.down_since = None
        self.last_start = -1e9
        self.last_reset = -1e9

    # -- reading the system
    def _out(self, cmd):
        try:
            return self.run(cmd, capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return ""

    def iface_present(self):
        return os.path.isdir(os.path.join(self.sysfs, "class", "net", IFACE))

    def hotspot_state(self):
        return self._out(["systemctl", "show", "-p", "ActiveState", "--value", "hotspot.service"]).strip()

    def usb_device(self):
        """'2-1.1': the USB device behind wlan1 (its interface is .../2-1.1/2-1.1:1.0), or None."""
        try:
            path = os.path.realpath(os.path.join(self.sysfs, "class", "net", IFACE, "device"))
        except OSError:
            return None
        name = os.path.basename(os.path.dirname(path))
        return name if USB_DEV_RE.match(name) else None

    def storm(self):
        lines = self._out(["journalctl", "-k", "--since", f"-{STORM_WINDOW}s", "-o", "cat", "--no-pager"]).splitlines()
        return sum(1 for line in lines if STORM_RE.search(line)) >= STORM_LINES

    # -- acting
    def reset_usb(self, dev):
        self.log(f"hotspot-watchdog: USB error storm on {dev}: resetting the port")
        drv = os.path.join(self.sysfs, "bus", "usb", "drivers", "usb")
        try:
            self.write(os.path.join(drv, "unbind"), dev)
            self.sleep(1.0)
            self.write(os.path.join(drv, "bind"), dev)
        except OSError as e:
            self.log(f"hotspot-watchdog: reset of {dev} failed: {e}")

    def start_hotspot(self):
        self.log("hotspot-watchdog: wlan1 is back and the hotspot is down: starting it")
        self._out(["systemctl", "start", *UNITS])

    def tick(self):
        now = self.clock()
        if not self.iface_present():
            if not self.lost:
                self.log("hotspot-watchdog: wlan1 is gone")
            self.lost, self.down_since = True, None
            return
        if self.storm() and now - self.last_reset >= RESET_COOLDOWN:
            dev = self.usb_device()
            if dev:
                self.last_reset = now
                self.reset_usb(dev)
                return
        if not self.lost:
            return
        if self.hotspot_state() in ("active", "activating", "reloading"):
            self.lost, self.down_since = False, None            # up again (the boot, or we started it)
            return
        self.down_since = self.down_since if self.down_since is not None else now
        if now - self.down_since >= GRACE and now - self.last_start >= START_COOLDOWN:
            self.last_start = now
            self.start_hotspot()

    def loop(self):
        while True:
            try:
                self.tick()
            except Exception as e:                              # a watchdog must never die of a surprise
                self.log(f"hotspot-watchdog: {type(e).__name__}: {e}")
            self.sleep(TICK)


if __name__ == "__main__":
    sys.exit(Watchdog().loop())
