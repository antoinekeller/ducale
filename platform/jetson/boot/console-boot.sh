#!/bin/bash
# Boot the Jetson to the console instead of the desktop, and stop the background "housekeeping" that competes with the model loads (run on the Jetson, as root).
#
# Why (measured 2026-12-06): the board has 7.6 GB shared by the CPU and the GPU; with the desktop up only ~850 MB were available and 1.2 GB were in swap while the VLM and Qwen
# loaded. gnome-shell, Xorg, gdm, gnome-software, packagekit and evolution ran for nobody (nothing here uses DISPLAY), and the apt / fwupd / snap timers fire at boot.
#
# What it changes (reversible, nothing is deleted, nothing is stopped now: reboot afterwards):
#   - default target: multi-user.target instead of graphical.target (no gdm, no X, no GNOME session). ssh, the USB gadget serial and every project service are untouched.
#   - disables the timers that update the system by themselves (apt-daily, apt-daily-upgrade, fwupd-refresh, motd-news, man-db, update-notifier-*, ua-timer):
#     the drone no longer updates itself behind your back; run `sudo apt update && sudo apt upgrade` yourself when you want.
#   - disables the CUPS snap (printing) and its services.
#   - disables docker.service and containerd.service (docker.socket stays: they start on demand).
# It writes /var/lib/console-boot.state with exactly what it changed, so --undo puts back only that. Running it again only adds what is new.
set -euo pipefail

STATE=/var/lib/console-boot.state
TIMERS=(apt-daily.timer apt-daily-upgrade.timer fwupd-refresh.timer motd-news.timer man-db.timer update-notifier-download.timer update-notifier-motd.timer ua-timer.timer)
SERVICES=(snap.cups.cupsd.service snap.cups.cups-browsed.service docker.service containerd.service)
# docker.service and containerd.service cost ~7 s of boot and nothing here uses them; docker.socket stays enabled, so typing `docker` still starts them on demand.

[ "$(id -u)" = 0 ] || { echo "run as root: sudo $0 [--undo]"; exit 1; }

if [ "${1:-}" = "--undo" ]; then
  [ -f "$STATE" ] || { echo "nothing to undo ($STATE missing)"; exit 1; }
  while read -r kind what; do
    case "$kind" in
      default) systemctl set-default "$what" ;;
      enable)  systemctl enable "$what" ;;
    esac
  done < "$STATE"
  rm -f "$STATE"
  echo "undone. Reboot to get the desktop back."
  exit 0
fi

touch "$STATE"
grep -q '^default ' "$STATE" || echo "default $(systemctl get-default)" >> "$STATE"       # the target before the first run
for u in "${TIMERS[@]}" "${SERVICES[@]}"; do
  if systemctl is-enabled --quiet "$u" 2>/dev/null; then
    grep -qx "enable $u" "$STATE" || echo "enable $u" >> "$STATE"
    systemctl disable "$u" >/dev/null 2>&1 && echo "disabled $u"
  fi
done
systemctl set-default multi-user.target
echo "done. Reboot, then: systemd-analyze; free -m; systemctl is-active ssh vlm-server ducale vision-api video-streaming mavlink-router"
