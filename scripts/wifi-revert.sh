#!/bin/bash
# Revert to kernel wifi drivers if backported stack fails
echo "Reverting to kernel wifi drivers..."
rm -f /etc/modprobe.d/backports-wifi.conf
rm -f /etc/modules-load.d/backports-wifi.conf
rm -rf /lib/modules/5.15.148-tegra/updates/backports
depmod -a
echo "Done. Reboot now with: sudo reboot"
