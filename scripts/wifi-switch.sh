#!/bin/bash
# Run ON THE JETSON as root: sudo ./wifi-switch.sh 149-20|149-40|149-80|36-80|100-40|100-80|normal
# Swaps the hotspot's radio setup for a test without touching /etc (the config is built in /run from /etc/hostapd/hostapd.conf: same SSID, same
# password). 'normal' puts the real services back. Do it over USB: the Wi-Fi drops while it runs.
set -e
MODE=${1:?usage: $0 149-20|149-40|149-80|36-80|100-40|100-80|normal}
TEST=/run/wifi-test
stop_test() { pkill -f "hostapd -B $TEST.conf" 2>/dev/null || true; [ -f $TEST.dnsmasq.pid ] && kill "$(cat $TEST.dnsmasq.pid)" 2>/dev/null || true; rm -f $TEST.dnsmasq.pid; }
stop_test
if [ "$MODE" = normal ]; then
  systemctl restart hotspot hotspot-dhcp
  systemctl start hotspot-watchdog
  echo "normal hotspot back"; iw dev wlan1 info | grep -E "ssid|channel"; exit 0
fi
systemctl stop hotspot-watchdog hotspot-dhcp hotspot 2>/dev/null || true   # nothing may restart the real hotspot while we test
pkill hostapd 2>/dev/null || true; sleep 1
iw reg set FR
ip link set wlP1p1s0 down; ip link set wlan1 down
ip addr replace 10.42.0.1/24 dev wlan1; ip link set wlan1 mtu 1450; ip link set wlan1 txqueuelen 2000; ip link set wlan1 up
case $MODE in
  149-20) EXTRA="channel=149\nht_capab=[SHORT-GI-20]\nvht_oper_chwidth=0\nvht_oper_centr_freq_seg0_idx=0" ;;
  149-40) EXTRA="channel=149\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=0\nvht_oper_centr_freq_seg0_idx=151" ;;
  149-80) EXTRA="channel=149\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=1\nvht_oper_centr_freq_seg0_idx=155" ;;
  36-80)  EXTRA="channel=36\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=1\nvht_oper_centr_freq_seg0_idx=42" ;;
  100-40) EXTRA="channel=100\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=0\nvht_oper_centr_freq_seg0_idx=102\ncountry_code=FR\nieee80211d=1\nieee80211h=1" ;;
  100-80) EXTRA="channel=100\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=1\nvht_oper_centr_freq_seg0_idx=106\ncountry_code=FR\nieee80211d=1\nieee80211h=1" ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
umask 077
grep -v -E "^(channel|ht_capab|vht_oper_chwidth|vht_oper_centr_freq_seg0_idx)=" /etc/hostapd/hostapd.conf > $TEST.conf
printf "$EXTRA\n" >> $TEST.conf
hostapd -B -f /tmp/hostapd-test.log $TEST.conf
dnsmasq -C /etc/dnsmasq.d/hotspot.conf -x $TEST.dnsmasq.pid
# a DFS channel (100...) is silent for about 60 s while it listens for radar before the AP starts
for i in $(seq 1 90); do iw dev wlan1 info | grep -q ssid && break; sleep 1; done
echo "mode $MODE (up after ${i}s):"; iw dev wlan1 info | grep -E "ssid|channel"
