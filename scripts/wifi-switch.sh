#!/bin/bash
# Run ON THE JETSON as root: sudo ./wifi-switch.sh 149-20|149-40|149-80|36-80|100-40|100-80|24-1|24-6|m2-36|m2-24-1|normal
# m2-*: the same test with the built-in PCIe card (RTL8822CE, wlP1p1s0) as the access point instead of the USB dongle (wlan1): an A/B at the same spot.
# 24-*: 2.4 GHz, 20 MHz (channel 1 or 6; 802.11n, no VHT). The home Wi-Fi client (wlP1p1s0) is off while an m2-* test runs; `normal` gives it back.
# Swaps the hotspot's radio setup for a test without touching /etc (the config is built in /run from /etc/hostapd/hostapd.conf: same SSID, same
# password). 'normal' puts the real services back. Do it over USB: the Wi-Fi drops while it runs.
set -e
MODE=${1:?usage: $0 149-20|149-40|149-80|36-80|100-40|100-80|24-1|24-6|m2-36|m2-24-1|normal}
IFACE=wlan1; case $MODE in m2-*) IFACE=wlP1p1s0 ;; esac
TEST=/run/wifi-test
stop_test() { pkill -f "hostapd -B $TEST.conf" 2>/dev/null || true; [ -f $TEST.dnsmasq.pid ] && kill "$(cat $TEST.dnsmasq.pid)" 2>/dev/null || true; rm -f $TEST.dnsmasq.pid; }
stop_test
if [ "$MODE" = normal ]; then
  nmcli dev set wlP1p1s0 managed yes 2>/dev/null || true          # the home Wi-Fi client of an m2-* test comes back
  systemctl restart hotspot hotspot-dhcp
  systemctl start hotspot-watchdog
  echo "normal hotspot back"; iw dev wlan1 info | grep -E "ssid|channel"; exit 0
fi
systemctl stop hotspot-watchdog hotspot-dhcp hotspot 2>/dev/null || true   # nothing may restart the real hotspot while we test
pkill hostapd 2>/dev/null || true; sleep 1
iw reg set FR
[ "$IFACE" = wlP1p1s0 ] && nmcli dev set wlP1p1s0 managed no 2>/dev/null || true       # NetworkManager must not take the card back
ip link set wlP1p1s0 down; ip link set wlan1 down
ip addr replace 10.42.0.1/24 dev $IFACE; ip link set $IFACE mtu 1450; ip link set $IFACE txqueuelen 2000; ip link set $IFACE up
case $MODE in
  149-20) EXTRA="channel=149\nht_capab=[SHORT-GI-20]\nvht_oper_chwidth=0\nvht_oper_centr_freq_seg0_idx=0" ;;
  149-40) EXTRA="channel=149\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=0\nvht_oper_centr_freq_seg0_idx=151" ;;
  149-80) EXTRA="channel=149\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=1\nvht_oper_centr_freq_seg0_idx=155" ;;
  36-80)  EXTRA="channel=36\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=1\nvht_oper_centr_freq_seg0_idx=42" ;;
  100-40) EXTRA="channel=100\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=0\nvht_oper_centr_freq_seg0_idx=102\ncountry_code=FR\nieee80211d=1\nieee80211h=1" ;;
  100-80) EXTRA="channel=100\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=1\nvht_oper_centr_freq_seg0_idx=106\ncountry_code=FR\nieee80211d=1\nieee80211h=1" ;;
  24-1|m2-24-1) EXTRA="channel=1\nht_capab=[SHORT-GI-20]" ;;
  24-6)   EXTRA="channel=6\nht_capab=[SHORT-GI-20]" ;;
  m2-36)  EXTRA="channel=36\nht_capab=[HT40+][SHORT-GI-20][SHORT-GI-40]\nvht_oper_chwidth=1\nvht_oper_centr_freq_seg0_idx=42" ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
umask 077
grep -v -E "^(channel|ht_capab|vht_oper_chwidth|vht_oper_centr_freq_seg0_idx)=" /etc/hostapd/hostapd.conf > $TEST.conf
printf "$EXTRA\n" >> $TEST.conf
sed -i "s/^interface=.*/interface=$IFACE/" $TEST.conf
case $MODE in 24-*|m2-24-*) sed -i 's/^hw_mode=.*/hw_mode=g/; s/^ieee80211ac=.*/ieee80211ac=0/' $TEST.conf ;; esac
sed "s/^interface=.*/interface=$IFACE/" /etc/dnsmasq.d/hotspot.conf > $TEST.dnsmasq.conf
hostapd -B -f /tmp/hostapd-test.log $TEST.conf
dnsmasq -C $TEST.dnsmasq.conf -x $TEST.dnsmasq.pid
# a DFS channel (100...) is silent for about 60 s while it listens for radar before the AP starts
for i in $(seq 1 90); do iw dev $IFACE info | grep -q ssid && break; sleep 1; done
echo "mode $MODE on $IFACE (up after ${i}s):"; iw dev $IFACE info | grep -E "ssid|channel|txpower"
