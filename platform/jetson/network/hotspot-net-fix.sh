#!/bin/bash
# Hotspot networking fixes for the JetsonNano5GHz AP.
#
# 1) Fallback "unreachable" default route (metric 65000):
#    when the Jetson has no uplink, packets from hotspot clients fail
#    immediately instead of being silently dropped. Without this, QGC
#    hangs ~31s in Qt's HTTP timeout on every vehicle connect.
#    The real uplink route (metric 600) wins whenever it exists.
#
# 2) NAT so hotspot clients reach the internet via the Jetson's own
#    WiFi uplink. Remove the MASQUERADE/FORWARD block below to disable.
#
# DNS fast-fail lives in /etc/dnsmasq.d/hotspot.conf (no-resolv + explicit
# upstreams) and is already persistent on its own.

set -u

UPLINK=wlP1p1s0
AP=wlan1

# --- 1) fallback unreachable default route -------------------------------
if ! ip route show | grep -q '^unreachable default'; then
    ip route add unreachable default metric 65000 || true
fi

# --- 2) NAT for hotspot clients ------------------------------------------
sysctl -qw net.ipv4.ip_forward=1

iptables -t nat -C POSTROUTING -o "$UPLINK" -j MASQUERADE 2>/dev/null || \
    iptables -t nat -A POSTROUTING -o "$UPLINK" -j MASQUERADE

iptables -C FORWARD -i "$AP" -o "$UPLINK" -j ACCEPT 2>/dev/null || \
    iptables -I FORWARD 1 -i "$AP" -o "$UPLINK" -j ACCEPT

iptables -C FORWARD -i "$UPLINK" -o "$AP" -m state --state RELATED,ESTABLISHED -j ACCEPT 2>/dev/null || \
    iptables -I FORWARD 1 -i "$UPLINK" -o "$AP" -m state --state RELATED,ESTABLISHED -j ACCEPT

exit 0
