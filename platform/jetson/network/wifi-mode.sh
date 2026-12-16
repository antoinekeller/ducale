#!/bin/bash
# Run ON THE JETSON as root:  sudo wifi-mode.sh 5 [36|149] | 24 [CHANNEL] | status | scan
#
# The hotspot's radio mode, kept across reboots and by the hotspot-watchdog (it edits /etc/hostapd/hostapd.conf and restarts `hotspot` and `hotspot-dhcp`):
#   5 [CH]       5 GHz, SSID JetsonNano5GHz: channel 36, 80 MHz (the default; 36 to 48 is indoor-only in France), or 149, 40 MHz (outdoors).
#   24 [CH]      2.4 GHz, 20 MHz, channel CH (1 to 13, 6 if none; use 1, 6 or 11, they do not overlap), SSID JetsonNano24GHz.
#   status       what the config says, what the radio does now, who is connected.
#   scan         the networks around, per channel (count and strongest), to pick the quietest 2.4 GHz channel.
# The SSID changes with the band on purpose (the laptop has a profile for each, same passphrase, and joins whichever it hears); the passphrase stays.
# The change cuts the hotspot for about 10 s, and the ssh session you run this over if it is the hotspot: start it over USB, or expect to reconnect to the other SSID.
# wifi-switch.sh is the other tool: temporary tests in /run (it stops the watchdog), nothing kept; this one is for flying.
set -e
CONF=${WIFI_MODE_CONF:-/etc/hostapd/hostapd.conf}
die() { echo "$*" >&2; exit 1; }
RADIO_KEYS='ssid|hw_mode|channel|ieee80211ac|ht_capab|vht_oper_chwidth|vht_oper_centr_freq_seg0_idx'

setmode() {          # setmode SSID HW_MODE CHANNEL AC HT_CAPAB [VHT_WIDTH VHT_CENTRE]
  [ -f "$CONF" ] || die "$CONF not found"
  [ -n "$WIFI_MODE_CONF" ] || [ "$(id -u)" = 0 ] || die "run as root (sudo)"
  if [ -z "$WIFI_MODE_CONF" ] && { [ -e /run/wifi-test.conf ] || pgrep -f "hostapd -B /run/wifi-test.conf" >/dev/null; }; then
    die "a wifi-switch.sh test is running (it stopped the watchdog): run 'sudo wifi-switch.sh normal' first"
  fi
  tmp=$(mktemp); umask 077
  grep -v -E "^($RADIO_KEYS)=" "$CONF" > "$tmp"           # everything else stays, the passphrase included
  { echo "ssid=$1"; echo "hw_mode=$2"; echo "channel=$3"; echo "ieee80211ac=$4"; echo "ht_capab=$5"
    [ -z "$6" ] || { echo "vht_oper_chwidth=$6"; echo "vht_oper_centr_freq_seg0_idx=$7"; }; } >> "$tmp"
  cp "$CONF" "$CONF.before-wifi-mode"
  cat "$tmp" > "$CONF"; rm -f "$tmp"                      # (cat, not mv: the file keeps its owner and its mode)
  if [ -z "$WIFI_MODE_NO_RESTART" ]; then
    setsid sh -c 'sleep 2; systemctl restart hotspot hotspot-dhcp' >/dev/null 2>&1 < /dev/null &
    echo "hotspot restarts in 2 s and is back about 10 s later as '$1' (channel $3). If you are connected over it, join '$1'."
  else
    echo "config written ($1, channel $3), nothing restarted"
  fi
}

case "${1:-}" in
  5)  case "${2:-36}" in
        36)  setmode JetsonNano5GHz a 36 1 "[HT40+][SHORT-GI-20][SHORT-GI-40]" 1 42 ;;
        149) setmode JetsonNano5GHz a 149 1 "[HT40+][SHORT-GI-20][SHORT-GI-40]" 0 151 ;;      # outdoors in France; 40 MHz, as tested with wifi-switch.sh 149-40
        *)   die "5 GHz channel: 36 (80 MHz, indoor only in France) or 149 (40 MHz)" ;;
      esac ;;
  24) ch=${2:-6}
      case $ch in ''|*[!0-9]*) die "channel must be a number from 1 to 13" ;; esac
      [ "$ch" -ge 1 ] && [ "$ch" -le 13 ] || die "channel must be from 1 to 13 (France)"
      setmode JetsonNano24GHz g "$ch" 0 "[SHORT-GI-20]" ;;
  status)
      echo "config ($CONF):"; grep -E "^($RADIO_KEYS)=" "$CONF" | sed 's/^/  /'
      echo "radio now:"; iw dev wlan1 info 2>/dev/null | grep -E "ssid|channel|txpower" | sed 's/^\s*/  /' || true
      echo "clients: $(iw dev wlan1 station dump 2>/dev/null | grep -c '^Station' || true)"
      systemctl is-active hotspot hotspot-dhcp hotspot-watchdog 2>/dev/null | paste -sd' ' | sed 's/^/services (hotspot dhcp watchdog): /' ;;
  scan)
      out=$(iw dev wlan1 scan 2>/dev/null || true)
      if [ -z "$out" ]; then          # the dongle is the access point and may refuse: the (otherwise unused) PCIe card looks instead
        ip link set wlP1p1s0 up 2>/dev/null || true; sleep 3; out=$(iw dev wlP1p1s0 scan 2>/dev/null || true); ip link set wlP1p1s0 down 2>/dev/null || true
      fi
      [ -n "$out" ] || die "the scan returned nothing"
      echo "channel  networks  strongest (dBm)"
      echo "$out" | awk '
        function flush() { if (f != "") { n[f]++; if (!(f in best) || s > best[f]) best[f] = s } f = ""; s = -100 }
        /^BSS / { flush() }
        /^[ \t]*freq:/ { f = $2 }
        /^[ \t]*signal:/ { s = $2 }
        END { flush(); for (k in n) { k += 0; ch = (k < 3000) ? (k - 2407) / 5 : (k - 5000) / 5; printf "%-8d %-9d %s\n", ch, n[k], best[k] } }' | sort -n ;;
  *)  sed -n '2,10p' "$0" | sed 's/^# \?//'; exit 1 ;;
esac
