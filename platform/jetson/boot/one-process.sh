#!/bin/bash
# Switch the Jetson between the two layouts of the models (run on the Jetson, as root):
#   one-process.sh on  [--now]   vlm-server also serves Qwen (drone_ai_server.py --qwen-models), ducale.service is disabled
#   one-process.sh off [--now]   back to the default: vlm-server holds the VLM only, ducale.service loads Qwen
#   one-process.sh status
# Without --now nothing is started or stopped: it takes effect at the next boot. With --now the services are restarted (the VLM reloads, ~35 s).
#
# "on" is a systemd drop-in for vlm-server.service (/etc/systemd/system/vlm-server.service.d/one-process.conf) whose ExecStart is the one of the installed unit plus
# --qwen-models: the unit in the repo and the deploy do not change, and "off" just removes the drop-in. Same HTTP service on 127.0.0.1:8091, so ducale does not notice.
# Why: one Python, one torch import and one CUDA context instead of two (see docs/drone-ai.md, "One process").
set -euo pipefail

UNIT=${UNIT_FILE:-/etc/systemd/system/vlm-server.service}
DROPIN_DIR=${DROPIN_DIR:-/etc/systemd/system/vlm-server.service.d}
SYSTEMCTL=${SYSTEMCTL:-systemctl}
MODELS=${QWEN_MODELS:-/home/nano/drone-ai/models}
DROPIN="$DROPIN_DIR/one-process.conf"

cmd=${1:-status}; now=${2:-}
case "$cmd" in
  status)
    if [ -f "$DROPIN" ]; then echo "one process: on (vlm-server serves Qwen; ducale.service: $($SYSTEMCTL is-enabled ducale.service 2>&1 || true))"
    else echo "one process: off (ducale.service: $($SYSTEMCTL is-enabled ducale.service 2>&1 || true))"; fi ;;
  on)
    [ "$(id -u)" = 0 ] || [ -n "${UNIT_FILE:-}" ] || { echo "run as root"; exit 1; }
    line=$(grep '^ExecStart=' "$UNIT" | head -1) || { echo "no ExecStart in $UNIT"; exit 1; }
    case "$line" in *--no-llm*) ;; *) echo "the unit's ExecStart has no --no-llm: not touching it"; exit 1;; esac
    mkdir -p "$DROPIN_DIR"
    printf '[Service]\nExecStart=\n%s --qwen-models %s\n' "$line" "$MODELS" > "$DROPIN"
    $SYSTEMCTL disable ducale.service >/dev/null 2>&1 || true
    $SYSTEMCTL daemon-reload
    if [ "$now" = "--now" ]; then $SYSTEMCTL stop ducale.service; $SYSTEMCTL restart vlm-server.service; fi
    echo "one process: on$([ "$now" = "--now" ] || echo ' (at the next boot)')" ;;
  off)
    [ "$(id -u)" = 0 ] || [ -n "${UNIT_FILE:-}" ] || { echo "run as root"; exit 1; }
    rm -f "$DROPIN"; rmdir "$DROPIN_DIR" 2>/dev/null || true
    $SYSTEMCTL enable ducale.service >/dev/null 2>&1 || true
    $SYSTEMCTL daemon-reload
    if [ "$now" = "--now" ]; then $SYSTEMCTL restart vlm-server.service; $SYSTEMCTL start ducale.service; fi
    echo "one process: off$([ "$now" = "--now" ] || echo ' (at the next boot)')" ;;
  *) echo "usage: $0 on|off [--now] | status"; exit 1 ;;
esac
