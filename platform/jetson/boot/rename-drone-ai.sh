#!/bin/bash
# One-off migration on the Jetson (as root): vlm-server.service -> drone-ai.service, done on 2026-12-08.
#   sudo bash rename-drone-ai.sh /tmp/drone-ai.service          (scp platform/jetson/services/drone-ai/drone-ai.service there first)
#
# Why a script and not scripts/deploy.sh: deploying the new unit would start drone-ai next to the still-running vlm-server, and the board has no room for two model
# servers (docs/drone-ai.md). The order here is: stop and disable the old unit, install the new one, move the one-process drop-in, rename the unit in the three files that
# name it, enable the new unit and start it again if the old one was running.
# The files that name the unit are changed with the same substitution that was made in the repo (vlm-server -> drone-ai, but not vlm-server.py, the old script), so they are identical to the repo's afterwards
# and `scripts/deploy.sh -d` shows no difference: ducale.service, vision-api.service, wait-for-vlm, and the ducale launcher (which would otherwise not see the one-process
# layout and load a second Qwen).
# The old unit is kept as vlm-server.service.replaced.bak (systemd ignores it). Old boots stay readable with `journalctl -u vlm-server`. Run it again: it does nothing.
set -euo pipefail

NEW_UNIT=${1:?usage: $0 PATH_TO_drone-ai.service}
SYSD=${SYSTEMD_DIR:-/etc/systemd/system}
BIN=${BIN_DIR:-/home/nano/drone-ai/bin}
SYSTEMCTL=${SYSTEMCTL:-systemctl}
OLD=vlm-server.service
NEW=drone-ai.service

[ -f "$NEW_UNIT" ] || { echo "no such file: $NEW_UNIT"; exit 1; }
if [ ! -f "$SYSD/$OLD" ] && [ -f "$SYSD/$NEW" ]; then echo "already migrated ($SYSD/$NEW exists, no $OLD)"; exit 0; fi
[ -f "$SYSD/$OLD" ] || { echo "neither $OLD nor $NEW is installed in $SYSD"; exit 1; }
[ "$(id -u)" = 0 ] || [ -n "${SYSTEMD_DIR:-}" ] || { echo "run as root"; exit 1; }

was_active=$($SYSTEMCTL is-active "$OLD" 2>/dev/null || true)
$SYSTEMCTL stop "$OLD"                                   # first: two model servers must never run together
$SYSTEMCTL disable "$OLD" >/dev/null 2>&1 || true
install -m 644 "$NEW_UNIT" "$SYSD/$NEW"
[ -d "$SYSD/$OLD.d" ] && mv "$SYSD/$OLD.d" "$SYSD/$NEW.d"                         # the one-process drop-in: its ExecStart is the unit's own plus --qwen-models
mv "$SYSD/$OLD" "$SYSD/$OLD.replaced.bak"
for f in "$SYSD/ducale.service" "$SYSD/vision-api.service" "$BIN/wait-for-vlm" "$BIN/ducale"; do
  if [ -f "$f" ] && grep -q 'vlm-server' "$f"; then perl -pi -e 's/vlm-server(?!\.py)/drone-ai/g' "$f"; echo "renamed in $f"; fi
done
$SYSTEMCTL daemon-reload
$SYSTEMCTL enable "$NEW" >/dev/null 2>&1 || true
if [ "$was_active" = active ] || [ "$was_active" = activating ]; then $SYSTEMCTL start "$NEW"; echo "$NEW started again (the VLM reloads, about 40 s)"; fi
echo "done: $NEW installed, $OLD kept as $OLD.replaced.bak"
