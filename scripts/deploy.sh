#!/usr/bin/env bash
# Deploy the files in this repo to the Jetson.
#
#   scripts/deploy.sh -d [target...]   show what differs from the Jetson (no changes)
#   scripts/deploy.sh    [target...]   install changed files, restart their services
#
# Targets: video mavlink vlm ai ducale console vision image network   (default: all but "network")
# Env:     JETSON_HOST  ssh destination (default nano@192.168.55.1, the USB link)
#
# Only files that differ are touched. Each replaced file is first copied to
# /var/backups/drone-jetson/<timestamp>/ on the Jetson. One sudo prompt per run.
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck source=scripts/manifest.sh
source scripts/manifest.sh

HOST="${JETSON_HOST:-nano@192.168.55.1}"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5)
DIFF_ONLY=0

if [[ "${1:-}" == "-d" || "${1:-}" == "--diff" ]]; then DIFF_ONLY=1; shift; fi
TARGETS=("$@")
[[ ${#TARGETS[@]} -eq 0 ]] && TARGETS=(video mavlink vlm ai ducale console vision image)

want() { local t; for t in "${TARGETS[@]}"; do [[ "$t" == "$1" ]] && return 0; done; return 1; }

for t in "${TARGETS[@]}"; do
  [[ -n "${RESTART[$t]+x}" ]] || { echo "unknown target: $t (have: ${!RESTART[*]})" >&2; exit 2; }
done

"${SSH[@]}" "$HOST" true || { echo "cannot ssh to $HOST (is the USB/hotspot link up?)" >&2; exit 1; }

changed=()   # manifest lines whose remote copy differs
for line in "${MANIFEST[@]}"; do
  IFS='|' read -r target src dest mode owner <<<"$line"
  want "$target" || continue
  [[ -f "$src" ]] || { echo "missing in repo: $src" >&2; exit 1; }
  if "${SSH[@]}" "$HOST" "cat '$dest'" 2>/dev/null | cmp -s - "$src"; then
    printf '  same     %-8s %s\n' "$target" "$dest"
  else
    printf '  CHANGED  %-8s %s\n' "$target" "$dest"
    changed+=("$line")
  fi
done

if [[ ${#changed[@]} -eq 0 ]]; then echo "Nothing to deploy."; exit 0; fi
if [[ $DIFF_ONLY -eq 1 ]]; then
  echo
  for line in "${changed[@]}"; do
    IFS='|' read -r target src dest mode owner <<<"$line"
    echo "--- $dest (Jetson)  +++ $src (repo)"
    diff -u <("${SSH[@]}" "$HOST" "cat '$dest'" 2>/dev/null) "$src" | tail -n +3 || true
  done
  exit 0
fi

# ---- stage files + a remote apply script, then run it with one sudo ----------
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/files"
{
  echo '#!/usr/bin/env bash'
  echo 'set -euo pipefail'
  echo 'BK=/var/backups/drone-jetson/$(date +%Y%m%d-%H%M%S)'
  echo 'units=0; declare -A restart'
} > "$STAGE/apply.sh"

i=0
for line in "${changed[@]}"; do
  IFS='|' read -r target src dest mode owner <<<"$line"
  i=$((i+1)); cp "$src" "$STAGE/files/$i"
  {
    echo "if [ -e '$dest' ]; then mkdir -p \"\$BK\$(dirname '$dest')\"; cp -p '$dest' \"\$BK$dest\"; fi"
    echo "install -D -m $mode -o $owner -g $owner /tmp/drone-jetson-stage/files/$i '$dest'"
    echo "echo '  installed $dest'"
    [[ "$dest" == *.service ]] && echo "units=1"
    for svc in ${RESTART[$target]}; do echo "restart[$svc]=1"; done
  } >> "$STAGE/apply.sh"
done
cat >> "$STAGE/apply.sh" <<'EOF'
[ "$units" = 1 ] && systemctl daemon-reload
rc=0
for svc in "${!restart[@]}"; do
  systemctl enable "$svc" >/dev/null 2>&1 || true     # no-op if already enabled
  systemctl restart "$svc"
done
sleep 4
for svc in "${!restart[@]}"; do
  if systemctl is-active --quiet "$svc"; then echo "  $svc: active"
  else echo "  $svc: NOT ACTIVE (backups in $BK)"; rc=1; fi
done
[ -d "$BK" ] && echo "backups: $BK"
exit $rc
EOF

tar czf - -C "$STAGE" . | "${SSH[@]}" "$HOST" \
  'rm -rf /tmp/drone-jetson-stage && mkdir -p /tmp/drone-jetson-stage && tar xzf - -C /tmp/drone-jetson-stage'
echo "Applying (sudo password prompt on the Jetson)..."
ssh -t "$HOST" 'sudo bash /tmp/drone-jetson-stage/apply.sh; rc=$?; rm -rf /tmp/drone-jetson-stage; exit $rc'
