#!/usr/bin/env bash
# Deploy the files in this repo to the Jetson.
#
#   scripts/deploy.sh -d [target...]   show what differs from the Jetson (no changes)
#   scripts/deploy.sh    [target...]   install changed files, restart their services
#
# Targets: video mavlink clock wifi webserver journal watchdog vlm ai model qwen ducale vision bench network   (default: all but "network")
#          "model" copies the Qwen folder (QWEN_RUN in manifest.sh) to the Jetson, no sudo, no restart: ducale.service loads it when it
#          is restarted (deploy.sh qwen, or sudo systemctl restart ducale), or ducale itself when there is no service;
#          "qwen" installs and restarts ducale.service (the model reloads, about 30 s); "ducale" always brings the model along
# Env:     JETSON_HOST  ssh destination; default: the first that answers of nano@192.168.55.1 (USB) and nano@10.42.0.1 (the hotspot, Wi-Fi)
#
# Only files that differ are touched. Each replaced file is first copied to
# /var/backups/drone-jetson/<timestamp>/ on the Jetson. One sudo prompt per run.
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck source=scripts/manifest.sh
source scripts/manifest.sh

SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5)
HOST="${JETSON_HOST:-}"
if [[ -z "$HOST" ]]; then          # USB first (faster, no radio), else the Jetson's hotspot
  for h in nano@192.168.55.1 nano@10.42.0.1; do
    if ssh -o BatchMode=yes -o ConnectTimeout=3 "$h" true 2>/dev/null; then HOST="$h"; break; fi
  done
  HOST="${HOST:-nano@192.168.55.1}"
fi
DIFF_ONLY=0

if [[ "${1:-}" == "-d" || "${1:-}" == "--diff" ]]; then DIFF_ONLY=1; shift; fi
TARGETS=("$@")
[[ ${#TARGETS[@]} -eq 0 ]] && TARGETS=(video mavlink clock wifi webserver journal watchdog vlm ai model qwen ducale vision bench)

want() { local t; for t in "${TARGETS[@]}"; do [[ "$t" == "$1" ]] && return 0; done; return 1; }

want ducale && ! want model && TARGETS+=(model)     # ducale loads the model itself, so it must be there
for t in "${TARGETS[@]}"; do
  [[ -n "${RESTART[$t]+x}" ]] || { echo "unknown target: $t (have: ${!RESTART[*]})" >&2; exit 2; }
done

"${SSH[@]}" "$HOST" true || { echo "cannot ssh to $HOST (is the USB/hotspot link up?)" >&2; exit 1; }
echo "Jetson: $HOST"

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

# ---- the Qwen model folder (~1 GB): rsync as nano (no sudo), compared by checksum; the tokenizer config is fixed on the way
# (transformers 5 wrote a list for extra_special_tokens where the Jetson's 4.57 expects a dict: drop it) ----------------------
model_changed=0
if want model; then
  msrc="models/runs/$QWEN_RUN/merged"; mdest="$MODEL_DIR/$QWEN_RUN"
  [[ -d "$msrc" ]] || { echo "missing in repo: $msrc (get it with: scripts/thor.sh pull $QWEN_RUN)" >&2; exit 1; }
  TOK="$(mktemp)"; trap 'rm -rf "${STAGE:-}" "$TOK"' EXIT
  python3 - "$msrc/tokenizer_config.json" "$TOK" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
if isinstance(c.get("extra_special_tokens"), list):
    c.pop("extra_special_tokens")
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  RSYNC=(rsync -a --checksum --exclude tokenizer_config.json -e "ssh -o BatchMode=yes -o ConnectTimeout=5")
  mlist="$("${RSYNC[@]}" -n --itemize-changes "$msrc/" "$HOST:$mdest/" | grep -E '^[<>c]f' || true)"
  tok_same=1; "${SSH[@]}" "$HOST" "cat '$mdest/tokenizer_config.json'" 2>/dev/null | cmp -s - "$TOK" || tok_same=0
  cur_same=1; [[ "$("${SSH[@]}" "$HOST" "cat '$MODEL_DIR/current'" 2>/dev/null)" == "$QWEN_RUN" ]] || cur_same=0    # the run ducale loads
  if [[ -n "$mlist" || $tok_same -eq 0 || $cur_same -eq 0 ]]; then
    model_changed=1
    printf '  CHANGED  %-8s %s (%s files)\n' model "$mdest" "$(( $(printf '%s' "$mlist" | grep -c . || true) + 1 - tok_same ))"
  else
    printf '  same     %-8s %s\n' model "$mdest"
  fi
fi

if [[ ${#changed[@]} -eq 0 && $model_changed -eq 0 ]]; then echo "Nothing to deploy."; exit 0; fi
if [[ $DIFF_ONLY -eq 1 ]]; then
  [[ $model_changed -eq 1 ]] && { echo; echo "--- model $mdest: files that would be copied"; printf '%s\n' "$mlist"; \
    [[ $tok_same -eq 0 ]] && echo "(and tokenizer_config.json, fixed for the Jetson's transformers)"
    [[ $cur_same -eq 0 ]] && echo "(and $MODEL_DIR/current set to $QWEN_RUN: the model ducale loads)"; }
  echo
  for line in "${changed[@]}"; do
    IFS='|' read -r target src dest mode owner <<<"$line"
    echo "--- $dest (Jetson)  +++ $src (repo)"
    diff -u <("${SSH[@]}" "$HOST" "cat '$dest'" 2>/dev/null) "$src" | tail -n +3 || true
  done
  exit 0
fi

# ---- copy the model first (the restart below must find it), then stage files + a remote apply script, one sudo ----------
if [[ $model_changed -eq 1 ]]; then
  echo "Copying $QWEN_RUN to $mdest (about 1 GB)..."
  "${RSYNC[@]}" --info=progress2 "$msrc/" "$HOST:$mdest/"
  scp -q -o BatchMode=yes "$TOK" "$HOST:$mdest/tokenizer_config.json"
  "${SSH[@]}" "$HOST" "echo '$QWEN_RUN' > '$MODEL_DIR/current'"
  echo "  model copied: ducale now loads $QWEN_RUN"
  [[ ${#changed[@]} -eq 0 ]] && exit 0                       # nothing else to install: no sudo needed
fi

STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE" "${TOK:-}"' EXIT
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
    if [[ "$owner" != root && "$dest" == /home/$owner/* ]]; then      # install -D made the missing folders as root (this script runs under sudo): hand them to the owner, up to the home folder
      echo "d=\$(dirname '$dest'); while [ \"\$d\" != '/home/$owner' ] && [ \"\$d\" != / ]; do chown $owner:$owner \"\$d\"; d=\$(dirname \"\$d\"); done"
    fi
    echo "echo '  installed $dest'"
    [[ "$dest" == *.service ]] && echo "units=1"
    for svc in ${RESTART[$target]}; do echo "restart[$svc]=1"; done
  } >> "$STAGE/apply.sh"
done
cat >> "$STAGE/apply.sh" <<'EOF'
[ "$units" = 1 ] && systemctl daemon-reload
rc=0
# one-process layout (boot/one-process.sh): the model service is inside drone-ai and ducale.service is disabled on purpose: restart drone-ai, never enable ducale.service
if [ -n "${restart[ducale]:-}" ] && systemctl cat drone-ai.service 2>/dev/null | grep -q -e '--qwen-models'; then
  unset 'restart[ducale]'; restart[drone-ai]=1
  echo "  one-process layout: the model is served by drone-ai, so drone-ai is restarted and ducale.service is left alone"
fi
for svc in "${!restart[@]}"; do
  systemctl enable "$svc" >/dev/null 2>&1 || true     # no-op if already enabled
  systemctl restart "$svc"
done
sleep 4
for svc in "${!restart[@]}"; do
  st=$(systemctl is-active "$svc" || true)
  if [ "$st" = active ]; then echo "  $svc: active"
  elif [ "$st" = activating ]; then echo "  $svc: starting (a model service takes a while to load: journalctl -u $svc -f)"
  else echo "  $svc: NOT ACTIVE (backups in $BK)"; rc=1; fi
done
[ -d "$BK" ] && echo "backups: $BK"
exit $rc
EOF

tar czf - -C "$STAGE" . | "${SSH[@]}" "$HOST" \
  'rm -rf /tmp/drone-jetson-stage && mkdir -p /tmp/drone-jetson-stage && tar xzf - -C /tmp/drone-jetson-stage'
echo "Applying (sudo password prompt on the Jetson)..."
ssh -t "$HOST" 'sudo bash /tmp/drone-jetson-stage/apply.sh; rc=$?; rm -rf /tmp/drone-jetson-stage; exit $rc'
