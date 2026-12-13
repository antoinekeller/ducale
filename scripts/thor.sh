#!/usr/bin/env bash
# Work with the training box (thor) from the repo root.
#
#   scripts/thor.sh sync [-n]   copy models/*.py, the ducale package and the frozen test set to thor (-n: dry run)
#   scripts/thor.sh train NAME  generate data (frozen prompts kept out) and train runs/NAME on thor
#   scripts/thor.sh eval  NAME  score runs/NAME on the frozen test set; misses go to runs/NAME/failures_frozen.jsonl
#   scripts/thor.sh gate  NAME  zero tolerance on eval/golden/acceptance.jsonl (real log sentences) and safety.jsonl (typos, must-not-fly, hand-written): any miss or flight flip fails
#   scripts/thor.sh pull  NAME  copy runs/NAME/merged back to models/runs/NAME/merged (not in git)
#
# Env: THOR_HOST  ssh destination (default thor)    THOR_DIR  project dir on thor (default drone_llm)
#      THOR_ENV   conda env (default drone_llm)
# The project dir on thor is flat (generate_dataset.py, train.py, ... side by side, with the ducale/ package beside them), as it was before
# this repo existed, so existing data/ and runs/ there are untouched.
set -euo pipefail

cd "$(dirname "$0")/.."
HOST="${THOR_HOST:-thor}"
DIR="${THOR_DIR:-drone_llm}"
ENV="${THOR_ENV:-drone_llm}"

remote() {   # run a command inside the conda env, in the project dir on thor
  ssh -o BatchMode=yes "$HOST" "bash -lc \"source ~/miniconda3/etc/profile.d/conda.sh && conda activate $ENV && cd $DIR && $*\""
}
need_name() { [[ -n "${1:-}" ]] || { echo "usage: scripts/thor.sh $CMD NAME" >&2; exit 2; }; }

CMD="${1:-}"
[[ $# -gt 0 ]] && shift
case "$CMD" in
  sync)
    dry=()
    [[ "${1:-}" == "-n" ]] && dry=(--dry-run)
    [[ ${#dry[@]} -eq 0 ]] && ssh -o BatchMode=yes "$HOST" "mkdir -p $DIR/eval/frozen"
    rsync -av "${dry[@]}" models/*.py "$HOST:$DIR/"
    rsync -av "${dry[@]}" --exclude bin --exclude __pycache__ ducale/ "$HOST:$DIR/ducale/"
    rsync -av "${dry[@]}" models/eval/frozen/ "$HOST:$DIR/eval/frozen/"
    [[ ${#dry[@]} -eq 0 ]] && ssh -o BatchMode=yes "$HOST" "mkdir -p $DIR/eval/golden"
    rsync -av "${dry[@]}" models/eval/golden/ "$HOST:$DIR/eval/golden/"
    ;;
  train)
    need_name "${1:-}"
    remote "python generate_dataset.py --out data_$1 --frozen eval/frozen/test_v1.jsonl eval/golden/acceptance.jsonl eval/golden/safety.jsonl && python train.py --data data_$1 --out runs/$1"
    ;;
  eval)
    need_name "${1:-}"
    remote "python eval.py --lang en --model runs/$1/merged --data eval/frozen/test_v1.jsonl --failures runs/$1/failures_frozen.jsonl"
    ;;
  gate)
    need_name "${1:-}"
    rc=0   # acceptance.jsonl: only sentences from the real logs; safety.jsonl: typos, must-not-fly and unambiguous sentences written by hand. Both zero tolerance.
    for set in acceptance safety; do
      echo "== $set"; remote "python eval.py --lang en --strict --model runs/$1/merged --data eval/golden/$set.jsonl --failures runs/$1/failures_$set.jsonl" || rc=1
    done
    exit $rc
    ;;
  pull)
    need_name "${1:-}"
    mkdir -p "models/runs/$1"
    rsync -av "$HOST:$DIR/runs/$1/merged" "models/runs/$1/"
    ;;
  *)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    [[ -z "$CMD" || "$CMD" == "help" || "$CMD" == "-h" ]] || exit 2
    ;;
esac
