# Frozen test set

`test_v1.jsonl` (1000 rows) is the test set the deployed model (`qwen05_v9`) was measured on. It is **never
regenerated and never trained on**, so scores from different model versions can be compared. Before this existed
the test set was regenerated with every data change, which made versions hard to compare.

- It is what `generate_dataset.py` writes as `test.jsonl` with the default seed (same generator, deterministic); the
  per-kind counts match the v9 evaluation, including 64 rows tagged `novel_noun`.
- `test_v1.sha256` pins the file. `tests/test_llm_dataset.py` fails if it changes.
- `generate_dataset.py --frozen models/eval/frozen/test_v1.jsonl` keeps these exact prompts out of train and val
  (`scripts/thor.sh train` does it). That does not stop a **new template that resembles a test phrase** from making
  the set easier: after you add or reorganise templates, read a score on `test_v1` as an upper bound, and put new
  held-out phrasings in a `test_v2.jsonl` next to it instead of editing this file.

Score a model on it with `scripts/thor.sh eval <run>`, or `python eval.py --model runs/<run>/merged --data
eval/frozen/test_v1.jsonl` on the training box.
