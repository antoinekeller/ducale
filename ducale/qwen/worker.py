"""The command model as a helper process: `python -m ducale.qwen.worker MODEL_DIR`, started by ducale.qwen.backends.WorkerModel.

Prints READY once the model is loaded, then answers each line on stdin with `OUT:<compact answer>`. Needs torch and transformers,
nothing else of ducale. It ends when ducale closes its stdin or terminates it."""
import sys

from ducale.qwen.local import LocalModel

model = LocalModel(sys.argv[1])
print("READY", flush=True)
for line in sys.stdin:
    print("OUT:" + model.translate(line.rstrip("\n")), flush=True)
