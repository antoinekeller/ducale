"""The command model running in this process: Qwen2.5-0.5B (+ LoRA) with transformers, on the GPU if there is one (decoding in a CUDA graph there:
ducale/qwen/graph.py). torch and transformers are only imported when a LocalModel is made."""
import os
import sys

SYSTEM = "Drone command parser."   # the system prompt the model was trained with (models/generate_dataset.py)


class LocalModel:
    """Runs the model in this process (GPU if available); same interface as SSHModel."""

    def __init__(self, path):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(f"--llm local needs torch and transformers ({e}); use --llm http://HOST:8091 (the Jetson's "
                               f"endpoint), --llm thor, or --llm none to type JSON") from None
        if not os.path.isdir(path):
            raise RuntimeError(f"model folder not found: {path} (pass --model, or set DRONE_MODEL)")
        self.torch, self.system = torch, SYSTEM
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(self.dev).eval()
        self.graph = None
        if self.dev == "cuda" and os.environ.get("DUCALE_QWEN_GRAPH", "1") != "0":     # 3x faster a token on the Jetson (ducale/qwen/graph.py)
            from .graph import GraphDecoder
            eos = self.model.generation_config.eos_token_id
            eos = eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else self.tok.eos_token_id]
            self.graph = GraphDecoder(self.model, eos, log=lambda m: print(m, file=sys.stderr, flush=True))

    def translate(self, text):
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": text.replace("\n", " ")}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.dev)
        if self.graph is not None:
            new = self.graph.generate(ids["input_ids"])
            if new is not None:                                  # None: a prompt too long for the graph, or the graph is broken: generate() below
                return self.tok.decode(new, skip_special_tokens=True).strip()
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=192, do_sample=False, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def close(self):
        pass
