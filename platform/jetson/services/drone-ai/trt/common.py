"""Loading moondream2 (plain bf16, no quantisation) and the fixed images/questions used to compare backends."""
import glob
import os
import sys

import torch

REVISION = "6b714b26eea5cbd9f31e4edb2541c170afa935ba"
REPO = "vikhyatk/moondream2"


def snapshot():
    root = os.path.expanduser(f"~/.cache/huggingface/hub/models--vikhyatk--moondream2/snapshots/{REVISION}")
    return root


def load_model(device="cuda"):
    """-> the MoondreamModel (HfMoondream.model), bf16 on `device`, KV caches allocated."""
    from transformers import AutoModelForCausalLM
    # by repo id + pinned revision (not the snapshot folder: transformers would copy only part of the helper modules)
    hf = AutoModelForCausalLM.from_pretrained(REPO, revision=REVISION, trust_remote_code=True, dtype=torch.bfloat16,
                                              device_map=device, local_files_only=True).eval()
    hf._setup_caches()
    return hf.model


GREEDY = {"temperature": 0}          # the server samples (temperature 0.5): only greedy output is reproducible
QUESTIONS = [
    "describe the scene. Answer in a single short sentence.",
    "What is in this image?",
    "Is it day or night? Answer in a single short sentence.",
    "how many people are there?",
    "What colour is the main object?",
]
