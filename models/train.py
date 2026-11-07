"""LoRA fine-tune a small causal LM on the drone function-calling dataset.

Usage:
  python train.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/qwen05
Produces runs/qwen05/adapter and runs/qwen05/merged (merged is what you
convert to GGUF / evaluate / deploy). Loss is computed on the completion only.
"""
import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        m = json.loads(line)["messages"]
        rows.append({"prompt": m[:2], "completion": m[2:]})  # prompt-completion format
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/qwen05")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)

    cfg = SFTConfig(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        bf16=True,
        max_length=a.max_len,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="no",
        report_to="none",
        completion_only_loss=True,
    )
    lora = LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    trainer = SFTTrainer(
        model=model, args=cfg, processing_class=tok,
        train_dataset=load(f"{a.data}/train.jsonl"),
        eval_dataset=load(f"{a.data}/val.jsonl"),
        peft_config=lora,
    )
    trainer.train()

    out = Path(a.out)
    trainer.save_model(str(out / "adapter"))
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out / "merged")
    tok.save_pretrained(out / "merged")
    print("saved", out / "merged")


if __name__ == "__main__":
    main()
