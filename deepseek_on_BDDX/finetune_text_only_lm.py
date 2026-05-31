"""Fine-tune a standard causal LM (text-only) on Action -> Justification pairs.

This script is a practical fallback: it trains a small causal LM (e.g. `gpt2`)
on the (action -> justification) data derived from
`experiments/bddx_justification_training_candidates.json`.

It avoids multimodal model internals and PEFT complexities, and is suitable
for quick iteration on small GPUs or CPU. You can later use the fine-tuned
text LM as the justification generator (prompt = retrieved examples + action).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)


def load_examples(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    out = []
    for vid, entry in data.items():
        action = (entry.get("action") or "").strip()
        justification = (entry.get("justification") or "").strip()
        if not action or not justification:
            continue
        prompt = f"Action: {action}\nJustification:"
        text = prompt + " " + justification + "\n"
        out.append({"text": text, "id": vid})
    return out


def tokenize(batch, tokenizer, max_length: int):
    toks = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)
    toks["labels"] = toks["input_ids"].copy()
    return toks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-json", required=True)
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--per-device-batch-size", type=int, default=2)
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    train_path = Path(args.train_json)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples(train_path)
    if not examples:
        raise RuntimeError("No training examples found")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})

    ds = Dataset.from_list(examples)
    tokenized = ds.map(lambda b: tokenize(b, tokenizer, args.max_length), batched=True, remove_columns=ds.column_names)

    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    model.resize_token_embeddings(len(tokenizer))

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.per_device_batch_size,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(out_dir))
    print(f"Saved fine-tuned text LM to {out_dir}")


if __name__ == "__main__":
    main()
