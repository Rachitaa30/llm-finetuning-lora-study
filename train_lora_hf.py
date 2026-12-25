"""Production HuggingFace + PEFT LoRA fine-tuning script for GPU/Colab environments.

Example usage:
    pip install transformers peft datasets accelerate
    python -m src.train_lora_hf --model distilbert-base-uncased --epochs 3 --lora-r 8
    python -m src.train_lora_hf --model Qwen/Qwen2.5-0.5B-Instruct --epochs 3 --lora-r 16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import load_dataset_or_synthetic


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a small open model with PEFT LoRA.")
    parser.add_argument("--model", type=str, default="distilbert-base-uncased")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV with text,label columns.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--output-dir", type=str, default="checkpoints/lora-complaints")
    args = parser.parse_args()

    try:
        import numpy as np
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from sklearn.metrics import accuracy_score, f1_score
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Missing optional HuggingFace dependencies. Run:\n"
            "  pip install transformers peft datasets accelerate\n"
            f"Original error: {exc}"
        ) from exc

    data = load_dataset_or_synthetic(args.csv)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    tr_ds = Dataset.from_dict({"text": data.train_texts, "label": data.train_labels}).map(tokenize_fn, batched=True)
    va_ds = Dataset.from_dict({"text": data.val_texts, "label": data.val_labels}).map(tokenize_fn, batched=True)
    te_ds = Dataset.from_dict({"text": data.test_texts, "label": data.test_labels}).map(tokenize_fn, batched=True)

    id2label = {i: lbl for i, lbl in enumerate(data.label_names)}
    label2id = {lbl: i for i, lbl in id2label.items()}

    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(data.label_names),
        id2label=id2label,
        label2id=label2id,
    )
    if base_model.config.pad_token_id is None:
        base_model.config.pad_token_id = tokenizer.pad_token_id

    target_modules = ["q_lin", "v_lin"] if "distilbert" in args.model.lower() else ["q_proj", "v_proj"]
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.1,
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
        }

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_metrics = trainer.evaluate(te_ds)
    inf_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, len(data.test_texts))

    print(f"\nTraining time: {train_s:.1f}s | Test inference: {inf_ms:.2f} ms/sample")
    print("Test metrics:", test_metrics)
    model.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
