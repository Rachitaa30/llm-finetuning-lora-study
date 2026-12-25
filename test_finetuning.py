"""Unit tests for Project 3: Small Fine-Tuning Study."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import generate_complaints_dataset
from src.lora_linear import LoRALinear, count_parameters
from src.prompt_baseline import evaluate_few_shot_local, evaluate_zero_shot_local
from src.train_lora_local import train_and_eval_lora_local


def test_lora_merge_is_lossless() -> None:
    torch.manual_seed(0)
    base = nn.Linear(32, 16)
    lora = LoRALinear(base, rank=4, alpha=8.0, dropout=0.0)
    with torch.no_grad():
        lora.lora_B.normal_(0.0, 0.1)
    x = torch.randn(5, 32)
    lora.eval()
    before = lora(x).detach()
    lora.merge()
    after = lora(x).detach()
    assert torch.allclose(before, after, atol=1e-5)
    stats = count_parameters(lora)
    assert stats["trainable_params"] < stats["total_params"]


def test_lora_beats_zero_shot_on_complaints() -> None:
    ds = generate_complaints_dataset(n_samples=720, seed=42)
    zs = evaluate_zero_shot_local(ds)
    fs = evaluate_few_shot_local(ds, k_per_class=2)
    lora = train_and_eval_lora_local(ds, rank=8, epochs=25, seed=42)
    assert lora["macro_f1"] > zs["macro_f1"]
    assert lora["macro_f1"] >= fs["macro_f1"]
    assert lora["cost_per_1k_usd"] < fs["cost_per_1k_usd"]
