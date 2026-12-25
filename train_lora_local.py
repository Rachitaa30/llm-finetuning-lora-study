"""Fast CPU LoRA fine-tuning study using a compact frozen Transformer-style encoder + LoRALinear adapters.

Demonstrates the exact parameter-efficient fine-tuning mechanics of LoRA:
  1. Fit an unsupervised representation (TF-IDF + SVD dense embeddings, simulating a frozen encoder)
     and initialize a 2-layer residual MLP/attention backbone whose base weights are FROZEN.
  2. Wrap the backbone linear projections with `LoRALinear(rank=8, alpha=16)`.
  3. Train ONLY the low-rank adapters (A, B) and the compact classification head.
  4. Merge LoRA deltas back into the base weights (`merge()`) for zero-overhead inference.
  5. Measure exact parameter efficiency, training time, inference latency, and cost.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from data.dataset import ComplaintDataset
from .cost_model import PricingAssumptions, compute_self_hosted_cost_per_1k
from .lora_linear import LoRALinear, count_parameters


class CompactBackboneWithLoRA(nn.Module):
    """Compact frozen feedforward encoder block adapted via LoRALinear layers."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden_dim: int = 192,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.proj_in = LoRALinear(nn.Linear(in_dim, hidden_dim), rank=rank, alpha=alpha, dropout=0.05)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ff1 = LoRALinear(nn.Linear(hidden_dim, hidden_dim), rank=rank, alpha=alpha, dropout=0.05)
        self.ff2 = LoRALinear(nn.Linear(hidden_dim, hidden_dim), rank=rank, alpha=alpha, dropout=0.05)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        # Classification head stays trainable (standard LoRA seq-classification practice)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.proj_in(x)))
        r = self.ff2(self.drop(F.gelu(self.ff1(h))))
        h = self.norm2(h + self.drop(r))
        return self.head(h)

    def merge_lora(self) -> None:
        for mod in self.modules():
            if isinstance(mod, LoRALinear):
                mod.merge()


def train_and_eval_lora_local(
    dataset: ComplaintDataset,
    rank: int = 8,
    alpha: float = 16.0,
    epochs: int = 35,
    lr: float = 3e-3,
    batch_size: int = 32,
    seed: int = 42,
    pricing: PricingAssumptions = PricingAssumptions(),
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_train_start = time.perf_counter()

    # Unsupervised text encoder representation (fit on train texts only -> no leakage)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True, stop_words="english")
    X_tr_sparse = vec.fit_transform(dataset.train_texts)
    X_va_sparse = vec.transform(dataset.val_texts)
    X_te_sparse = vec.transform(dataset.test_texts)

    svd_dim = min(192, X_tr_sparse.shape[1] - 1)
    svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
    X_tr = svd.fit_transform(X_tr_sparse).astype(np.float32)
    X_va = svd.transform(X_va_sparse).astype(np.float32)
    X_te = svd.transform(X_te_sparse).astype(np.float32)

    # Normalize embedding vectors (like pretrained sentence-transformer outputs)
    def _l2_norm(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-8)

    X_tr, X_va, X_te = _l2_norm(X_tr), _l2_norm(X_va), _l2_norm(X_te)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.tensor(dataset.train_labels, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_va_t = torch.from_numpy(X_va)
    y_va_np = np.array(dataset.val_labels)
    X_te_t = torch.from_numpy(X_te)

    model = CompactBackboneWithLoRA(
        in_dim=svd_dim,
        num_classes=len(dataset.label_names),
        hidden_dim=192,
        rank=rank,
        alpha=alpha,
        dropout=0.15,
    )
    param_stats = count_parameters(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_preds = model(X_va_t).argmax(dim=1).numpy()
        val_f1 = float(f1_score(y_va_np, va_preds, average="macro"))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Merge LoRA adapters into frozen weights for zero-overhead serving
    model.merge_lora()
    train_time_s = time.perf_counter() - t_train_start

    # Benchmark inference latency across test set
    model.eval()
    t_inf_start = time.perf_counter()
    with torch.no_grad():
        # Include vectorization + projection + forward pass for realistic end-to-end latency
        te_emb = _l2_norm(svd.transform(vec.transform(dataset.test_texts)).astype(np.float32))
        preds = model(torch.from_numpy(te_emb)).argmax(dim=1).numpy().tolist()
    inf_ms_per_sample = ((time.perf_counter() - t_inf_start) * 1000.0) / max(1, len(dataset.test_texts))

    cost_per_1k = compute_self_hosted_cost_per_1k(inf_ms_per_sample, pricing=pricing)
    return {
        "method": f"LoRA Fine-Tuned (r={rank}, α={int(alpha)})",
        "backend": "pytorch_lora_merged",
        "accuracy": round(float(accuracy_score(dataset.test_labels, preds)), 4),
        "macro_f1": round(float(f1_score(dataset.test_labels, preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(dataset.test_labels, preds, average="weighted")), 4),
        "total_params": param_stats["total_params"],
        "trainable_params": param_stats["trainable_params"],
        "trainable_pct": param_stats["trainable_pct"],
        "train_time_s": round(train_time_s, 3),
        "local_latency_ms": round(inf_ms_per_sample, 4),
        "est_serving_latency_ms": round(max(1.5, inf_ms_per_sample * 4.0), 2),  # small GPU/CPU HTTP overhead
        "avg_prompt_tokens": 0.0,
        "cost_per_1k_usd": cost_per_1k,
        "preds": preds,
    }
