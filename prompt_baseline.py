"""Zero-shot and few-shot prompting baselines (offline local mode + live OpenAI-compatible API mode)."""

from __future__ import annotations

import os
import re
import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

from data.dataset import LABEL_DESCRIPTIONS, LABELS, ComplaintDataset
from .cost_model import PricingAssumptions, compute_api_cost_per_1k, estimate_tokens


def build_zero_shot_prompt(text: str, label_names: list[str] = LABELS) -> str:
    options = "\n".join(f"- {lbl}: {LABEL_DESCRIPTIONS.get(lbl, lbl)}" for lbl in label_names)
    return (
        "Classify the following financial customer complaint into exactly ONE category.\n"
        f"Categories:\n{options}\n\n"
        f"Complaint: {text}\n"
        "Label:"
    )


def build_few_shot_prompt(
    text: str,
    exemplars: list[tuple[str, str]],
    label_names: list[str] = LABELS,
) -> str:
    header = (
        "Classify each financial customer complaint into exactly ONE of: "
        + ", ".join(label_names)
        + ".\n\n"
    )
    shots = "\n\n".join(f"Complaint: {ex_t}\nLabel: {ex_l}" for ex_t, ex_l in exemplars)
    return f"{header}{shots}\n\nComplaint: {text}\nLabel:"


def _select_few_shot_exemplars(dataset: ComplaintDataset, k_per_class: int = 1) -> list[tuple[str, str]]:
    counts = {i: 0 for i in range(len(dataset.label_names))}
    exemplars: list[tuple[str, str]] = []
    for text, lbl in zip(dataset.train_texts, dataset.train_labels):
        if counts[lbl] < k_per_class:
            exemplars.append((text, dataset.label_names[lbl]))
            counts[lbl] += 1
        if all(c >= k_per_class for c in counts.values()):
            break
    return exemplars


def _tokenize_simple(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def evaluate_zero_shot_local(
    dataset: ComplaintDataset,
    pricing: PricingAssumptions = PricingAssumptions(),
) -> dict[str, Any]:
    """Zero-shot baseline using ONLY label names & descriptions (no labeled training examples)."""
    t0 = time.perf_counter()
    # Build TF-IDF strictly over the 6 label descriptions + label tokens (zero training data!)
    desc_docs = [
        f"{lbl.replace('_', ' ')} {LABEL_DESCRIPTIONS.get(lbl, '')}"
        for lbl in dataset.label_names
    ]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    desc_mat = vec.fit_transform(desc_docs)
    test_mat = vec.transform(dataset.test_texts)
    sims = cosine_similarity(test_mat, desc_mat)
    preds = np.argmax(sims, axis=1).tolist()
    local_ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / max(1, len(dataset.test_texts))

    avg_prompt_toks = float(
        np.mean([estimate_tokens(build_zero_shot_prompt(t, dataset.label_names)) for t in dataset.test_texts])
    )
    return {
        "method": "Zero-Shot Prompting",
        "backend": "local_descriptor_sim",
        "accuracy": round(float(accuracy_score(dataset.test_labels, preds)), 4),
        "macro_f1": round(float(f1_score(dataset.test_labels, preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(dataset.test_labels, preds, average="weighted")), 4),
        "trainable_params": 0,
        "trainable_pct": 0.0,
        "train_time_s": 0.0,
        "local_latency_ms": round(local_ms_per_sample, 4),
        "est_serving_latency_ms": pricing.zero_shot_api_latency_ms,
        "avg_prompt_tokens": round(avg_prompt_toks, 1),
        "cost_per_1k_usd": compute_api_cost_per_1k(avg_prompt_toks, pricing=pricing),
        "preds": preds,
    }


def evaluate_few_shot_local(
    dataset: ComplaintDataset,
    k_per_class: int = 2,
    pricing: PricingAssumptions = PricingAssumptions(),
) -> dict[str, Any]:
    """Few-shot baseline using k labeled exemplars per class (no gradient updates)."""
    exemplars = _select_few_shot_exemplars(dataset, k_per_class=k_per_class)
    t0 = time.perf_counter()

    # Build prototype document per class from descriptors + k exemplars
    class_docs: list[str] = []
    for lbl in dataset.label_names:
        ex_texts = [t for t, l in exemplars if l == lbl]
        doc = f"{lbl.replace('_', ' ')} {LABEL_DESCRIPTIONS.get(lbl, '')} " + " ".join(ex_texts)
        class_docs.append(doc)

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    proto_mat = vec.fit_transform(class_docs)
    test_mat = vec.transform(dataset.test_texts)
    sims = cosine_similarity(test_mat, proto_mat)
    preds = np.argmax(sims, axis=1).tolist()
    local_ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / max(1, len(dataset.test_texts))

    avg_prompt_toks = float(
        np.mean([estimate_tokens(build_few_shot_prompt(t, exemplars, dataset.label_names)) for t in dataset.test_texts])
    )
    return {
        "method": f"Few-Shot Prompting ({k_per_class}/class)",
        "backend": "local_exemplar_sim",
        "accuracy": round(float(accuracy_score(dataset.test_labels, preds)), 4),
        "macro_f1": round(float(f1_score(dataset.test_labels, preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(dataset.test_labels, preds, average="weighted")), 4),
        "trainable_params": 0,
        "trainable_pct": 0.0,
        "train_time_s": 0.0,
        "local_latency_ms": round(local_ms_per_sample, 4),
        "est_serving_latency_ms": pricing.few_shot_api_latency_ms,
        "avg_prompt_tokens": round(avg_prompt_toks, 1),
        "cost_per_1k_usd": compute_api_cost_per_1k(avg_prompt_toks, pricing=pricing),
        "preds": preds,
    }


def evaluate_prompting_llm(
    dataset: ComplaintDataset,
    mode: str = "zero_shot",
    model: str = "gpt-4o-mini",
    max_samples: int = 60,
    pricing: PricingAssumptions = PricingAssumptions(),
) -> dict[str, Any]:
    """Optional live evaluation against any OpenAI-compatible chat-completions API."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )
    exemplars = _select_few_shot_exemplars(dataset, k_per_class=2) if mode == "few_shot" else []
    texts = dataset.test_texts[:max_samples]
    labels = dataset.test_labels[:max_samples]
    label_to_idx = {l: i for i, l in enumerate(dataset.label_names)}

    preds: list[int] = []
    latencies: list[float] = []
    in_toks = 0
    out_toks = 0

    for text in texts:
        prompt = (
            build_few_shot_prompt(text, exemplars, dataset.label_names)
            if mode == "few_shot"
            else build_zero_shot_prompt(text, dataset.label_names)
        )
        t0 = time.perf_counter()
        comp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=12,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if comp.usage:
            in_toks += comp.usage.prompt_tokens
            out_toks += comp.usage.completion_tokens
        raw = (comp.choices[0].message.content or "").strip().lower()
        matched = next((idx for name, idx in label_to_idx.items() if name in raw), 0)
        preds.append(matched)

    avg_in = in_toks / max(1, len(texts))
    avg_out = out_toks / max(1, len(texts))
    return {
        "method": f"{mode.replace('_', '-').title()} LLM ({model})",
        "backend": "openai_compatible_api",
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(labels, preds, average="weighted")), 4),
        "trainable_params": 0,
        "trainable_pct": 0.0,
        "train_time_s": 0.0,
        "local_latency_ms": round(float(np.mean(latencies)), 2),
        "est_serving_latency_ms": round(float(np.mean(latencies)), 2),
        "avg_prompt_tokens": round(avg_in, 1),
        "cost_per_1k_usd": compute_api_cost_per_1k(avg_in, avg_out, pricing=pricing),
        "preds": preds,
    }
