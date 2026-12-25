"""Cost, latency, and break-even analysis comparing Prompting vs. LoRA Fine-Tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PricingAssumptions:
    # Cloud LLM API pricing (e.g. small frontier instruct model, USD per 1M tokens)
    api_input_per_1m: float = 0.15
    api_output_per_1m: float = 0.60
    # Self-hosted small model GPU (e.g. L4 / T4 class ~$0.50/hr)
    gpu_hourly_usd: float = 0.50
    # One-time LoRA training run cost (USD)
    lora_training_cost_usd: float = 0.12
    # Simulated cloud API round-trip latency (ms)
    zero_shot_api_latency_ms: float = 340.0
    few_shot_api_latency_ms: float = 490.0


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def compute_api_cost_per_1k(
    avg_prompt_tokens: float,
    avg_output_tokens: float = 6.0,
    pricing: PricingAssumptions = PricingAssumptions(),
) -> float:
    cost_per_call = (
        (avg_prompt_tokens / 1_000_000.0) * pricing.api_input_per_1m
        + (avg_output_tokens / 1_000_000.0) * pricing.api_output_per_1m
    )
    return round(cost_per_call * 1000.0, 4)


def compute_self_hosted_cost_per_1k(
    latency_ms_per_sample: float,
    batch_factor: float = 8.0,
    pricing: PricingAssumptions = PricingAssumptions(),
) -> float:
    """Cost per 1,000 classifications assuming modest micro-batching on a single GPU."""
    effective_ms = max(0.05, latency_ms_per_sample / batch_factor)
    hours_for_1k = (effective_ms * 1000.0) / (1000.0 * 3600.0)
    return round(hours_for_1k * pricing.gpu_hourly_usd, 5)


def compute_breakeven_requests(
    prompt_cost_per_1k: float,
    lora_cost_per_1k: float,
    training_cost_usd: float = PricingAssumptions().lora_training_cost_usd,
) -> int | None:
    savings_per_req = (prompt_cost_per_1k - lora_cost_per_1k) / 1000.0
    if savings_per_req <= 0:
        return None
    return int(round(training_cost_usd / savings_per_req))


def summarize_costs(
    zero_shot_prompt_tokens: float,
    few_shot_prompt_tokens: float,
    lora_local_latency_ms: float,
    pricing: PricingAssumptions = PricingAssumptions(),
) -> dict[str, Any]:
    zs_cost = compute_api_cost_per_1k(zero_shot_prompt_tokens, pricing=pricing)
    fs_cost = compute_api_cost_per_1k(few_shot_prompt_tokens, pricing=pricing)
    lora_cost = compute_self_hosted_cost_per_1k(lora_local_latency_ms, pricing=pricing)
    return {
        "zero_shot_cost_per_1k_usd": zs_cost,
        "few_shot_cost_per_1k_usd": fs_cost,
        "lora_serving_cost_per_1k_usd": lora_cost,
        "lora_one_time_train_usd": pricing.lora_training_cost_usd,
        "breakeven_vs_zero_shot": compute_breakeven_requests(zs_cost, lora_cost, pricing.lora_training_cost_usd),
        "breakeven_vs_few_shot": compute_breakeven_requests(fs_cost, lora_cost, pricing.lora_training_cost_usd),
    }
