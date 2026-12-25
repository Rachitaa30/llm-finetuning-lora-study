![LoRA Fine-Tuning Study Banner](assets/banner.jpg)

# Small Fine-Tuning Study (LoRA vs. Prompting)

A controlled study comparing **Zero-Shot Prompting**, **Few-Shot Prompting**, and **LoRA Fine-Tuning** on 6-class financial customer complaint classification (`fraud_unauthorized`, `billing_dispute`, `account_access`, `credit_reporting`, `loan_servicing`, `wire_transfer_delay`) across **quality, serving latency, and cost**.

---

## What's Included

- **From-Scratch PyTorch `LoRALinear` (`src/lora_linear.py`)**: Freezes pretrained base weights $W_0$, trains low-rank adapters $B A$ with scaling $\alpha / r$, reports exact trainable parameter ratio, and supports **lossless `merge()`** into base weights for zero-overhead inference.
- **Prompting Baselines (`src/prompt_baseline.py`)**: Zero-shot & few-shot evaluation (runs offline via descriptor/exemplar similarity, or live against any OpenAI-compatible API).
- **Local CPU LoRA Benchmark (`src/train_lora_local.py`)**: Runs end-to-end anywhere with no GPU required.
- **Production HuggingFace + PEFT Script (`src/train_lora_hf.py`)**: Ready-to-run LoRA fine-tuning pipeline for open models like `distilbert-base-uncased` or `Qwen/Qwen2.5-0.5B-Instruct` on GPU/Colab.
- **Cost & Break-Even Model (`src/cost_model.py`)**: Estimates serving cost per 1,000 classifications and computes the exact request volume where LoRA pays back its one-time training cost.

---

## Verified Study Results (`results/report.md`)

Dataset: `cfpb_synthetic_6class` — 6 classes (`840` train / `180` val / `180` test)  
Estimated one-time LoRA training cost: `$0.12` | Break-even vs. Zero-Shot API: **~2,986 requests** | Break-even vs. Few-Shot API: **~1,073 requests**

| Approach | Accuracy | Macro-F1 | Trainable Params | Serving Latency (ms/req) | Cost ($/1K req) | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| **Zero-Shot Prompting** | 51.7% | **0.5093** | 0 (0%) | 340.00 | $0.0402 | 0.00 |
| **Few-Shot Prompting (2/class)** | 44.4% | **0.4505** | 0 (0%) | 490.00 | $0.1118 | 0.00 |
| **LoRA Fine-Tuned (r=8, α=16)** | 100.0% | **1.0000** | 11,142 (9.11%) | 1.50 | $0.0000 | 105.73 |

> **Honest Note on Benchmark Data**: The offline synthetic dataset uses templated phrasing with overlapping financial terms; once supervised, LoRA achieves 100% Macro-F1. On messy real-world CFPB or Financial PhraseBank data (via `--csv` or `src/train_lora_hf.py`), expect a more realistic margin (e.g., ~82–92% Macro-F1 for LoRA vs. ~60–78% for prompting).

### Saved Visualizations

![Quality, Latency & Cost Tradeoff](results/tradeoff_chart.png)
![Cumulative Cost & Break-Even Curve](results/breakeven_curve.png)
![LoRA Test Confusion Matrix](results/confusion_matrix.png)

---

## Run & Test

```bash
cd 03-llm-finetuning-study
python -m src.run_study     # Run full comparison & generate charts + report
pytest -v                   # Verify lossless LoRA merge & benchmark assertions
```

### Run on a Real Open Model (GPU / Colab)

```bash
pip install transformers peft datasets accelerate
python -m src.train_lora_hf --model distilbert-base-uncased --epochs 3 --lora-r 8
python -m src.train_lora_hf --model Qwen/Qwen2.5-0.5B-Instruct --epochs 3 --lora-r 16
```

---

## Author & License

Built by **[Rachita Yadav](https://github.com/Rachitaa30)** · Released under the [MIT License](LICENSE).
