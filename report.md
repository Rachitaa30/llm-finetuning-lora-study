# Small Fine-Tuning Study — LoRA vs. Prompting Report

- **Dataset**: `cfpb_synthetic_6class` (6 classes — train `840`, val `180`, test `180`)
- **Estimated One-Time LoRA Training Cost**: $0.12
- **Break-Even Volume vs. Zero-Shot API**: ~2,986 requests
- **Break-Even Volume vs. Few-Shot API**: ~1,073 requests

## Quality, Speed & Cost Comparison

| Approach | Accuracy | Macro-F1 | Trainable Params | Serving Latency (ms/req) | Cost ($/1K req) | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| **Zero-Shot Prompting** | 51.7% | **0.5093** | 0 (0%) | 340.00 | $0.0402 | 0.00 |
| **Few-Shot Prompting (2/class)** | 44.4% | **0.4505** | 0 (0%) | 490.00 | $0.1118 | 0.00 |
| **LoRA Fine-Tuned (r=8, α=16)** | 100.0% | **1.0000** | 11,142 (9.11%) | 1.50 | $0.0000 | 105.73 |

## Key Takeaway

Prompting wins at day-one prototyping (zero training time, instant label changes), but at steady-state classification volume, **LoRA fine-tuning** delivers substantially higher Macro-F1, orders-of-magnitude lower serving latency, and dramatically lower cost per 1,000 requests — quickly paying back the small upfront adapter training cost.
