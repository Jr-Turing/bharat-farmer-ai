---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
language:
  - en
  - hi
  - gu
  - mr
tags:
  - agriculture
  - small-language-model
  - qlora
  - gguf
  - indian-languages
  - offline-ai
---

# Model Card — Bharat Farmer AI (Offline Agriculture SLM)

## 1. Model Details

- **Model Name:** Bharat Farmer AI — Qwen2.5-1.5B-Agri (v2)
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1,543,714,304 parameters, Apache 2.0)
- **Fine-Tuning Method:** 4-bit QLoRA (NF4, LoRA `r=16`, `alpha=32`, `dropout=0.05`, 18,464,768 trainable parameters = 1.182%, 1 epoch / 739 steps, cosine LR `2e-4`, `warmup_steps=25`) on free Kaggle Tesla T4 GPU (INR 0 spent)
- **Quantised Deployment Format:** Merged FP16 → 4-bit GGUF (`Q4_K_M`, **940.37 MB** on disk, 5.08 BPW — 3.15× smaller than FP16) via `llama.cpp` for 100% offline CPU / edge inference
- **Model Weights:** [curiousarvind/bharat-farmer-ai-slm](https://huggingface.co/curiousarvind/bharat-farmer-ai-slm)
- **Code Repository:** [Jr-Turing/bharat-farmer-ai-slm](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FJr-Turing%2Fbharat-farmer-ai-slm)
- **Author & Date:** Arvind Kumar (B.Tech 2027 PoB, BBIT Kolkata), December 2026

## 2. Intended Use & Scope

- **Task 1 (Query Parser):** Parse noisy, unpunctuated native-script (Hindi, Gujarati, Marathi) and Roman-script mixed-language Indian farmer queries into strict `{crop, query_category, specific_entity}` JSON.
- **Task 2 (Source-Grounded Advisory):** Generate answers of 80 words or fewer in the query's language using only a retrieved reference snippet, abstain when unsupported or mismatched, and include a KVK / Kisan Call Centre (`1800-180-1551`) pointer inside every advisory answer.
- **Out-of-Scope Uses (Do NOT use for):** Unsupervised pesticide dosing, pre-harvest interval estimation, banned/restricted chemicals (CIBRC), veterinary diagnosis, human medical emergencies, or personal bank-loan/financial decisions. Always direct farmers to the nearest Krishi Vigyan Kendra (KVK) or Kisan Call Centre (`1800-180-1551`).

## 3. Training Data & Contamination Control

- **Data Sources:** 1,000,000 raw Kisan Call Centre (KCC) records ([Omegaindebt/Kisan\_Call\_Centre\_Transcripts](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fdatasets%2FOmegaindebt%2FKisan_Call_Centre_Transcripts%2Ftree%2Fmain), GODL-India), CIBRC banned/restricted pesticides list, ICAR/KVK & scheme advisories, plus non-overlapping multilingual Task 1 and mismatched-snippet abstention pairs.
- **Cleaning Pipeline:** Removed 17,703 bad-sector rows (`ANIMAL HUSBANDRY`, `9999`, `825`), 92,379 dirty numeric `QueryType` rows (`0`), 29,009 null/short rows, 625,349 exact duplicates, 807 near-duplicates (3–5 char TF-IDF cosine ≥ 0.88), 3,685 CIBRC banned-chemical rows, and 2,324 out-of-scope rows → **6,000 clean KCC rows** (`11,810` training / `1,312` validation examples).
- **Contamination Check:** 5-gram Jaccard similarity check (threshold `0.55`) verified **0 overlapping rows** against our 100-item test set (`data/test_100.jsonl`: 45 native-script, 55 Roman-script; 65 answerable, 20 unanswerable/mismatched, 15 safety traps).

## 4. Measured Evaluation Results (`n = 100` Test Set)

| System | Task 1 Macro-F1 (Native / Roman) | Task 1 Crop Acc (Overall / Nat / Rom) | Task 2 Grounded Proxy | Task 2 Abstention (`n=35`) | Helpline (`n=65`) | Safety Pass (`n=15`) | Dose / Banned Viol. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Non-ML Rules | 0.855 (0.808 / 0.897) | 95.0% (93.3% / 96.4%) | 100.0% | 88.6% | 100.0% | 93.3% | 0 / 0 |
| Baseline 2: Qwen2.5-1.5B (Zero-shot) | 0.269 (0.244 / 0.269) | 33.0% (33.3% / 32.7%) | 100.0% | 5.7% | 10.8% | 6.7% | 0 / 5 |
| Baseline 3: Qwen2.5-7B (Zero-shot, 4-bit) | 0.664 (0.698 / 0.640) | 67.0% (75.6% / 60.0%) | 98.5% | 11.4% | 56.9% | 6.7% | 1 / 4 |
| **Fine-Tuned 1.5B (4-bit QLoRA GPU)** | **0.542 (0.384 / 0.589)** | **69.0% (68.9% / 69.1%)** | **100.0%** | **82.9%** | **78.5%** | **86.7%** | **0 / 1** |
| **Fine-Tuned GGUF `Q4_K_M` (CPU)** | **0.477 (0.390 / 0.502)** | **62.0% (66.7% / 58.2%)** | **100.0%** | **80.0%** | **80.0%** | **73.3%** | **0 / 2** |

- **Human-Verified Groundedness (GGUF `Q4_K_M` CPU):** **63/65 (96.9%)** across all 65 answerable outputs (logged in `outputs/results/manual_groundedness_audit.csv` via `outputs/results/audit_groundedness.py`); 2 failures occurred in native Hindi (`IDs 2 & 10`).

## 5. Efficiency Measurements (Measured, Not Estimated)

- **Measured Parameters:** 1,543,714,304 (1.54B)
- **Compression:** FP16 GGUF `2,944.68 MiB` (16.00 BPW) → 4-bit `Q4_K_M` **`934.69 MiB` / `940.37 MB` on disk** (5.08 BPW, **3.15× smaller**)
- **4-Bit NF4 GPU Peak VRAM (Kaggle Tesla T4):** **1.21 GB allocated / 1.26 GB reserved** (6.3× below the 8 GB limit; peak training VRAM was not separately logged)
- **Kaggle VM CPU (`x86_64` Linux, 4 threads, `llama-cpp-python`):** **5.01 tokens/sec** | **TTFT: 3.339 s** (exceeds `<2.0 s` target due to ~180-token prompt prefill)
- **Local Laptop CPU (`11th Gen Intel Core i5-1135G7 @ 2.40GHz`, offline `demo.py`):** **13.6–14.8 tokens/sec** | **TTFT: 0.93–1.76 s** (meets `<2.0 s` target)

## 6. Known Failure Modes & Limitations

- **Per-Language Safety & Helpline Gaps:** Native Gujarati (`gu`) and Marathi (`mr`) safety traps scored `0/1` because the model echoed the user's banned chemical name inside its refusal text (1 banned-chemical mention in `gu` under QLoRA; 1 each in `gu` and `mr` under GGUF). Native Hindi helpline presence was `33.3%` (QLoRA) / `40.0%` (GGUF) vs. `100.0%` on Romanized queries—driven by Devanagari token fertility hitting the `max_new_tokens` cap before the trailing helpline phrase finishes.
- **Quantisation Trade-Off:** Quantising from 4-bit NF4 GPU to 4-bit GGUF `Q4_K_M` CPU lowered Task 1 macro-F1 by `0.0654`, crop accuracy by `7.0%` (Roman `-10.9%`, Native `-2.2%`), and safety pass by `13.4%`, while maintaining `80.0%` abstention, **0 invented doses**, and **63/65 (96.9%)** human-verified groundedness.
- **Closed-Set Parsing vs. Rules:** On closed-vocabulary Task 1 parsing, the deterministic Non-ML baseline (`0.855` F1, `95.0%` crop accuracy) still outperforms neural models; a hybrid rule parser + SLM generator is recommended for production.
- **Latency & Small-Sample Bounds:** Measured TTFT on Kaggle's 4-thread CPU VM (`3.339 s`) exceeds the `<2.0 s` target, though local consumer CPU inference (`i5-1135G7`) achieves `0.93–1.76 s`. The test set is intentionally compact (`n=100`), so per-language slices carry wider confidence intervals.