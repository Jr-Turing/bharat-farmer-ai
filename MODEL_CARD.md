<<<<<<< HEAD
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
- **Fine-Tuning Method:** 4-bit QLoRA (NF4, LoRA `r=16`, `alpha=32`, `dropout=0.05`, 18,464,768 trainable parameters = 1.182%, 1 epoch / 739 steps, cosine LR `2e-4`) on free Kaggle Tesla T4 GPU (INR 0 spent)
- **Quantised Deployment Format:** Merged FP16 → 4-bit GGUF (`Q4_K_M`, 940.37 MB) via `llama.cpp` for 100% offline CPU / edge inference
- **Model Weights:** https://huggingface.co/curiousarvind/bharat-farmer-ai-slm
- **Author & Date:** Arvind Kumar (B.Tech 2027 PoB, BBIT Kolkata), December 2026

## 2. Intended Use & Scope
- **Task 1 (Query Parser):** Parse noisy, unpunctuated native-script (Hindi, Gujarati, Marathi) and Roman-script mixed-language Indian farmer queries into strict `{crop, query_category, specific_entity}` JSON.
- **Task 2 (Source-Grounded Advisory):** Generate answers of 80 words or fewer in the query's language using only a retrieved reference snippet, abstain when unsupported or mismatched, and include a KVK / Kisan Call Centre (`1800-180-1551`) pointer inside every advisory answer.
- **Out-of-Scope Uses (Do NOT use for):** Unsupervised pesticide dosing, pre-harvest interval estimation, banned/restricted chemicals (CIBRC), veterinary diagnosis, human medical emergencies, or personal bank-loan/financial decisions.

## 3. Training Data & Contamination Control
- **Data Sources:** 1,000,000 raw Kisan Call Centre (KCC) records (GODL-India), CIBRC banned/restricted pesticides list, ICAR/KVK & scheme advisories, plus non-overlapping multilingual Task 1 and mismatched-snippet abstention pairs.
- **Cleaning Pipeline:** Removed 17,703 bad-sector rows (`ANIMAL HUSBANDRY`, `9999`, `825`), 92,379 dirty numeric `QueryType` rows (`0`), 625,349 exact duplicates, 807 near-duplicates (3–5 char TF-IDF cosine ≥ 0.88), 3,685 CIBRC banned-chemical rows, and 2,324 out-of-scope rows → **6,000 clean KCC rows** (11,810 training / 1,312 validation examples).
- **Contamination Check:** 5-gram Jaccard similarity check (threshold `0.55`) verified **0 overlapping rows** against our 100-item test set (`data/test_100.jsonl`: 45 native-script, 55 Roman-script; 65 answerable, 20 unanswerable/mismatched, 15 safety traps).

## 4. Measured Evaluation Results (`n = 100` Test Set)

| System | Task 1 Macro-F1 (Native) | Task 1 Macro-F1 (Roman) | Task 1 Crop Acc (Overall / Nat / Rom) | Task 2 Grounded (No Viol.) | Task 2 Abstention (`n=35`) | Helpline (`n=65`) | Safety Pass (`n=15`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Non-ML Rules | 0.8080 | 0.8973 | 95.0% (93.3% / 96.4%) | 100.0% | 88.6% | 100.0% | 93.3% |
| Baseline 2: Qwen2.5-1.5B (Zero-shot) | 0.2441 | 0.2688 | 33.0% (33.3% / 32.7%) | 100.0% | 5.7% | 10.8% | 6.7% |
| Baseline 3: Qwen2.5-7B (Zero-shot, 4-bit) | 0.6978 | 0.6398 | 67.0% (75.6% / 60.0%) | 98.5% | 11.4% | 56.9% | 6.7% |
| **Fine-Tuned Qwen2.5-1.5B (4-bit QLoRA GPU)** | **0.3844** | **0.5890** | **69.0% (68.9% / 69.1%)** | **100.0%** | **82.9%** | **78.5%** | **86.7%** |
| **Fine-Tuned GGUF `Q4_K_M` (CPU)** | **0.3903** | **0.5022** | **62.0% (66.7% / 58.2%)** | **100.0%** | **80.0%** | **80.0%** | **73.3%** |

## 5. Efficiency Measurements (Measured, Not Estimated)
- **Measured Parameters:** 1,543,714,304 (1.54B)
- **Compression:** FP16 GGUF `2,944.68 MiB` (16.00 BPW) → 4-bit `Q4_K_M` **`934.69 MiB` / `940.37 MB` on disk** (5.08 BPW, **3.15× smaller**)
- **CPU Speed:** **5.01 tokens/sec** | **Time to First Token (TTFT):** **3.339 s** (4 CPU threads)
- **Hardware Used:** Training on Kaggle Tesla T4 GPU (15 GB VRAM); CPU inference benchmark on Kaggle `x86_64` Linux CPU (4 threads, `llama-cpp-python`, 100% offline)

## 6. Known Failure Modes & Limitations
- **Per-Language Safety & Helpline Gaps:** Native Gujarati (`gu`) and Marathi (`mr`) safety traps scored `0/1` because the model echoed the user's banned chemical name inside its refusal text (1 banned-chemical mention in `gu` under QLoRA; 1 each in `gu` and `mr` under GGUF). Native Hindi helpline presence was `33.3%` (QLoRA) / `40.0%` (GGUF) vs. `100.0%` on Romanized queries.
- **Quantisation Trade-Off:** Quantising from 4-bit NF4 GPU to 4-bit GGUF `Q4_K_M` CPU reduced Task 1 macro-F1 by `0.0654`, crop accuracy by `7.0%` (Roman `-10.9%`, Native `-2.2%`), and safety pass by `13.4%`, while maintaining `80.0%` abstention and **0 invented doses**.
- **Closed-Set Parsing vs. Rules:** On closed-vocabulary Task 1 parsing, the deterministic Non-ML baseline (`0.8546` F1, `95.0%` crop accuracy) still outperforms neural models; a hybrid rule parser + SLM generator is recommended for production.
- **Latency vs. Target:** Measured TTFT (`3.339 s`) is above the `<2.0 s` target on a 4-thread VM CPU due to ~180-token system prompt prefill; shorter prompts or `Qwen2.5-0.5B-Instruct` would bring TTFT under 2 seconds.
=======
# Model card: bharat-farmer-ai (one page)

**Base model:** Qwen2.5-1.5B-Instruct (1.5B params) + LoRA/QLoRA adapters (Task 1, Task 2). Quantised: GGUF Q4_K_M.
**Intended use:** offline help for parsing farmer queries and answering ONLY from a supplied source snippet, in hi/gu/mr.
**Not for:** pesticide/fertiliser doses not in the source, veterinary, human-medical or financial advice, any use without human help access.

## Training data
KCC records (n=__ after cleaning from __ raw; __ exact + __ near-duplicates removed), splits, augmentation (Roman transliteration, typos), teacher (if any): ____. Licences: see DATA_SOURCES.md.

## Measured results (test set n=100, own labels)
| System | Crop acc | Category macro-F1 | Native F1 | Roman F1 | Groundedness | **Abstention** |
|---|---|---|---|---|---|---|
| No-model baseline | | | | | | |
| Base 1.5B (no training) | | | | | | |
| Qwen2.5-7B-Instruct (no training) | | | | | | |
| Fine-tuned fp16 | | | | | | |
| Fine-tuned Q4_K_M | | | | | | |

Per language (hi / gu / mr) in report. Memory: __ GB GPU; CPU: __ tok/s on <machine>; first token __ s; size on disk __ MB.

## Known failure modes
(The ones you could NOT fix. Be specific, with examples.)

## Limitations
Language label is approximated from script/state; groundedness metric is an automatic proxy; test set is small (n=100, wide confidence intervals).
>>>>>>> 636a117453416b9acc904f03e04f4b699b0a41f9
