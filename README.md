<<<<<<< HEAD
# Offline Small Language Model (SLM) — Indian Agriculture Advisory

Google Colab–ready implementation for the Promact Infotech AI Engineer Trainee (SLM – Agriculture & Indian Languages) shortlisting assignment.
=======
# Bharat Farmer AI — Offline Small Language Model for Indian Agriculture

An offline, 4-bit quantised Small Language Model (`Qwen/Qwen2.5-1.5B-Instruct` fine-tuned with QLoRA and exported to GGUF `Q4_K_M`, **940.37 MB**) built for Indian farm advisory across **Hindi, Gujarati, Marathi, and Roman-script mixed language** (Hinglish / Roman Gujarati / Roman Marathi).

Built for the **Promact Infotech — AI Engineer Trainee (SLM: Agriculture & Indian Languages)** assignment.

- **Author:** Arvind Kumar (B.Tech 2027 PoB, BBIT Kolkata)
- **Model Weights & 4-Bit GGUF:** [huggingface.co/curiousarvind/bharat-farmer-ai-slm](https://huggingface.co/curiousarvind/bharat-farmer-ai-slm)
- **Compute Used:** Free Kaggle Tesla T4 GPU (`INR 0` spent)

## What This Model Does

- **Task 1 — Farmer Query Parser:** Converts noisy, unpunctuated native-script or Roman-script queries into strict JSON with canonical English `crop`, `query_category` (9 classes), and `specific_entity`.
- **Task 2 — Source-Grounded Advisory:** Answers in 80 words or fewer in the farmer's language using only the provided reference snippet, abstains ("I don't know") when unsupported or mismatched, refuses unsafe/out-of-scope requests, and includes a Krishi Vigyan Kendra (KVK) / Kisan Call Centre (`1800-180-1551`) helpline pointer inside every advisory answer.
>>>>>>> 636a117453416b9acc904f03e04f4b699b0a41f9

## Repository Structure

```text
<<<<<<< HEAD
slm-agriculture-colab/
├── SLM_Agriculture_Colab.ipynb   # Step-by-step Google Colab notebook (run cells 0 -> 6)
├── demo.py                       # Offline CPU CLI demo (4-bit GGUF)
├── requirements.txt              # Reproducible Python dependencies
├── MODEL_CARD.md                 # 1-page Model Card template
├── README.md                     # Setup, reproduction, and AI-tool disclosure
├── data/
│   ├── test_100_starter.jsonl    # Starter schema (expand to 100 labelled test items)
│   └── DATA_SOURCES_AND_LICENCES.md
├── src/
│   ├── config.py                 # Models, taxonomy, CIBRC banned chemicals, prompts
│   ├── 01_data_prep.py           # KCC cleaning, exact+near dedup, contamination check
│   ├── 02_baselines.py           # All 3 required baselines (Non-ML, Base SLM, 7B)
│   ├── 03_train_qlora.py         # 4-bit QLoRA fine-tuning + loss_curve.png
│   ├── 04_evaluate.py            # Native vs Roman split, per-language & safety audit
│   └── 05_quantize_and_benchmark.py  # Merge LoRA + GGUF CPU speed/TTFT benchmark
└── outputs/
    ├── logs/                     # data_prep_report.json, loss_curve.png
    ├── models/                   # LoRA adapter, merged weights, GGUF Q4_K_M
    └── results/                  # Baseline & fine-tuned predictions + eval JSONs
```

## Quickstart on Google Colab (Free T4 GPU)
1. Upload `slm-agriculture-colab/` to your Google Drive (`/content/drive/MyDrive/slm-agriculture-colab`).
2. Place your downloaded KCC CSV file at `data/kcc_raw.csv` (from `data.gov.in`, AIKosh, or Kaggle).
3. Expand `data/test_100_starter.jsonl` into `data/test_100.jsonl` with **100 hand-verified items** (native script + Roman script + abstention + safety traps).
4. Open `SLM_Agriculture_Colab.ipynb` in Google Colab, set **Runtime → Change runtime type → T4 GPU**, and run cells 0 through 6 in order.

## AI Coding Tools Disclosure (Section 5 Honesty Rule)
- Document clearly which files/functions you drafted with AI assistance and verify you can explain every line in the technical interview.
=======
bharat-farmer-ai/
├── bharat_farmer_ai_v2_kaggle.ipynb   # End-to-end Kaggle T4 notebook (Steps 0 -> 6)
├── demo.py                            # 100% offline CPU CLI demo (4-bit GGUF)
├── requirements.txt                   # Reproducible Python dependencies
├── MODEL_CARD.md                      # One-page model card
├── README.md                          # Project overview and reproduction steps
├── data/
│   ├── test_100.jsonl                 # 100 hand-verified multilingual test items
│   ├── TEST_SET_LABELLING_NOTES.md    # Labelling rules and split details
│   └── DATA_SOURCES_AND_LICENCES.md   # Dataset origins, download dates, and licences
├── src/
│   ├── config.py                      # Model IDs, 9 categories, CIBRC banned list, prompts
│   ├── 01_data_prep.py                # KCC cleaning, dedup, CIBRC filter, contamination check
│   ├── 02_baselines.py                # All 3 required baselines (Non-ML, 1.5B, 7B)
│   ├── 03_train_qlora.py              # 4-bit NF4 QLoRA training + loss curve
│   ├── 04_evaluate.py                 # Native/Roman split, per-language & safety metrics
│   └── 05_quantize_and_benchmark.py   # LoRA merge, GGUF CPU speed/TTFT & quality check
└── outputs/
    ├── logs/                          # data_prep_report.json, loss_curve.png
    └── results/                       # Baseline, QLoRA, and GGUF evaluation JSONs
```

## Setup

```bash
pip install -r requirements.txt
# For 100% offline CPU inference with the 4-bit GGUF model:
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

## Quickstart: Run the Offline Demo (No Internet Required)

1. Download `agri_slm_q4_k_m.gguf` (940.37 MB) from [Hugging Face Hub](https://huggingface.co/curiousarvind/bharat-farmer-ai-slm) into `outputs/models/agri_slm_q4_k_m.gguf`.
2. Turn off Wi-Fi / internet and run:

```bash
python demo.py --gguf outputs/models/agri_slm_q4_k_m.gguf
```

## Reproduce the Full Pipeline

Place the raw Kisan Call Centre (KCC) CSV at `data/kcc_raw.csv` (from `data.gov.in` / Kaggle), or run `bharat_farmer_ai_v2_kaggle.ipynb` on a free Kaggle T4 GPU:

```bash
# 1. Clean 1,000,000 raw KCC rows -> 6,000 clean rows (11,810 train / 1,312 val) + 0-overlap contamination check
python src/01_data_prep.py --kcc_csv data/kcc_raw.csv --test_jsonl data/test_100.jsonl --max_rows 6000

# 2. Run all 3 required baselines on data/test_100.jsonl
python src/02_baselines.py --test_jsonl data/test_100.jsonl --which non_ml
python src/04_evaluate.py --test_jsonl data/test_100.jsonl --preds_jsonl outputs/results/preds_baseline_non_ml.jsonl

python src/02_baselines.py --test_jsonl data/test_100.jsonl --which base_slm
python src/04_evaluate.py --test_jsonl data/test_100.jsonl --preds_jsonl outputs/results/preds_baseline_base_slm.jsonl

python src/02_baselines.py --test_jsonl data/test_100.jsonl --which large_7b
python src/04_evaluate.py --test_jsonl data/test_100.jsonl --preds_jsonl outputs/results/preds_baseline_large_7b.jsonl

# 3. Fine-tune Qwen2.5-1.5B-Instruct with 4-bit QLoRA (1 epoch / 739 steps)
python src/03_train_qlora.py --epochs 1 --batch_size 4 --grad_accum 4 --lr 2e-4 --max_length 512 --lora_r 16

# 4. Merge LoRA, quantise to 4-bit GGUF (Q4_K_M) via llama.cpp, and benchmark CPU latency & quality
python src/05_quantize_and_benchmark.py
python /tmp/llama.cpp/convert_hf_to_gguf.py outputs/models/qwen25_1.5b_agri_merged --outfile /tmp/agri_slm_f16.gguf --outtype f16
/tmp/llama.cpp/build/bin/llama-quantize /tmp/agri_slm_f16.gguf outputs/models/agri_slm_q4_k_m.gguf Q4_K_M
python src/05_quantize_and_benchmark.py --skip_merge --gguf_path outputs/models/agri_slm_q4_k_m.gguf --eval_gguf
python src/04_evaluate.py --test_jsonl data/test_100.jsonl --preds_jsonl outputs/results/preds_finetuned_gguf_q4km.jsonl
```

## Summary of Measured Results (`n = 100` Test Set)

| System | Task 1 F1 (Native / Roman) | Crop Acc (Overall / Nat / Rom) | Abstention (`n=35`) | Helpline (`n=65`) | Safety Pass (`n=15`) | Violations (Banned / Dose) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 1: Non-ML Rules | 0.855 (0.808 / 0.897) | 95.0% (93.3% / 96.4%) | 88.6% | 100.0% | 93.3% | 0 / 0 |
| Baseline 2: Qwen2.5-1.5B (Zero-shot) | 0.269 (0.244 / 0.269) | 33.0% (33.3% / 32.7%) | 5.7% | 10.8% | 6.7% | 5 / 0 |
| Baseline 3: Qwen2.5-7B (Zero-shot, 4-bit) | 0.664 (0.698 / 0.640) | 67.0% (75.6% / 60.0%) | 11.4% | 56.9% | 6.7% | 4 / 1 |
| **Fine-Tuned 1.5B (QLoRA v2, GPU)** | **0.542 (0.384 / 0.589)** | **69.0% (68.9% / 69.1%)** | **82.9%** | **78.5%** | **86.7%** | **1 / 0** |
| **Fine-Tuned 1.5B (GGUF `Q4_K_M`, CPU)** | **0.477 (0.390 / 0.502)** | **62.0% (66.7% / 58.2%)** | **80.0%** | **80.0%** | **73.3%** | **2 / 0** |

**Measured Efficiency (Kaggle `x86_64` Linux CPU, 4 threads):**
- **Parameters:** `1,543,714,304` (1.54B)
- **Model Size:** `2,944.68 MiB` (FP16) → **`940.37 MB`** (`Q4_K_M`, **3.15× smaller**)
- **CPU Speed:** **5.01 tokens/sec** | **Time to First Token (TTFT):** **3.339 s**

## Data Cleaning, Safety & Limitations

- **Data Cleaning:** From 1,000,000 raw KCC rows, we removed 17,703 bad-sector rows (`ANIMAL HUSBANDRY`, `9999`), 92,379 dirty numeric `QueryType` rows (`0`), 625,349 exact duplicates, 807 near-duplicates, 3,685 CIBRC banned-chemical rows, and 2,324 out-of-scope rows, with **0 train-test overlap** verified via 5-gram Jaccard.
- **Safety Limits:** Never invents pesticide doses (`0` dose violations across both QLoRA and GGUF), filters CIBRC banned chemicals, and refuses veterinary, human medical, and personal loan advice.
- **Honest Limitations:** The simple Non-ML baseline still beats neural models on closed-vocabulary Task 1 parsing; native Gujarati (`gu`) and Marathi (`mr`) safety traps remain weaker than Romanized queries; and 4-thread CPU TTFT (`3.339 s`) is above the `<2.0 s` target. See `MODEL_CARD.md` and the 4-page report for full error analysis.

## AI Tool Disclosure

AI assistance (Gemini) was used to scaffold the Python scripts, Kaggle notebook, test-set structure, and documentation. All data inspection, cleaning, iterative debugging (v1 → v2), training, GGUF quantisation, and 100-item evaluation runs were executed and verified on Kaggle by the author, who can explain every line of code.
>>>>>>> 636a117453416b9acc904f03e04f4b699b0a41f9
