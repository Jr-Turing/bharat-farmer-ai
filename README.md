# Offline Small Language Model (SLM) — Indian Agriculture Advisory

Google Colab–ready implementation for the Promact Infotech AI Engineer Trainee (SLM – Agriculture & Indian Languages) shortlisting assignment.

## Repository Structure

```text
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
