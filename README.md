# Bharat Farmer AI – Offline Agricultural Assistant

**Tech stack:** Python, Hugging Face, PyTorch, LoRA, FAISS, Streamlit, llama.cpp

Offline small-language-model farm advisory for Hindi / Gujarati / Marathi (native + Roman script).
Promact SLM Assignment: Agriculture.

* **Task 1** raw farmer query -> `{crop, query_category, specific_entity}`
* **Task 2** question + source snippet -> grounded answer (<=80 words, same language) or "I don't know" + KVK / Kisan Call Centre 1800-180-1551

> Fill in: base model, final numbers, where AI tools were used (see "AI tool disclosure").

## Data design (read this)
Real KCC `QueryText` is mostly **English**; `KccAns` is in the regional language. So: the language of a record = script of
its answer; native-script questions are **machine-translated** (IndicTrans2) and Roman ones are **transliterated from those**.
Task 1 is therefore reported for `english` / `native` / `roman` inputs, and the report must say native/Roman inputs are
synthetic, hand-checked on the 100 test items. Easiest run: `notebooks/colab_runbook.ipynb`.

## Setup
```bash
pip install -r requirements.txt          # CPU parts: pandas, scikit-learn
pip install transformers peft trl bitsandbytes datasets accelerate   # training (Colab/Kaggle GPU)
```

## Reproduce (run from repo root)
```bash
# 0. download real KCC (public HF mirror of data.gov.in), record it in DATA_SOURCES.md
python src/download_kcc.py --states GUJARAT MAHARASHTRA "UTTAR PRADESH" --per-state 60000
python src/clean_kcc.py --input data/raw/kcc.csv --max-block 300
python src/translate_queries.py --input data/kcc_clean.csv --max-rows 4000   # GPU: English -> hi/gu/mr
python src/make_task1.py          # -> data/task1_{train,val}.jsonl + data/test_candidates.csv
python src/make_task2.py          # -> data/task2_*.jsonl
# 1. HAND-REVIEW data/test_candidates.csv (fix labels, keep=0 for bad rows, write notes) then:
python src/build_test_set.py      # -> data/test_set_100.jsonl
python src/contamination.py --train data/task1_train.jsonl data/task1_val.jsonl --test data/test_set_100.jsonl
python src/contamination.py --train data/task2_train.jsonl data/task2_val.jsonl --test data/test_set_100.jsonl --field snippet
# 2. baselines (3 required)
python src/baselines.py task1 --train data/task1_train.jsonl --test data/test_set_100.jsonl      # no-model
python src/baselines.py task2 --val data/task2_val.jsonl --test data/test_set_100.jsonl
python src/predict.py --task task1 --model Qwen/Qwen2.5-1.5B-Instruct --test data/test_set_100.jsonl --tag base1.5b
python src/predict.py --task task1 --model Qwen/Qwen2.5-7B-Instruct --load-4bit --test data/test_set_100.jsonl --tag qwen7b
# 3. train
python src/train_qlora.py --task task1 --train data/task1_train.jsonl --val data/task1_val.jsonl --out outputs/lora_task1
python src/train_qlora.py --task task2 --train data/task2_train.jsonl --val data/task2_val.jsonl --out outputs/lora_task2
python src/predict.py --task task1 --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/lora_task1 --test data/test_set_100.jsonl --tag ft
# 4. score every system the same way
python src/eval.py task1 --pred outputs/pred_task1_ft.jsonl
python src/eval.py task2 --pred outputs/pred_task2_ft.jsonl
```

## Quantise + offline demo
```bash
# merge the adapter, then convert with llama.cpp (git clone https://github.com/ggerganov/llama.cpp)
python llama.cpp/convert_hf_to_gguf.py outputs/merged_task1 --outfile models/bharat-farmer-f16.gguf
./llama.cpp/build/bin/llama-quantize models/bharat-farmer-f16.gguf models/bharat-farmer-q4_k_m.gguf Q4_K_M
python demo.py --model models/bharat-farmer-q4_k_m.gguf --task parse --text "gehu me peela patta ho gaya"
```
Report measured: file size, RAM, first-token latency, tok/s, **and the machine used**; compare quality fp16 vs Q4.

## Data, safety, honesty
See `DATA_SOURCES.md`, `MODEL_CARD.md`, `report/`. Banned/restricted chemicals are filtered from training data
(`data/banned_chemicals.txt` is a starter list: verify against CIB&RC). The model must never output a dose
not present in the snippet (tested in `tests/safety_prompts.jsonl`).

## AI tool disclosure
(Write exactly where you used Claude/Copilot etc. and make sure you can explain every line.)
# Bharat Farmer AI
