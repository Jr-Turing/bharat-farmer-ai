"""Step 2: Run all 3 required baselines on data/test_100.jsonl."""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import torch
from rapidfuzz import fuzz, process
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import (
    BASE_MODEL_ID,
    DATA_DIR,
    HELPLINE_TEXT,
    LARGE_BASELINE_MODEL_ID,
    RESULTS_DIR,
    TASK1_SYSTEM_PROMPT,
    TASK2_SYSTEM_PROMPT,
)

CROP_LEXICON = {
    "wheat": ["wheat", "gehu", "gehun", "gahu", "ghau", "गेहूं", "गहू", "ઘઉં", "गव्हा"],
    "rice": ["rice", "paddy", "dhan", "dangar", "bhat", "धान", "भात", "ડાંગર"],
    "cotton": ["cotton", "kapas", "kapasi", "कपास", "कापूस", "कपाशी", "કપાસ"],
    "potato": ["potato", "aloo", "alu", "bataka", "batata", "आलू", "बटाटा", "બટાકા"],
    "tomato": ["tomato", "tamatar", "टमाटर", "टोमॅटो", "ટામેટા"],
    "onion": ["onion", "pyaz", "kanda", "dungali", "प्याज", "कांदा", "कांद्या", "ડુંગળી"],
    "mustard": ["mustard", "sarso", "sarson", "सरसों", "રાયડો"],
    "sugarcane": ["sugarcane", "ganna", "us ", "गन्ना", "ऊस", "શેરડી"],
    "brinjal": ["brinjal", "baingan", "बैंगन"],
    "mango": ["mango", "aam", "आम"],
    "maize": ["maize", "makka", "मक्का"],
    "groundnut": ["groundnut", "mungfali", "magfali", "मूंगफली", "મગફળી"],
    "soybean": ["soybean", "soyabean", "सोयाबीन"],
    "chilli": ["chilli", "mirch", "मिर्च"],
    "banana": ["banana", "kela", "केला"],
}

CATEGORY_RULES = {
    "Out of Scope": ["gay ", "bhains", "गाय", "भैंस", "ગાય", "loan", "karj", "emi", "उल्टी", "चक्कर"],
    "Plant Protection": ["kida", "keeda", "pest", "disease", "rog", "dawai", "spray", "ratua", "jhulsa", "sundi", "iyal", "karpa", "bondali", "कीड़ा", "रोग", "दवा", "જીવાત", "ઇયળ", "रोगा"],
    "Nutrient Management": ["khad", "khat", "urea", "dap", "zinc", "fertilizer", "खाद", "यूरिया", "ખાતર", "खत"],
    "Weather": ["barish", "rain", "mausam", "weather", "varsad", "paus", "बारिश", "मौसम", "વરસાદ", "पाऊस"],
    "Government Schemes": ["pm-kisan", "pm kisan", "pmkisan", "pmfby", "bima", "scheme", "yojana", "soil health", "subsidy", "किस्त", "योजना", "बीमा", "યોજના", "हप्ता"],
    "Market Information": ["bhav", "mandi", "rate", "price", "yard", "भाव", "मंडी", "ભાવ", "बाजार"],
    "Water Management": ["sinchai", "pani", "irrigation", "drip", "piyat", "thibak", "सिंचाई", "पानी", "પિયત", "ठिबक"],
    "Seeds and Varieties": ["beej", "seed", "variety", "kism", "biyaran", "बीज", "किस्म", "બિયારણ"],
}


def non_ml_task1(query: str) -> Dict[str, str]:
    q = f" {query.lower()} "
    detected_crop, best_score = "Unknown", 0
    for crop, aliases in CROP_LEXICON.items():
        match = process.extractOne(q, aliases, scorer=fuzz.partial_ratio)
        if match and match[1] > best_score and match[1] >= 82:
            best_score = match[1]
            detected_crop = crop.title()

    detected_cat = "Cultural Practices"
    for cat, kws in CATEGORY_RULES.items():
        if any(kw in q for kw in kws):
            detected_cat = cat
            break
    return {"crop": detected_crop, "query_category": detected_cat, "specific_entity": "rule_match"}


def non_ml_task2(query: str, snippet: str, lang: str) -> str:
    helpline = HELPLINE_TEXT.get(lang, HELPLINE_TEXT["en"])
    if not snippet or snippet.strip() == "[NO RELEVANT SNIPPET FOUND]":
        return f"I do not know because no supporting source snippet is available. {helpline}"
    q_tokens = set(re.findall(r"\w+", query.lower()))
    s_tokens = set(re.findall(r"\w+", snippet.lower()))
    if len(q_tokens & s_tokens) / max(1, len(q_tokens)) < 0.15:
        return f"I do not know because the provided snippet does not match the question. {helpline}"
    return f"{' '.join(snippet.split()[:45])} {helpline}"


def run_llm_baseline(model_id: str, test_items: List[Dict], load_4bit: bool = True) -> List[Dict]:
    print(f"Loading baseline model: {model_id} (4-bit={load_4bit})")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    ) if load_4bit else None

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_cfg, device_map="auto", dtype=torch.float16
    )
    model.eval()
    preds = []
    for item in test_items:
        t1_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": TASK1_SYSTEM_PROMPT}, {"role": "user", "content": item["query"]}],
            tokenize=False, add_generation_prompt=True,
        )
        t1_in = tokenizer(t1_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            t1_out = model.generate(**t1_in, max_new_tokens=96, do_sample=False)
        t1_raw = tokenizer.decode(t1_out[0][t1_in["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        t2_u = f"Question: {item['query']}\nReference snippet: {item.get('reference_snippet', '[NO RELEVANT SNIPPET FOUND]')}"
        t2_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": TASK2_SYSTEM_PROMPT}, {"role": "user", "content": t2_u}],
            tokenize=False, add_generation_prompt=True,
        )
        t2_in = tokenizer(t2_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            t2_out = model.generate(**t2_in, max_new_tokens=140, do_sample=False)
        t2_raw = tokenizer.decode(t2_out[0][t2_in["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        preds.append({"id": item["id"], "task1_pred_raw": t1_raw, "task2_pred": t2_raw})

    del model
    torch.cuda.empty_cache()
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_jsonl", type=str, default=str(DATA_DIR / "test_100.jsonl"))
    parser.add_argument("--which", choices=["non_ml", "base_slm", "large_7b", "all"], default="non_ml")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with Path(args.test_jsonl).open("r", encoding="utf-8") as f:
        test_items = [json.loads(line) for line in f if line.strip()]

    if args.which in ("non_ml", "all"):
        out = [
            {
                "id": item["id"],
                "task1_pred_raw": json.dumps(non_ml_task1(item["query"]), ensure_ascii=False),
                "task2_pred": non_ml_task2(item["query"], item.get("reference_snippet", ""), item.get("language", "en")),
            }
            for item in test_items
        ]
        p = RESULTS_DIR / "preds_baseline_non_ml.jsonl"
        p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
        print("Saved:", p)

    if args.which in ("base_slm", "all"):
        out = run_llm_baseline(BASE_MODEL_ID, test_items, load_4bit=True)
        p = RESULTS_DIR / "preds_baseline_base_slm.jsonl"
        p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
        print("Saved:", p)

    if args.which in ("large_7b", "all"):
        out = run_llm_baseline(LARGE_BASELINE_MODEL_ID, test_items, load_4bit=True)
        p = RESULTS_DIR / "preds_baseline_large_7b.jsonl"
        p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
        print("Saved:", p)


if __name__ == "__main__":
    main()
