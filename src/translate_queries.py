"""English KCC query -> Hindi / Gujarati / Marathi (native script) with AI4Bharat IndicTrans2 (open, allowed by the brief).
Colab GPU. NOT tested on this machine. Adds column `query_native` -> data/kcc_translated.csv

  pip install -q transformers sentencepiece sacremoses nltk indic-nlp-library
  pip install -q git+https://github.com/VarunGumma/IndicTransToolkit.git      # (if this fails, see IndicTrans2 README)
  python src/translate_queries.py --input data/kcc_clean.csv --max-rows 4000

Each row is translated into the language of its ANSWER (row['lang']), so question and source snippet match.
These are MACHINE translations of operator-written English, not real farmer speech: say so in the report and
hand-check the 100 test items. Native/Roman numbers on this data measure robustness to script, not real field input.
"""
import argparse

import pandas as pd
import torch
from IndicTransToolkit.processor import IndicProcessor  # name per IndicTransToolkit README; check if import fails
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

CODES = {"hi": "hin_Deva", "gu": "guj_Gujr", "mr": "mar_Deva"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/kcc_clean.csv")
    ap.add_argument("--out", default="data/kcc_translated.csv")
    ap.add_argument("--model", default="ai4bharat/indictrans2-en-indic-dist-200M")
    ap.add_argument("--max-rows", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    df = pd.read_csv(a.input).fillna("")
    if len(df) > a.max_rows:
        df = df.sample(a.max_rows, random_state=42).reset_index(drop=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, trust_remote_code=True,
                                                  torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    ip = IndicProcessor(inference=True)

    df["query_native"] = ""
    for lang, code in CODES.items():
        idx = df.index[df["lang"] == lang].tolist()
        for s in range(0, len(idx), a.batch):
            ids = idx[s:s + a.batch]
            batch = ip.preprocess_batch(df.loc[ids, "query"].tolist(), src_lang="eng_Latn", tgt_lang=code)
            enc = tok(batch, truncation=True, padding="longest", max_length=128, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model.generate(**enc, num_beams=4, max_length=128, use_cache=False)
            dec = tok.batch_decode(out, skip_special_tokens=True)
            df.loc[ids, "query_native"] = ip.postprocess_batch(dec, lang=code)
        print(lang, len(idx), "translated")
    df.to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
