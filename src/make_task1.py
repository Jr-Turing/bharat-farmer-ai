"""Build Task 1 (query -> JSON) data.

Real KCC queries are mostly English, so each source row yields up to 3 INPUT VARIANTS:
  english : the original QueryText                         (input_type = "english")
  native  : machine translation (translate_queries.py)     (input_type = "native")
  roman   : native text transliterated to Roman script     (input_type = "roman")
All variants of one source row stay in the SAME split (no leakage between train and test).

Outputs: data/task1_train.jsonl, data/task1_val.jsonl, data/test_candidates.csv
         (YOU hand-review test_candidates.csv -> build_test_set.py -> data/test_set_100.jsonl)
Input  : data/kcc_translated.csv if present (else data/kcc_clean.csv: english variant only).
"""
import argparse
import json
import os
import random
from pathlib import Path

import pandas as pd

from common import normalise, script_of


def load_entities(path):
    p = Path(path)
    if not p.exists():
        return []
    ents = [normalise(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    return sorted(set(ents), key=len, reverse=True)


def find_entity(qnorm, ents):
    for e in ents:
        if e in qnorm:
            return e
    return None


def add_typos(text, rng, p=0.06):
    out = []
    for ch in text:
        r = rng.random()
        if ch == " " or r >= p:
            out.append(ch)
        elif r < p / 2:
            continue                      # delete
        else:
            out.append(ch + ch)           # double
    s = "".join(out)
    if len(s) > 4 and rng.random() < 0.5:
        i = rng.randrange(1, len(s) - 2)
        s = s[:i] + s[i + 1] + s[i] + s[i + 2:]  # swap two adjacent chars
    return s


def to_roman(text):
    """Native (Devanagari/Gujarati) -> Roman, rough. None if indic_transliteration missing or text not native."""
    sc = script_of(text)
    if sc not in ("devanagari", "gujarati"):
        return None
    try:
        from indic_transliteration import sanscript
    except ImportError:
        return None
    src = sanscript.DEVANAGARI if sc == "devanagari" else sanscript.GUJARATI
    r = sanscript.transliterate(text, src, sanscript.ITRANS).lower()
    r = r.replace("~n", "n").replace("aa", "a").replace("ii", "i").replace("uu", "u")
    return "".join(c for c in r if c.isalnum() or c == " ").strip() or None


def variants(row):
    v = {"english": str(row["query"])}
    qn = str(row.get("query_native", "") or "")
    if qn and script_of(qn) in ("devanagari", "gujarati"):
        v["native"] = qn
        rm = to_roman(qn)
        if rm:
            v["roman"] = rm
    return v


def rec(row, query, input_type, aug, ents, category_col):
    return {
        "id": f"{row['id']}_{input_type}" + ("" if aug == "none" else "_" + aug),
        "src_id": row["id"], "query": query,
        "crop": normalise(row["crop"]), "query_category": normalise(row[category_col]),
        "specific_entity": find_entity(normalise(query), ents),
        "input_type": input_type, "lang": row["lang"], "aug": aug,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--category-col", default="query_type", choices=["query_type", "category"])
    ap.add_argument("--entities", default="data/entities.txt")
    ap.add_argument("--n-test-candidates", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.08)
    ap.add_argument("--typo-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    path = a.input or ("data/kcc_translated.csv" if os.path.exists("data/kcc_translated.csv") else "data/kcc_clean.csv")
    df = pd.read_csv(path).fillna("")
    if "query_native" not in df.columns:
        df["query_native"] = ""
    print("reading", path)
    ents = load_entities(a.entities)

    # test candidates: only rows that HAVE a native translation (task 2 needs question language == answer language)
    has_native = df[df["query_native"].map(lambda q: script_of(str(q)) in ("devanagari", "gujarati"))]
    if len(has_native) == 0:
        print("WARNING: no native translations found -> test candidates will be English-only. Run translate_queries.py first.")
        has_native = df
    cand = has_native.sample(min(len(has_native), a.n_test_candidates), random_state=a.seed).copy()
    chosen, itype = [], []
    for _, r in cand.iterrows():
        v = variants(r)
        weights = {"native": 0.5, "roman": 0.5} if "native" in v else {"english": 1.0}
        k = rng.choices(list(weights), weights=list(weights.values()))[0]
        if k not in v:
            k = "native" if "native" in v else "english"
        chosen.append(v[k]); itype.append(k)
    cand["query_english"] = cand["query"]
    cand["query"] = chosen
    cand["input_type"] = itype
    cand["notes"] = ""
    cand["keep"] = 1
    cand.to_csv("data/test_candidates.csv", index=False)

    pool = df[~df["id"].isin(cand["id"])].sample(frac=1, random_state=a.seed).reset_index(drop=True)
    n_val = int(len(pool) * a.val_frac)
    val, train = pool.iloc[:n_val], pool.iloc[n_val:]

    def build(rows, with_typos):
        out = []
        for _, r in rows.iterrows():
            for k, q in variants(r).items():
                out.append(rec(r, q, k, "none", ents, a.category_col))
                if with_typos and k in ("english", "roman") and rng.random() < a.typo_frac:
                    out.append(rec(r, add_typos(q, rng), k, "typo", ents, a.category_col))
        return out

    def dump(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tr, va = build(train, True), build(val, False)
    dump("data/task1_train.jsonl", tr)
    dump("data/task1_val.jsonl", va)
    from collections import Counter
    print(f"train={len(tr)} {dict(Counter(r['input_type'] for r in tr))} | val={len(va)} | "
          f"test_candidates={len(cand)} {dict(Counter(itype))}")
    if not any(r["input_type"] == "roman" for r in tr):
        print("NOTE: no Roman variants (pip install indic-transliteration, then re-run).")


if __name__ == "__main__":
    main()
