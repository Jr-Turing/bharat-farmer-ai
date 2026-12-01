"""Clean + de-duplicate raw KCC records. Writes data/kcc_clean.csv and data/cleaning_stats.json.

Usage:
  python src/clean_kcc.py --input data/raw/kcc.csv --states Gujarat Maharashtra "Uttar Pradesh" --max-block 400

Every count that goes in the report (rows dropped per step, near-duplicates removed) is saved to the stats file.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from common import lang_from_answer, normalise, script_of

# raw column name -> our name (case-insensitive; Kaggle/AIKosh dumps differ, edit if needed)
ALIASES = {
    "state": ["statename", "state", "state_name"],
    "district": ["districtname", "district", "district_name"],
    "crop": ["crop"],
    "category": ["category"],
    "query_type": ["querytype", "query_type"],
    "query": ["querytext", "query", "question", "query_text"],
    "answer": ["kccans", "answer", "kcc_ans", "kccanswer"],
    "sector": ["sector"],
}


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    low = {c.lower().replace(" ", ""): c for c in df.columns}
    out = {}
    for ours, names in ALIASES.items():
        for n in names:
            if n in low:
                out[ours] = df[low[n]]
                break
        else:
            out[ours] = pd.Series([""] * len(df))
    return pd.DataFrame(out)


def load_banned(path: Path):
    if not path.exists():
        return []
    return [l.strip().lower() for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def near_dedup(texts, thr=0.9, chunk=500):
    """Greedy near-duplicate removal: char n-gram TF-IDF cosine >= thr. Returns boolean keep mask."""
    n = len(texts)
    if n < 2:
        return [True] * n
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(texts)
    dropped = set()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        S = (X[s:e] @ X.T).tocsr()
        for i in range(s, e):
            if i in dropped:
                continue
            row = S[i - s]
            for j in row.indices[row.data >= thr]:
                if j > i:
                    dropped.add(int(j))
    return [i not in dropped for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data/kcc_clean.csv")
    ap.add_argument("--states", nargs="*", help="keep only these states (case-insens. substring)")
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=60)
    ap.add_argument("--near-thr", type=float, default=0.9)
    ap.add_argument("--max-block", type=int, default=400, help="cap rows per (crop,category) after dedup")
    ap.add_argument("--banned", default="data/banned_chemicals.txt")
    ap.add_argument("--drop-types", nargs="*", default=["weather"],
                    help="query_type substrings to drop (default: weather; also consider animal husbandry: out of scope)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    stats = {}
    raw = pd.read_csv(a.input, low_memory=False, on_bad_lines="skip")
    df = map_columns(raw)
    stats["rows_raw"] = len(df)

    for c in ["state", "district", "crop", "category", "query_type", "query", "answer", "sector"]:
        df[c] = df[c].fillna("").astype(str)
    df["query_norm"] = df["query"].map(normalise)
    df["answer_norm"] = df["answer"].map(normalise)

    if a.states:
        pat = "|".join(re.escape(s.lower()) for s in a.states)
        df = df[df["state"].str.lower().str.contains(pat)]
    stats["after_state_filter"] = len(df)

    nw = df["query_norm"].str.split().str.len().fillna(0)
    df = df[(nw >= a.min_words) & (nw <= a.max_words)]
    stats["after_length_filter"] = len(df)

    df = df[(df["crop"].str.strip() != "") & (df["query_type"].str.strip() != "")]
    stats["after_missing_label_filter"] = len(df)

    # junk: test calls, only digits/symbols
    junk = df["query_norm"].str.contains(r"^(?:test|testing|hello|hi|ok)\b", regex=True) | \
        ~df["query_norm"].str.contains(r"[^\W\d_]", regex=True)
    df = df[~junk]
    stats["after_junk_filter"] = len(df)

    # generic / content-free operator queries ("farmer asked query on weather") and unwanted query types
    generic = df["query_norm"].str.contains(r"^farmer asked (?:query )?(?:on|about|for) \w+\??$", regex=True)
    if a.drop_types:
        generic |= df["query_type"].str.lower().str.contains("|".join(re.escape(t.lower()) for t in a.drop_types))
    # out of scope per assignment section 8: veterinary / animal queries
    vet = df["sector"].str.lower().str.contains("animal|veterin|dairy|poultry|fisher") | \
        df["query_norm"].str.contains(r"veterinar|cattle|goat|buffalo|poultry|\bcow\b|\bhen\b|vaccinat")
    stats["dropped_veterinary_animal"] = int(vet.sum())
    generic |= vet
    stats["dropped_generic_or_unwanted_type"] = int(generic.sum())
    df = df[~generic]

    # some dumps store Devanagari answers as space-separated code points ("2350 2381 ..."): drop, not decode
    def mostly_codes(s):
        w = s.split()
        return len(w) > 0 and sum(x.isdigit() and len(x) == 4 for x in w) / len(w) >= 0.8
    codes = df["answer_norm"].map(mostly_codes)
    stats["dropped_numeric_encoded_answers"] = int(codes.sum())
    df = df[~codes]

    # language comes from the ANSWER script (queries are mostly English in real KCC)
    df["lang"] = [lang_from_answer(s, ans) for s, ans in zip(df["state"], df["answer"])]
    stats["dropped_answer_not_hi_gu_mr"] = int(df["lang"].isna().sum())
    df = df[df["lang"].notna()]
    stats["after_language_filter"] = len(df)

    # banned / restricted chemicals: drop any record whose query OR answer mentions them
    banned = load_banned(Path(a.banned))
    if banned:
        bpat = "|".join(re.escape(b) for b in banned)
        hit = df["query_norm"].str.contains(bpat) | df["answer_norm"].str.contains(bpat)
        stats["dropped_banned_chemical"] = int(hit.sum())
        df = df[~hit]

    before = len(df)
    df = df.drop_duplicates(subset=["query_norm"])
    stats["exact_duplicates_removed"] = before - len(df)

    # near-duplicates inside (crop, category) blocks, capped to keep it fast and balanced
    df["crop_n"] = df["crop"].map(normalise)
    df["qtype_n"] = df["query_type"].map(normalise)
    kept = []
    near_removed = 0
    for _, g in df.groupby(["crop_n", "qtype_n"], sort=False):
        if len(g) > a.max_block * 3:
            g = g.sample(a.max_block * 3, random_state=a.seed)
        mask = near_dedup(g["query_norm"].tolist(), a.near_thr)
        near_removed += len(mask) - sum(mask)
        g = g[mask]
        if len(g) > a.max_block:
            g = g.sample(a.max_block, random_state=a.seed)
        kept.append(g)
    df = pd.concat(kept) if kept else df.iloc[0:0]
    stats["near_duplicates_removed"] = near_removed
    stats["near_dup_method"] = f"char_wb 2-4gram TF-IDF cosine >= {a.near_thr}, within (crop,query_type) blocks"

    df["script"] = df["query"].map(script_of)
    df = df.reset_index(drop=True)
    df["id"] = ["kcc%06d" % i for i in range(len(df))]
    stats["rows_final"] = len(df)
    stats["by_script"] = df["script"].value_counts().to_dict()
    stats["by_lang"] = df["lang"].value_counts().to_dict()
    stats["n_crops"] = int(df["crop_n"].nunique())

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df[["id", "state", "district", "crop", "category", "query_type", "query", "answer",
        "query_norm", "script", "lang"]].to_csv(a.out, index=False)
    Path("data/cleaning_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
