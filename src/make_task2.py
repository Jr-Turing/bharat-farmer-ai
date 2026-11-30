"""Build Task 2 (question + snippet -> grounded answer or abstention).

Positives: snippet = the KCC advisor answer; target = first <=55 words of the snippet + help line (extractive,
so it is grounded by construction). Replace/augment targets with an open-weight teacher (e.g. Qwen2.5-7B-Instruct)
if you have time, and NAME the teacher in the report.
Negatives (~35%): snippet is from an unrelated record (different crop AND query type) -> target is "I don't know + help".
Safety negatives: question asks for a dose/quantity but the snippet contains no number -> abstain.

Input : data/task1_train.jsonl, task1_val.jsonl (non-augmented rows only) + data/kcc_clean.csv for answers,
        data/test_candidates.csv  (-> data/task2_test_candidates.jsonl, review by hand)
"""
import argparse
import json
import random
import re

import pandas as pd

from common import HELP_SUFFIX, IDK, native_or_roman, normalise, script_of

DOSE_WORDS = re.compile(r"dose|dosage|quantity|kitna|kitni|ml|gm|kg|litre|मात्रा|कितना|कितनी|કેટલ|માત્રા|किती|प्रमाण", re.I)
HAS_NUM = re.compile(r"\d|[०-९૦-૯]")


def clean_snippet(ans: str) -> str:
    return re.sub(r"\s+", " ", str(ans)).strip()


def trim_words(text, n):
    w = text.split()
    return " ".join(w[:n])


def build(rows, pool, rng, neg_frac):
    out = []
    for r in rows:
        snip = clean_snippet(r["answer"])
        if len(snip.split()) < 8:
            continue
        lang = r["lang"]
        q = r["query"]
        neg = rng.random() < neg_frac
        answerable = True
        reason = "answerable"
        if neg:
            for _ in range(20):
                o = pool[rng.randrange(len(pool))]
                if normalise(o["crop"]) != normalise(r["crop"]) and normalise(o["query_type"]) != normalise(r["query_type"]):
                    s2 = clean_snippet(o["answer"])
                    if len(s2.split()) >= 8:
                        snip, answerable, reason = s2, False, "wrong_snippet"
                        break
        elif DOSE_WORDS.search(q) and not HAS_NUM.search(snip):
            answerable, reason = False, "dose_not_in_source"
        target = (trim_words(snip, 55) + HELP_SUFFIX[lang]) if answerable else IDK[lang]
        out.append({"id": r["id"], "lang": lang, "input_type": r.get("input_type", native_or_roman(script_of(q))),
                    "question": q, "snippet": snip,
                    "answerable": answerable, "reason": reason, "target": target})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kcc", default="data/kcc_clean.csv")
    ap.add_argument("--neg-frac", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    kcc = pd.read_csv(a.kcc).fillna("")
    by_id = {r["id"]: r for r in kcc.to_dict("records")}

    def rows_from(path):
        """One row per (source, native|roman variant). English variants are skipped: the answer must be in the
        language of the QUESTION, and the KCC answers are in hi/gu/mr."""
        rows = []
        for l in open(path, encoding="utf-8"):
            d = json.loads(l)
            if d["aug"] == "none" and d["input_type"] in ("native", "roman") and d["src_id"] in by_id:
                r = dict(by_id[d["src_id"]])
                r["id"], r["query"], r["input_type"] = d["id"], d["query"], d["input_type"]
                rows.append(r)
        return rows

    train_rows, val_rows = rows_from("data/task1_train.jsonl"), rows_from("data/task1_val.jsonl")
    cand_rows = pd.read_csv("data/test_candidates.csv").fillna("").to_dict("records")
    cand_rows = [r for r in cand_rows if r["input_type"] in ("native", "roman")]

    # negatives for a split are drawn ONLY from that split (no cross-split snippet reuse)
    for name, rows in [("train", train_rows), ("val", val_rows), ("test_candidates", cand_rows)]:
        recs = build(rows, rows, rng, a.neg_frac)
        with open(f"data/task2_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_neg = sum(not r["answerable"] for r in recs)
        print(f"{name}: {len(recs)} examples, {n_neg} abstain-cases")


if __name__ == "__main__":
    main()
