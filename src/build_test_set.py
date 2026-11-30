"""Merge your HAND-REVIEWED data/test_candidates.csv with Task 2 fields -> data/test_set_100.jsonl.

Workflow: open data/test_candidates.csv in a spreadsheet, fix wrong crop / query_type labels, set column
`keep` to 0 for bad rows (unreadable, off-topic, banned chemical, medical/vet), and write short notes in `notes`
(these notes = the labelling notes you must submit). Then run this script.

Keeps a mix: >= --min-roman Roman-script items, and abstain cases from task2 candidates.
"""
import argparse
import json

import pandas as pd

from common import normalise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min-roman", type=int, default=25)
    ap.add_argument("--category-col", default="query_type")
    a = ap.parse_args()

    c = pd.read_csv("data/test_candidates.csv").fillna("")
    if "keep" in c.columns:
        c = c[c["keep"].astype(str) != "0"]
    t2 = {}
    for l in open("data/task2_test_candidates.jsonl", encoding="utf-8"):
        d = json.loads(l)
        t2[d["id"]] = d
    c = c[c["id"].isin(t2)]
    roman = c[c["input_type"] == "roman"]
    rest = c[c["input_type"] != "roman"]
    pick = pd.concat([roman.head(a.min_roman), rest]).head(a.n)
    if len(pick) < a.n:
        pick = pd.concat([pick, roman.iloc[a.min_roman:]]).head(a.n)

    with open("data/test_set_100.jsonl", "w", encoding="utf-8") as f:
        for _, r in pick.iterrows():
            d = t2[r["id"]]
            f.write(json.dumps({
                "id": r["id"], "query": r["query"], "question": r["query"],
                "crop": normalise(r["crop"]), "query_category": normalise(r[a.category_col]),
                "specific_entity": None, "input_type": r["input_type"], "lang": r["lang"],
                "query_english": r.get("query_english", ""),
                "snippet": d["snippet"], "answerable": d["answerable"], "target": d["target"],
                "notes": r.get("notes", "")}, ensure_ascii=False) + "\n")
    print(f"wrote {len(pick)} items, roman={int((pick['input_type']=='roman').sum())}")


if __name__ == "__main__":
    main()
