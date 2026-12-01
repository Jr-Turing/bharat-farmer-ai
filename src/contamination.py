"""Test/train contamination check: exact (normalised) match + near-duplicate (char n-gram TF-IDF cosine).

  python src/contamination.py --train data/task1_train.jsonl data/task1_val.jsonl --test data/test_set_100.jsonl \
      --field query --thr 0.8
Writes outputs/contamination_report.json and exits 1 if anything overlaps (fix the test set, don't ignore it).
"""
import argparse
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from common import normalise


def read(paths, field):
    out = []
    for p in paths:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                out.append((d.get("id"), d[field]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--field", default="query")
    ap.add_argument("--thr", type=float, default=0.8)
    a = ap.parse_args()

    tr, te = read(a.train, a.field), read(a.test, a.field)
    trn = [normalise(t) for _, t in tr]
    ten = [normalise(t) for _, t in te]
    trset = set(trn)
    exact = [(te[i][0], ten[i]) for i in range(len(te)) if ten[i] in trset]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(trn + ten)
    S = vec.transform(ten) @ vec.transform(trn).T
    near = []
    S = S.tocsr()
    for i in range(len(te)):
        row = S[i]
        if row.nnz and row.data.max() >= a.thr:
            j = int(row.indices[row.data.argmax()])
            near.append({"test_id": te[i][0], "test": te[i][1], "train_id": tr[j][0], "train": tr[j][1],
                         "cosine": round(float(row.data.max()), 3)})

    rep = {"n_train": len(tr), "n_test": len(te), "method": f"normalised exact match + char_wb 2-4gram TF-IDF cosine >= {a.thr}",
           "exact_matches": len(exact), "near_matches": len(near), "near_examples": near[:20]}
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/contamination_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "near_examples"}, indent=2))
    sys.exit(1 if exact or near else 0)


if __name__ == "__main__":
    main()
