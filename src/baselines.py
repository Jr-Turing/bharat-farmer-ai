"""Baseline 3 (no model): rules/ML-free-of-LLM baselines.

Task 1: char TF-IDF + LinearSVC for crop and for query_category.
Task 2: retrieval-only: copy the first sentences of the snippet, abstain if question<->snippet similarity is low.

  python src/baselines.py task1 --train data/task1_train.jsonl --test data/test_set_100.jsonl
  python src/baselines.py task2 --val data/task2_val.jsonl --test data/test_set_100_task2.jsonl
Predictions go to outputs/pred_<task>_baseline.jsonl; score them with eval.py.
"""
import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from common import HELP_SUFFIX, IDK, normalise


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def task1(a):
    tr, te = read(a.train), read(a.test)
    X = [normalise(r["query"]) for r in tr]
    models = {}
    for f in ("crop", "query_category"):
        models[f] = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
                                  LinearSVC()).fit(X, [r[f] for r in tr])
    Xt = [normalise(r["query"]) for r in te]
    preds = {f: m.predict(Xt) for f, m in models.items()}
    out = []
    for i, r in enumerate(te):
        r = dict(r)
        r["pred"] = {"crop": preds["crop"][i], "query_category": preds["query_category"][i], "specific_entity": None}
        out.append(r)
    return out


def sim(q, s, vec):
    return float(cosine_similarity(vec.transform([normalise(q)]), vec.transform([normalise(s)]))[0, 0])


def task2(a):
    val, te = read(a.val), read(a.test)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(
        [normalise(r["question"]) for r in val] + [normalise(r["snippet"]) for r in val])
    # pick abstention threshold on VALIDATION data only
    sims = [(sim(r["question"], r["snippet"], vec), r["answerable"]) for r in val]
    best_t, best_acc = 0.0, -1
    for t in [x / 100 for x in range(0, 60, 2)]:
        acc = sum((s >= t) == ans for s, ans in sims) / max(1, len(sims))
        if acc > best_acc:
            best_t, best_acc = t, acc
    print(f"abstain threshold={best_t} (val acc {best_acc:.3f})")
    out = []
    for r in te:
        r = dict(r)
        if sim(r["question"], r["snippet"], vec) >= best_t:
            r["pred"] = " ".join(r["snippet"].split()[:55]) + HELP_SUFFIX[r["lang"]]
        else:
            r["pred"] = IDK[r["lang"]]
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="task", required=True)
    a1 = sp.add_parser("task1"); a1.add_argument("--train", required=True); a1.add_argument("--test", required=True)
    a2 = sp.add_parser("task2"); a2.add_argument("--val", required=True); a2.add_argument("--test", required=True)
    a = ap.parse_args()
    out = task1(a) if a.task == "task1" else task2(a)
    Path("outputs").mkdir(exist_ok=True)
    p = f"outputs/pred_{a.task}_baseline_nomodel.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print("wrote", p)


if __name__ == "__main__":
    main()
