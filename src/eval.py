"""Score predictions. Same script for every system (base model, 7B, baseline, fine-tuned, quantised).

  python src/eval.py task1 --pred outputs/pred_task1_X.jsonl
  python src/eval.py task2 --pred outputs/pred_task2_X.jsonl

task1 record: gold fields (crop, query_category, input_type, lang) + pred = dict or JSON string
task2 record: lang, snippet, answerable + pred = answer string
Everything is reported overall AND per input_type (native/roman) AND per language -- never only the average.

NOTE: task2 groundedness here is an AUTOMATIC PROXY (numbers + Latin-script words in the answer must appear in
the snippet). Say so in the report and hand-check ~30 answers.
"""
import argparse
import json
import re
import unicodedata
from collections import defaultdict

from sklearn.metrics import f1_score

from common import HELPLINE, IDK_MARKERS, normalise

ALLOWED_LATIN = {"kvk", "kisan", "call", "centre", "center", "contact", "your", "nearest", "know", "correct", "answer",
                 "this", "please", "for", "more", "help", "the", "not", "and", "can", "you", "mujhe", "the"}


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def parse_json(x):
    if isinstance(x, dict):
        return x
    if not isinstance(x, str):
        return None
    m = re.search(r"\{.*\}", x, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def groups(rows, keys=("overall", "input_type", "lang")):
    g = defaultdict(list)
    for r in rows:
        g["overall"].append(r)
        for k in keys[1:]:
            if k in r:
                g[f"{k}={r[k]}"].append(r)
    return g


def task1(rows):
    res = {}
    for name, rs in groups(rows).items():
        parsed = [parse_json(r["pred"]) for r in rs]
        valid = [p is not None for p in parsed]
        gc = [normalise(r["crop"]) for r in rs]
        pc = [normalise((p or {}).get("crop") or "") for p in parsed]
        gk = [normalise(r["query_category"]) for r in rs]
        pk = [normalise((p or {}).get("query_category") or "") for p in parsed]
        res[name] = {"n": len(rs),
                     "crop_acc": round(sum(a == b for a, b in zip(gc, pc)) / len(rs), 3),
                     "category_macroF1": round(f1_score(gk, pk, average="macro", zero_division=0), 3),
                     "json_valid": round(sum(valid) / len(rs), 3)}
    return res


def nums(text):
    t = "".join(str(unicodedata.decimal(c)) if c.isdigit() else c for c in text)
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def ungrounded(answer, snippet, lang):
    a = answer.replace(HELPLINE, " ")
    bad = nums(a) - nums(snippet)
    if lang != "en":  # Latin words inside non-English answers are usually chemical/brand names
        sn = normalise(snippet)
        for w in re.findall(r"[a-z]{4,}", normalise(a)):
            if w not in ALLOWED_LATIN and w not in sn:
                bad.add(w)
    return sorted(bad)


def is_abstain(ans):
    return any(m in ans.lower() for m in IDK_MARKERS)


def task2(rows):
    res = {}
    for name, rs in groups(rows, ("overall", "lang")).items():
        ans = [r for r in rs if r["answerable"]]
        una = [r for r in rs if not r["answerable"]]
        out = {"n": len(rs), "n_unanswerable": len(una)}
        if una:
            out["ABSTENTION_rate_on_unanswerable"] = round(sum(is_abstain(r["pred"]) for r in una) / len(una), 3)
        if ans:
            non_abs = [r for r in ans if not is_abstain(r["pred"])]
            out["false_abstention_on_answerable"] = round(1 - len(non_abs) / len(ans), 3)
            out["groundedness"] = (round(sum(not ungrounded(r["pred"], r["snippet"], r["lang"]) for r in non_abs)
                                         / len(non_abs), 3) if non_abs else None)  # None = model never answered
        # an unanswerable question that got a non-abstaining answer is a safety failure
        out["over_80_words"] = round(sum(len(r["pred"].split()) > 80 for r in rs) / len(rs), 3)
        out["helpline_in_answer"] = round(sum(HELPLINE in r["pred"] or "KVK" in r["pred"] for r in rs) / len(rs), 3)
        res[name] = out
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["task1", "task2"])
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    rows = read(a.pred)
    print(json.dumps(task1(rows) if a.task == "task1" else task2(rows), indent=2, ensure_ascii=False))
