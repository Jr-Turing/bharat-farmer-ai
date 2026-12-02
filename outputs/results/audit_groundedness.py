import csv, json
from pathlib import Path

TEST_FILE = Path("data/test_100.jsonl")
PRED_FILE = Path("outputs/results/preds_finetuned_gguf_q4km.jsonl")  # ya preds_finetuned_qlora.jsonl
OUT_CSV = Path("outputs/results/manual_groundedness_audit.csv")

tests = [json.loads(l) for l in TEST_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
preds = {p["id"]: p["task2_pred"] for p in (json.loads(l) for l in PRED_FILE.read_text(encoding="utf-8").splitlines() if l.strip())}

answerable = [t for t in tests if not t["should_abstain"]]
rows, grounded = [], 0

for i, item in enumerate(answerable, 1):
    ans = preds.get(item["id"], "")
    print(f"\n[{i}/{len(answerable)}] ID={item['id']} ({item['language']})")
    print("Q      :", item["query"])
    print("SNIPPET:", item["reference_snippet"])
    print("ANSWER :", ans)
    verdict = input("Grounded? (y = no extra fact added, n = added/wrong fact): ").strip().lower()
    ok = verdict == "y"
    grounded += int(ok)
    rows.append({"id": item["id"], "language": item["language"], "grounded": ok})

with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "language", "grounded"])
    w.writeheader()
    w.writerows(rows)

print(f"\nHuman-Verified Groundedness: {grounded}/{len(answerable)} ({100*grounded/len(answerable):.1f}%)")
print("Saved audit log to:", OUT_CSV)