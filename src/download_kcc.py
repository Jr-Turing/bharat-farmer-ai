"""Download KCC from a public Hugging Face copy (run on Colab; needs internet) -> data/raw/kcc.csv

  pip install -q datasets
  python src/download_kcc.py --states GUJARAT MAHARASHTRA "UTTAR PRADESH" "MADHYA PRADESH" RAJASTHAN --per-state 60000

The HF copy mirrors the official KCC open data (data.gov.in). Record its URL, download date and licence in
DATA_SOURCES.md. The HF page itself shows no licence, so say that in the report and cite data.gov.in as the origin.
Alternative dataset id: Vrushali/MH (Maharashtra only; check its columns/answers before using).
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Omegaindebt/Kisan_Call_Centre_Transcripts")
    ap.add_argument("--states", nargs="+", default=["GUJARAT", "MAHARASHTRA", "UTTAR PRADESH"])
    ap.add_argument("--per-state", type=int, default=60000, help="cap rows per state (keeps it fast)")
    ap.add_argument("--out", default="data/raw/kcc.csv")
    a = ap.parse_args()

    from datasets import load_dataset
    want = {s.upper() for s in a.states}
    counts = {s: 0 for s in want}
    rows = []
    ds = load_dataset(a.dataset, split="train", streaming=True)  # streaming: no need to hold 1M rows
    for r in ds:
        st = str(r.get("StateName", "")).upper().strip()
        if st in want and counts[st] < a.per_state:
            rows.append(r)
            counts[st] += 1
        if all(c >= a.per_state for c in counts.values()):
            break
    import pandas as pd
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("rows per state:", counts, "->", a.out)


if __name__ == "__main__":
    main()
