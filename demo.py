"""Offline demo (CPU). Needs only the GGUF file + llama-cpp-python. NOT tested here (no network to install it).

  pip install llama-cpp-python
  python demo.py --model models/bharat-farmer-q4_k_m.gguf --task parse --text "gehu me peela rang ke patte ho gaye"
  python demo.py --model ... --task answer --text "kapas me kitni khad dale" --snippet "<paste snippet>"

Prints first-token latency and tokens/sec so you can quote measured numbers.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from common import SYSTEM_T1, SYSTEM_T2  # noqa: E402

from llama_cpp import Llama  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["parse", "answer"], required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--snippet", default="")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    llm = Llama(model_path=a.model, n_ctx=1024, n_threads=a.threads, verbose=False)
    if a.task == "parse":
        msgs = [{"role": "system", "content": SYSTEM_T1}, {"role": "user", "content": a.text}]
    else:
        msgs = [{"role": "system", "content": SYSTEM_T2},
                {"role": "user", "content": f"Question: {a.text}\nSnippet: {a.snippet}"}]
    t0, first, n = time.time(), None, 0
    for chunk in llm.create_chat_completion(messages=msgs, max_tokens=200, temperature=0, stream=True):
        piece = chunk["choices"][0]["delta"].get("content")
        if piece:
            if first is None:
                first = time.time() - t0
            n += 1
            print(piece, end="", flush=True)
    total = time.time() - t0
    print(f"\n\n[first token {first:.2f}s | {n} tokens | {n/max(total-first,1e-9):.1f} tok/s after first]")


if __name__ == "__main__":
    main()
