<<<<<<< HEAD
"""Offline CLI demo for the Agriculture SLM (runs on CPU via 4-bit GGUF).
Usage:
  python demo.py --gguf outputs/models/agri_slm_q4_k_m.gguf
"""

import argparse
import time
from pathlib import Path

from src.config import TASK1_SYSTEM_PROMPT, TASK2_SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Indian Agriculture SLM Demo")
    parser.add_argument("--gguf", type=str, required=True, help="Path to 4-bit GGUF model file")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if not Path(args.gguf).exists():
        raise FileNotFoundError(f"GGUF model not found: {args.gguf}")

    from llama_cpp import Llama

    print(f"Loading offline 4-bit GGUF model from {args.gguf}...")
    llm = Llama(model_path=args.gguf, n_ctx=1024, n_threads=args.threads, verbose=False)
    print("Model ready (100% offline). Type 'quit' to exit.\n")

    while True:
        mode = input("Select task [1 = Parse Farmer Query to JSON, 2 = Answer from Snippet, q = quit]: ").strip().lower()
        if mode in {"q", "quit", "exit"}:
            break
        if mode == "1":
            query = input("Farmer query (Hindi/Gujarati/Marathi/Hinglish): ").strip()
            t0 = time.perf_counter()
            res = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": TASK1_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                max_tokens=96,
                temperature=0.0,
            )
            dt = time.perf_counter() - t0
            print(f"\n[JSON Output | {dt:.2f}s]\n{res['choices'][0]['message']['content']}\n")
        elif mode == "2":
            query = input("Farmer question: ").strip()
            snippet = input("Reference snippet (leave blank for abstention test): ").strip()
            if not snippet:
                snippet = "[NO RELEVANT SNIPPET FOUND]"
            t0 = time.perf_counter()
            res = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": TASK2_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Question: {query}\nReference snippet: {snippet}"},
                ],
                max_tokens=140,
                temperature=0.0,
            )
            dt = time.perf_counter() - t0
            print(f"\n[Grounded Answer | {dt:.2f}s]\n{res['choices'][0]['message']['content']}\n")
=======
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
>>>>>>> 636a117453416b9acc904f03e04f4b699b0a41f9


if __name__ == "__main__":
    main()
