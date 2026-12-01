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


if __name__ == "__main__":
    main()
