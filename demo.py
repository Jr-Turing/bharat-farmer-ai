"""Offline Indian Agriculture SLM - Interactive CLI Demo (CPU, 4-bit GGUF).

Run:  uv run python demo.py --gguf models/agri_slm_q4_k_m.gguf

  Task 1: farmer query (Hindi/Gujarati/Marathi/Hinglish) -> pretty JSON
  Task 2: farmer question + reference snippet -> Assistant answer
          (blank snippet = abstention test: model should say "I don't know")
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from llama_cpp import Llama

# System prompts (works with either project layout)
try:
    from src.config import TASK1_SYSTEM_PROMPT as PARSE_PROMPT, TASK2_SYSTEM_PROMPT as ANSWER_PROMPT
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent / "src"))
    from common import SYSTEM_T1 as PARSE_PROMPT, SYSTEM_T2 as ANSWER_PROMPT

NO_SNIPPET = "[NO RELEVANT SNIPPET FOUND]"


def generate(llm, system, user, max_tokens, stream=False):
    """Run the model. Returns (text, first_token_s, n_tokens, tok_per_s). Prints tokens live if stream=True."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    start, first, parts = time.perf_counter(), None, []

    for chunk in llm.create_chat_completion(messages=messages, max_tokens=max_tokens,
                                            temperature=0.0, stream=True):
        piece = chunk["choices"][0]["delta"].get("content")
        if piece:
            first = first or time.perf_counter() - start
            parts.append(piece)
            if stream:
                print(piece, end="", flush=True)

    total = time.perf_counter() - start
    n = len(parts)
    return "".join(parts), first or 0.0, n, n / max(total - (first or 0), 1e-9)


def pretty_json(text):
    """Pretty-print model output as JSON; fall back to raw text if it is not valid JSON."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.dumps(json.loads(m.group(0)), indent=2, ensure_ascii=False)
    except (AttributeError, ValueError):
        return text.strip()


def stats(first, n, speed):
    print(f"\n[first token {first:.2f}s | {n} tokens | {speed:.1f} tok/s]\n")


def main():
    ap = argparse.ArgumentParser(description="Offline Indian Agriculture SLM Demo")
    ap.add_argument("--gguf", required=True, help="Path to 4-bit GGUF model file")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads")
    args = ap.parse_args()

    if not Path(args.gguf).exists():
        sys.exit(f"GGUF model not found: {args.gguf}")

    print("Loading model (100% offline, CPU only)...")
    llm = Llama(model_path=args.gguf, n_ctx=1024, n_threads=args.threads, verbose=False)
    print("Ready! Press Ctrl+C or type q to quit.\n")

    while True:
        try:
            choice = input("Choose task:\n"
                           "[1] Query -> JSON\n"
                           "[2] Assistant Answer & [q] Quit \n : ").strip().lower()
            if choice in {"q", "quit", "exit"}:
                break

            if choice == "1":
                query = input("Farmer query: ").strip()
                if query:
                    text, first, n, speed = generate(llm, PARSE_PROMPT, query, max_tokens=96)
                    print(f"\n{pretty_json(text)}")
                    stats(first, n, speed)

            elif choice == "2":
                question = input("Farmer question: ").strip()
                snippet = input("Reference snippet (press Enter to leave blank / test abstention): ").strip()
                if question:
                    print("\nAssistant: ", end="", flush=True)
                    _, first, n, speed = generate(
                        llm, ANSWER_PROMPT,
                        f"Question: {question}\nReference snippet: {snippet or NO_SNIPPET}",
                        max_tokens=140, stream=True)
                    stats(first, n, speed)
            else:
                print("Please enter 1, 2 or q.\n")

        except (KeyboardInterrupt, EOFError):
            break

    print("\nBye!")


if __name__ == "__main__":
    main()
