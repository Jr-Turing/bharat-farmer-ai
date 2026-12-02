"""Interactive offline CLI for Bharat Farmer AI (4-bit GGUF).

Run:
    ~/.venv/bin/python chat.py
"""

import time
from pathlib import Path
from llama_cpp import Llama

MODEL_PATH = Path("models/agri_slm_q4_k_m.gguf")

TASK1_PROMPT = (
    "You are an offline Indian agriculture query parser. "
    "Return valid JSON with exactly three keys: crop, query_category, and specific_entity."
)

TASK2_PROMPT = (
    "You are an offline Indian farm advisory assistant. "
    "Answer the farmer's question in the SAME language and script as the question, "
    "using ONLY the provided reference snippet, in 80 words or fewer. "
    "If the snippet is missing or does not answer the question, say you do not know. "
    "Never invent chemical doses or recommend banned pesticides. "
    "Always include a pointer to the nearest KVK or Kisan Call Centre (1800-180-1551)."
)


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Pass the right path in MODEL_PATH.")

    print(f"Loading offline model: {MODEL_PATH} ...")
    llm = Llama(model_path=str(MODEL_PATH), n_ctx=1024, n_threads=4, verbose=False)
    print("Ready! (100% offline — model stays loaded in memory)\n")

    while True:
        mode = input("Choose [1 = Parse Query to JSON, 2 = Answer from Snippet, q = Quit]: ").strip().lower()
        if mode in {"q", "quit", "exit"}:
            break
        if mode not in {"1", "2"}:
            print("Please enter 1, 2, or q.\n")
            continue

        query = input("Farmer question: ").strip()
        if not query:
            continue

        if mode == "1":
            messages = [
                {"role": "system", "content": TASK1_PROMPT},
                {"role": "user", "content": query},
            ]
            max_toks = 96
        else:
            snippet = input("Reference snippet (press Enter to leave blank / test abstention): ").strip()
            if not snippet:
                snippet = "[NO RELEVANT SNIPPET FOUND]"
            messages = [
                {"role": "system", "content": TASK2_PROMPT},
                {"role": "user", "content": f"Question: {query}\nReference snippet: {snippet}"},
            ]
            max_toks = 140

        t0 = time.perf_counter()
        first_tok_time = None
        tokens = 0
        print("\nAssistant: ", end="", flush=True)
        for chunk in llm.create_chat_completion(messages=messages, max_tokens=max_toks, temperature=0.0, stream=True):
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                if first_tok_time is None:
                    first_tok_time = time.perf_counter() - t0
                tokens += 1
                print(delta, end="", flush=True)
        total = time.perf_counter() - t0
        tps = tokens / max(total - (first_tok_time or 0.0), 1e-6)
        print(f"\n[first token {first_tok_time or total:.2f}s | {tokens} tokens | {tps:.1f} tok/s]\n")


if __name__ == "__main__":
    main()