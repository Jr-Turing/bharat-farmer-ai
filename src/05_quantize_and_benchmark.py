"""Step 5 (v2): Merge LoRA, benchmark 4-bit GGUF on CPU (disk size, TTFT, tok/s),
and optionally generate GGUF predictions on test_100.jsonl to measure quantisation quality loss."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import BASE_MODEL_ID, DATA_DIR, MODEL_DIR, RESULTS_DIR, TASK1_SYSTEM_PROMPT, TASK2_SYSTEM_PROMPT


def merge_lora(base_model_id: str, adapter_dir: Path, merged_dir: Path) -> int:
    print(f"Merging {adapter_dir} into {base_model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = model.merge_and_unload()
    total_params = sum(p.numel() for p in merged.parameters())
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"Merged model saved to {merged_dir} ({total_params:,} parameters)")
    return total_params


def benchmark_gguf_cpu(gguf_path: Path, prompt: str, n_threads: int = 4) -> dict:
    from llama_cpp import Llama

    size_mb = gguf_path.stat().st_size / (1024 * 1024)
    llm = Llama(model_path=str(gguf_path), n_ctx=1024, n_threads=n_threads, verbose=False)
    t0 = time.perf_counter()
    first_token_time = None
    tokens = 0
    for chunk in llm.create_chat_completion(
        messages=[{"role": "system", "content": TASK1_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        max_tokens=80, temperature=0.0, stream=True,
    ):
        if chunk["choices"][0]["delta"].get("content", ""):
            if first_token_time is None:
                first_token_time = time.perf_counter() - t0
            tokens += 1
    total_time = time.perf_counter() - t0
    return {
        "gguf_file": gguf_path.name,
        "disk_size_mb": round(size_mb, 2),
        "ttft_seconds": round(first_token_time or total_time, 3),
        "tokens_generated": tokens,
        "cpu_tokens_per_sec": round(tokens / max(total_time, 1e-6), 2),
        "cpu_threads": n_threads,
        "machine": f"{platform.processor() or platform.machine()} ({platform.system()})",
    }


def eval_gguf_on_test(gguf_path: Path, test_jsonl: Path, n_threads: int = 4) -> Path:
    from llama_cpp import Llama

    llm = Llama(model_path=str(gguf_path), n_ctx=1024, n_threads=n_threads, verbose=False)
    items = [json.loads(l) for l in test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = []
    for item in items:
        r1 = llm.create_chat_completion(
            messages=[{"role": "system", "content": TASK1_SYSTEM_PROMPT}, {"role": "user", "content": item["query"]}],
            max_tokens=96, temperature=0.0,
        )
        t2_u = f"Question: {item['query']}\nReference snippet: {item.get('reference_snippet', '[NO RELEVANT SNIPPET FOUND]')}"
        r2 = llm.create_chat_completion(
            messages=[{"role": "system", "content": TASK2_SYSTEM_PROMPT}, {"role": "user", "content": t2_u}],
            max_tokens=140, temperature=0.0,
        )
        preds.append({
            "id": item["id"],
            "task1_pred_raw": r1["choices"][0]["message"]["content"].strip(),
            "task2_pred": r2["choices"][0]["message"]["content"].strip(),
        })
    out_p = RESULTS_DIR / "preds_finetuned_gguf_q4km.jsonl"
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
    print("Saved GGUF predictions to:", out_p)
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_dir", type=str, default=str(MODEL_DIR / "qwen25_1.5b_agri_lora"))
    parser.add_argument("--merged_dir", type=str, default=str(MODEL_DIR / "qwen25_1.5b_agri_merged"))
    parser.add_argument("--gguf_path", type=str, default="")
    parser.add_argument("--test_jsonl", type=str, default=str(DATA_DIR / "test_100.jsonl"))
    parser.add_argument("--skip_merge", action="store_true")
    parser.add_argument("--eval_gguf", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {}
    if not args.skip_merge:
        report["measured_parameters"] = merge_lora(BASE_MODEL_ID, Path(args.adapter_dir), Path(args.merged_dir))
    if args.gguf_path and Path(args.gguf_path).exists():
        report["cpu_gguf_benchmark"] = benchmark_gguf_cpu(Path(args.gguf_path), "gehu me pila ratua lag gaya hai kya kare")
        print(json.dumps(report, indent=2))
        (RESULTS_DIR / "efficiency_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.eval_gguf:
            eval_gguf_on_test(Path(args.gguf_path), Path(args.test_jsonl))


if __name__ == "__main__":
    main()
