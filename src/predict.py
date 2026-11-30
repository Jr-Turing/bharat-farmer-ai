"""Run a model over data/test_set_100.jsonl and write predictions for eval.py. GPU/Colab. NOT tested here.

  # base 1.5B (baseline 1) / 7B instruct in 4-bit (baseline 2) / fine-tuned (add --adapter)
  python src/predict.py --task task1 --model Qwen/Qwen2.5-1.5B-Instruct --test data/test_set_100.jsonl --tag base1.5b
  python src/predict.py --task task1 --model Qwen/Qwen2.5-7B-Instruct --load-4bit --test ... --tag qwen7b
  python src/predict.py --task task1 --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/lora_task1 --test ... --tag ft
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import SYSTEM_T1, SYSTEM_T2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["task1", "task2"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--test", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--max-new", type=int, default=160)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    kw = {"device_map": "auto"}
    if a.load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(a.test, encoding="utf-8") if l.strip()]
    out_path = Path(f"outputs/pred_{a.task}_{a.tag}.jsonl")
    out_path.parent.mkdir(exist_ok=True)
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            if a.task == "task1":
                msgs = [{"role": "system", "content": SYSTEM_T1}, {"role": "user", "content": r["query"]}]
            else:
                msgs = [{"role": "system", "content": SYSTEM_T2},
                        {"role": "user", "content": f"Question: {r['question']}\nSnippet: {r['snippet']}"}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False)
            r["pred"] = tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True).strip()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} items in {time.time()-t0:.1f}s; peak GPU mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
