"""QLoRA SFT for Task 1 or Task 2 on Colab/Kaggle (T4 is enough for 0.5B-1.5B). NOT tested on this machine (no GPU/torch).

  pip install -q transformers peft trl bitsandbytes datasets accelerate
  python src/train_qlora.py --task task1 --train data/task1_train.jsonl --val data/task1_val.jsonl \
        --base Qwen/Qwen2.5-1.5B-Instruct --out outputs/lora_task1 --epochs 2

Train loss only on the assistant answer (completion-only), keep val loss to show a sensible curve, save adapter.
If your TRL version complains about argument names, check its docs: SFTConfig/SFTTrainer arguments changed across versions.
"""
import argparse
import json

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from common import SYSTEM_T1, SYSTEM_T2


def to_messages(task, d):
    if task == "task1":
        target = json.dumps({"crop": d["crop"], "query_category": d["query_category"],
                             "specific_entity": d["specific_entity"]}, ensure_ascii=False)
        user, system = d["query"], SYSTEM_T1
    else:
        user = f"Question: {d['question']}\nSnippet: {d['snippet']}"
        target, system = d["target"], SYSTEM_T2
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                         {"role": "assistant", "content": target}]}


def load(path, task):
    return Dataset.from_list([to_messages(task, json.loads(l)) for l in open(path, encoding="utf-8") if l.strip()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["task1", "task2"], required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--r", type=int, default=16)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.base, quantization_config=bnb, device_map="auto")
    lora = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = SFTConfig(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=8,
                    gradient_accumulation_steps=2, eval_strategy="steps", eval_steps=50, logging_steps=10,
                    save_strategy="epoch", fp16=True, max_length=a.max_len, lr_scheduler_type="cosine",
                    warmup_ratio=0.05, report_to="none", assistant_only_loss=False)
    # assistant_only_loss needs a chat template with generation markers; if it works for your model set it True.
    tr = SFTTrainer(model=model, args=cfg, train_dataset=load(a.train, a.task), eval_dataset=load(a.val, a.task),
                    processing_class=tok, peft_config=lora)
    tr.train()
    tr.save_model(a.out)
    json.dump(tr.state.log_history, open(f"{a.out}/log_history.json", "w"))  # for the loss-curve figure


if __name__ == "__main__":
    main()
