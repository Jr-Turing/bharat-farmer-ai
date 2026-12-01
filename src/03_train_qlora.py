"""Step 3 (v2): QLoRA fine-tuning of Qwen2.5-1.5B-Instruct (Transformers 5.x compatible)."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

from config import BASE_MODEL_ID, DATA_DIR, LOGS_DIR, MODEL_DIR


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize_with_prompt_masking(example: Dict, tokenizer, max_length: int = 512) -> Dict:
    messages = example["messages"]
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full = tokenizer(full_text, truncation=True, max_length=max_length, add_special_tokens=False)
    labels = list(full["input_ids"])
    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = -100
    return {"input_ids": full["input_ids"], "attention_mask": full["attention_mask"], "labels": labels}


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        ids, mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def plot_loss_curves(log_history: List[Dict], out_png: Path) -> None:
    tr_s, tr_l, ev_s, ev_l = [], [], [], []
    for e in log_history:
        if "loss" in e and "step" in e:
            tr_s.append(e["step"]); tr_l.append(e["loss"])
        if "eval_loss" in e and "step" in e:
            ev_s.append(e["step"]); ev_l.append(e["eval_loss"])
    plt.figure(figsize=(7, 4))
    if tr_s:
        plt.plot(tr_s, tr_l, label="Train Loss", linewidth=2)
    if ev_s:
        plt.plot(ev_s, ev_l, label="Validation Loss", marker="o", linewidth=2)
    plt.xlabel("Training Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("QLoRA v2 Training & Validation Loss Curve")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(out_png, dpi=150); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=16)
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = Dataset.from_list([tokenize_with_prompt_masking(x, tokenizer, args.max_length) for x in load_jsonl(DATA_DIR / "train.jsonl")])
    val_ds = Dataset.from_list([tokenize_with_prompt_masking(x, tokenizer, args.max_length) for x in load_jsonl(DATA_DIR / "val.jsonl")])

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, quantization_config=bnb_config, device_map="auto", dtype=torch.float16
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    adapter_out = MODEL_DIR / "qwen25_1.5b_agri_lora"
    training_args = TrainingArguments(
        output_dir=str(adapter_out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=25,
        fp16=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()
    model.save_pretrained(adapter_out)
    tokenizer.save_pretrained(adapter_out)
    (LOGS_DIR / "trainer_log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    plot_loss_curves(trainer.state.log_history, LOGS_DIR / "loss_curve.png")
    print(f"Saved LoRA adapter to {adapter_out} and loss curve to {LOGS_DIR / 'loss_curve.png'}")


if __name__ == "__main__":
    main()
