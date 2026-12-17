"""Huấn luyện QLoRA 4-bit NF4 (Qwen2.5-1.5B-Instruct) trực tiếp trên GPU RTX 3050 4GB (lưu 100% ở ổ D).

- Tự đặt HF_HOME vào D:\\OCR_LLM_Vietnamese_Receipt_Extraction\\artifacts\\hf_cache (0 MB vào ổ C).
- Tập dữ liệu Phương án 1: 798 Train / 115 Val / 232 Test (splits_70_10_20.json).
- Áp dụng Completion-Only Loss Masking (chỉ tính loss trên JSON đầu ra) + Gradient Checkpointing tối ưu 4GB VRAM.
- Tự lưu: adapter_model/, qlora_loss_curve.csv (kèm Best_Epoch), qlora_config.json, qlora_test_predictions.jsonl.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_QLORA_DIR = PROJECT_ROOT / "artifacts" / "qlora_llm"
HF_CACHE_DIR = PROJECT_ROOT / "artifacts" / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Ép toàn bộ cache HuggingFace lưu trên ổ D (tránh ghi vào ổ C)
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR / "transformers")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import pandas as pd
import torch
from torch.utils.data import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


class ReceiptChatDataset(Dataset):
    """Dataset PyTorch thuần (không cần cài thêm gói datasets) có Completion-Only Loss Masking."""

    def __init__(self, rows: List[Dict[str, Any]], tokenizer: Any, max_length: int = 1024):
        self.samples: List[Dict[str, Any]] = []
        resp_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

        for row in rows:
            full_text = tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False
            )
            enc = tokenizer(full_text, truncation=True, max_length=max_length, padding=False)
            input_ids = enc["input_ids"]
            labels = [-100] * len(input_ids)

            start_idx = -1
            for i in range(len(input_ids) - len(resp_ids), -1, -1):
                if input_ids[i : i + len(resp_ids)] == resp_ids:
                    start_idx = i + len(resp_ids)
                    break
            if start_idx != -1:
                labels[start_idx:] = input_ids[start_idx:]
            else:
                labels = list(input_ids)

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": enc["attention_mask"],
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train QLoRA 4-bit Qwen2.5-1.5B (PA1) trên GPU cục bộ (ổ D).")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--test-limit", type=int, default=60, help="Số mẫu Test suy luận sau train (mặc định 60 để chạy nhanh trên RTX 3050 4GB).")
    args = parser.parse_args()

    split_dir = PROJECT_ROOT / "data" / "04_DuLieu_DaChiaTap_Train_Val_Test"
    train_raw = load_jsonl(split_dir / "QLoRA_Train_Dataset.jsonl")
    val_raw = load_jsonl(split_dir / "QLoRA_Val_Dataset.jsonl")
    test_raw = load_jsonl(split_dir / "QLoRA_Test_Dataset.jsonl")

    ARTIFACTS_QLORA_DIR.mkdir(parents=True, exist_ok=True)
    adapter_dir = ARTIFACTS_QLORA_DIR / "adapter_model"
    ckpt_dir = ARTIFACTS_QLORA_DIR / "_tmp_checkpoints"

    print(f"[QLoRA Local] GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"[QLoRA Local] HF_HOME: {HF_CACHE_DIR} (0 MB trên ổ C)")
    print(f"[QLoRA Local] Dữ liệu PA1: Train={len(train_raw)} | Val={len(val_raw)} | Test_eval={min(args.test_limit, len(test_raw))}/{len(test_raw)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = ReceiptChatDataset(train_raw, tokenizer, max_length=args.max_length)
    val_ds = ReceiptChatDataset(val_raw, tokenizer, max_length=args.max_length)

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        seed=42,
        report_to="none",
    )

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    t0_train = time.time()
    trainer.train()
    train_elapsed = round(time.time() - t0_train, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

    # Lưu adapter tốt nhất (Best_Epoch)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Xuất qlora_loss_curve.csv và xác định Best_Epoch
    log_rows = []
    best_val_loss = float("inf")
    best_epoch = 1
    for rec in trainer.state.log_history:
        if "loss" in rec or "eval_loss" in rec:
            ep = round(float(rec.get("epoch", 0.0)), 3)
            if "eval_loss" in rec and float(rec["eval_loss"]) < best_val_loss:
                best_val_loss = float(rec["eval_loss"])
                best_epoch = int(round(ep))
            log_rows.append({
                "Epoch": ep,
                "Step": int(rec.get("step", 0)),
                "Train_Loss": round(float(rec["loss"]), 5) if "loss" in rec else None,
                "Val_Loss": round(float(rec["eval_loss"]), 5) if "eval_loss" in rec else None,
                "Learning_Rate": rec.get("learning_rate"),
            })

    df_loss = pd.DataFrame(log_rows)
    df_loss["Is_Best_Epoch"] = df_loss["Val_Loss"].apply(
        lambda v: bool(v is not None and abs(float(v) - best_val_loss) < 1e-4)
    )
    df_loss.to_csv(ARTIFACTS_QLORA_DIR / "qlora_loss_curve.csv", index=False, encoding="utf-8-sig")

    cfg_out = {
        "base_model": args.model,
        "dataset_plan": "PA1_798Train_115Val_232Test",
        "train_samples": len(train_raw),
        "val_samples": len(val_raw),
        "test_samples_evaluated": min(args.test_limit, len(test_raw)),
        "quantization": "4-bit NF4 + Double Quant",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": target_modules,
        "completion_only_loss_masking": True,
        "epochs": args.epochs,
        "learning_rate": 2e-4,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "train_time_sec": train_elapsed,
        "peak_vram_gb": peak_vram_gb,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    (ARTIFACTS_QLORA_DIR / "qlora_config.json").write_text(
        json.dumps(cfg_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[QLoRA Local] TRAIN XONG trong {train_elapsed}s | Best_Epoch={best_epoch} | Best_Val_Loss={best_val_loss:.4f} | Peak VRAM={peak_vram_gb} GB")

    # Dọn checkpoint tạm cho gọn ổ D
    import shutil
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Suy luận đánh giá thật trên tập Test độc lập
    model.config.use_cache = True
    model.eval()
    eval_subset = test_raw[: min(args.test_limit, len(test_raw))]
    preds_out = []
    for idx, item in enumerate(eval_subset):
        prompt_msgs = item["messages"][:2]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=args.max_length).to(model.device)
        t0 = time.time()
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        lat = round(time.time() - t0, 3)
        new_tokens = gen_ids[0][inputs["input_ids"].shape[1] :]
        pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        preds_out.append({
            "receipt_id": item["receipt_id"],
            "latency_s": lat,
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(len(new_tokens)),
            "raw_prediction": pred_text,
        })
        if (idx + 1) % 10 == 0 or (idx + 1) == len(eval_subset):
            print(f"[QLoRA Test] Đã suy luận {idx + 1}/{len(eval_subset)} mẫu (lat={lat}s)", flush=True)

    pred_path = ARTIFACTS_QLORA_DIR / "qlora_test_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for pr in preds_out:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")
    print(f"[QLoRA Local] Đã lưu dự đoán Test -> {pred_path}")


if __name__ == "__main__":
    main()

