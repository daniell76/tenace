"""PEFT/TRL QLoRA fine-tuning entrypoint for per-bidding-system open-weight adapters.

Designed to run inside Vertex AI Custom Training (1x L4 / A100) using GCS FUSE
paths (`/gcs/<bucket>/...`) or explicit `gs://...` URIs.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
from typing import Any


def _download_if_gcs(uri_or_path: str, local_target: Path) -> Path:
    if not uri_or_path.startswith("gs://"):
        return Path(uri_or_path)
    from google.cloud import storage

    bucket_name, blob_name = uri_or_path[5:].split("/", 1)
    client = storage.Client()
    local_target.parent.mkdir(parents=True, exist_ok=True)
    client.bucket(bucket_name).blob(blob_name).download_to_filename(str(local_target))
    return local_target


def _upload_dir_to_gcs(local_dir: Path, gcs_uri: str) -> None:
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {gcs_uri!r}")
    from google.cloud import storage

    bucket_name, prefix = gcs_uri[5:].split("/", 1)
    prefix = prefix.rstrip("/")
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    for file_path in sorted(local_dir.rglob("*")):
        if file_path.is_file():
            rel = file_path.relative_to(local_dir).as_posix()
            bucket.blob(f"{prefix}/{rel}").upload_from_filename(str(file_path))


def train_lora_adapter(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    work_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    train_path = _download_if_gcs(args.train_jsonl, work_dir / "data" / "train.jsonl")
    val_path = (
        _download_if_gcs(args.val_jsonl, work_dir / "data" / "val.jsonl")
        if args.val_jsonl
        else None
    )

    data_files: dict[str, str] = {"train": str(train_path)}
    if val_path is not None:
        data_files["validation"] = str(val_path)
    dataset = load_dataset("json", data_files=data_files)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = None
    if args.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        token=hf_token,
        quantization_config=quant_cfg,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=args.attn_implementation,
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    adapter_dir = work_dir / f"adapter_{args.system_id}"
    sft_config = SFTConfig(
        output_dir=str(work_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=25,
        eval_strategy="epoch" if "validation" in dataset else "no",
        save_strategy="epoch",
        max_length=args.max_seq_len,
        assistant_only_loss=True,
        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate() if "validation" in dataset else {}

    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    meta = {
        "system_id": args.system_id,
        "base_model": args.base_model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "train_examples": len(dataset["train"]),
        "val_examples": len(dataset["validation"]) if "validation" in dataset else 0,
        "train_loss": float(train_result.training_loss),
        "eval_metrics": {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
    }
    (adapter_dir / "tenace_lora_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    if args.gcs_output_uri:
        _upload_dir_to_gcs(adapter_dir, args.gcs_output_uri)
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune a per-bidding-system LoRA adapter for Tenace."
    )
    parser.add_argument(
        "--base-model",
        default="google/gemma-3-4b-it",
        help="HuggingFace model ID or local/GCS path.",
    )
    parser.add_argument("--system-id", default="21gf_gib", help="Bidding system adapter slug.")
    parser.add_argument("--train-jsonl", required=True, help="Local path or gs:// URI.")
    parser.add_argument("--val-jsonl", default=None, help="Optional validation JSONL path or URI.")
    parser.add_argument("--output-dir", default="/tmp/tenace_lora_out", help="Local output dir.")
    parser.add_argument(
        "--gcs-output-uri",
        default=None,
        help="Optional gs://<bucket>/adapters/<system_id>/<run> upload destination.",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    meta = train_lora_adapter(args)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
