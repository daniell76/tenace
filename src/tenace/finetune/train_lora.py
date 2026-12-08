"""PEFT/TRL QLoRA fine-tuning entrypoint for per-bidding-system open-weight adapters.

Supports both text-only causal LMs and multimodal checkpoints (such as Gemma 4 E4B/26B)
using template-exact completion-only loss, fast parallel GCS model downloads, optional
Secret Manager HF token resolution, and automated before/after validation evaluation.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import time
import traceback
from typing import Any

_DEFAULT_LINEAR_PROJECTIONS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_SPECIAL_TAG_RE = re.compile(r"<\|?[^<>|]+\|?>")
_CONTRACT_CALL_RE = re.compile(r"^([1-7])(C|D|H|S|NT|N)$")


def build_prompt_completion_pair(
    messages: Sequence[dict[str, Any]],
    tokenizer: Any,
) -> dict[str, str]:
    """Split a chat message list into exact `(prompt, completion)` using the model's template."""
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("Expected at least 2 messages ending with role='assistant'")

    prefix_msgs = list(messages[:-1])
    full_msgs = list(messages)

    def _render(msgs: list[dict[str, Any]], *, add_gen: bool) -> str:
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=add_gen,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=add_gen,
                )
            )

    prompt = _render(prefix_msgs, add_gen=True)
    full = _render(full_msgs, add_gen=False)
    if full.startswith(prompt):
        completion = full[len(prompt) :]
    else:
        completion = f"{str(messages[-1].get('content', '')).strip()}\n"
    return {"prompt": prompt, "completion": completion}


def resolve_lora_target_modules(module_names: Iterable[str]) -> str | list[str]:
    """Target only text decoder standard Linear projections (skip vision/audio & 3D MoE experts)."""
    names = list(module_names)
    has_language_model = any("language_model" in name for name in names)
    if has_language_model:
        return (
            r".*language_model.*\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
        )
    return list(_DEFAULT_LINEAR_PROJECTIONS)


def prepare_base_model_for_bf16_lora(model: Any) -> Any:
    """Prepare a quantized/bf16 base model for LoRA without fp32 embedding upcast.

    PEFT's `prepare_model_for_kbit_training` casts every non-4bit parameter to fp32,
    which doubles Gemma 4's giant Per-Layer Embedding table (~5.25 GiB -> 10.5 GiB)
    and OOMs a 24 GiB L4. Keeping frozen base weights in native bf16 saves >10 GiB
    with zero loss of stability on Ada/Ampere GPUs.
    """
    if hasattr(model, "config"):
        model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model


def normalize_predicted_bid(raw_text: str) -> str | None:
    """Normalize a raw model generation into a canonical bridge call or `None` if invalid."""
    if not isinstance(raw_text, str):
        return None
    cleaned = _SPECIAL_TAG_RE.sub(" ", raw_text).strip()
    if not cleaned:
        return None
    first_tok = cleaned.split()[0].strip(".,!?;:\"'`()[]{}").upper()
    if not first_tok:
        return None
    if first_tok in ("PASS", "P", "--"):
        return "Pass"
    if first_tok in ("X", "DBL", "DOUBLE"):
        return "Dbl"
    if first_tok in ("XX", "RDBL", "REDOUBLE"):
        return "RDbl"
    m = _CONTRACT_CALL_RE.match(first_tok)
    if m is not None:
        lvl, denom = m.group(1), m.group(2)
        return f"{lvl}{'NT' if denom in ('N', 'NT') else denom}"
    return None


def compute_eval_metrics(
    raw_predictions: Sequence[str],
    targets: Sequence[str],
) -> dict[str, Any]:
    """Compute exact-match, constructive non-Pass accuracy, and syntax validity rate."""
    if len(raw_predictions) != len(targets):
        raise ValueError("raw_predictions and targets must have equal length")
    total = len(targets)
    if total == 0:
        return {
            "total": 0,
            "exact_match": 0.0,
            "valid_call_rate": 0.0,
            "non_pass_total": 0,
            "non_pass_exact_match": 0.0,
            "pass_total": 0,
            "pass_exact_match": 0.0,
        }

    exact = 0
    valid = 0
    non_pass_total = 0
    non_pass_exact = 0
    pass_total = 0
    pass_exact = 0

    for raw_pred, target in zip(raw_predictions, targets, strict=True):
        norm_pred = normalize_predicted_bid(raw_pred)
        norm_tgt = normalize_predicted_bid(target) or target.strip()
        if norm_pred is not None:
            valid += 1
        is_hit = norm_pred == norm_tgt
        if is_hit:
            exact += 1
        if norm_tgt == "Pass":
            pass_total += 1
            if is_hit:
                pass_exact += 1
        else:
            non_pass_total += 1
            if is_hit:
                non_pass_exact += 1

    return {
        "total": total,
        "exact_match": round(exact / total, 4),
        "valid_call_rate": round(valid / total, 4),
        "non_pass_total": non_pass_total,
        "non_pass_exact_match": (
            round(non_pass_exact / non_pass_total, 4) if non_pass_total > 0 else 0.0
        ),
        "pass_total": pass_total,
        "pass_exact_match": (
            round(pass_exact / pass_total, 4) if pass_total > 0 else 0.0
        ),
    }


def _download_if_gcs_file(uri_or_path: str, local_target: Path) -> Path:
    if not uri_or_path.startswith("gs://"):
        return Path(uri_or_path)
    from google.cloud import storage

    bucket_name, blob_name = uri_or_path[5:].split("/", 1)
    client = storage.Client()
    local_target.parent.mkdir(parents=True, exist_ok=True)
    client.bucket(bucket_name).blob(blob_name).download_to_filename(str(local_target))
    return local_target


def _download_gcs_model_dir(gcs_uri: str, local_dir: Path) -> Path:
    from google.cloud import storage

    bucket_name, prefix = gcs_uri[5:].split("/", 1)
    prefix = prefix.rstrip("/") + "/"
    client = storage.Client()
    blobs = [
        b
        for b in client.list_blobs(bucket_name, prefix=prefix)
        if not b.name.endswith("/")
    ]
    if not blobs:
        raise FileNotFoundError(f"No model files found under {gcs_uri}")

    local_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(blob: Any) -> None:
        rel = blob.name[len(prefix) :]
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != blob.size:
            blob.download_to_filename(str(dest))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_fetch, blobs))
    return local_dir


def format_progress_payload(
    *,
    stage: str,
    step: int = 0,
    max_steps: int = 0,
    epoch: float | None = None,
    loss: float | None = None,
    elapsed_s: float = 0.0,
    effective_batch_size: int = 0,
    device_map_counts: dict[str, int] | None = None,
    last_checkpoint: str | None = None,
    error: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact JSON heartbeat describing training stage, throughput, and ETA."""
    steps_per_sec = round(step / elapsed_s, 4) if step > 0 and elapsed_s > 0 else 0.0
    examples_per_sec = (
        round(steps_per_sec * effective_batch_size, 3)
        if steps_per_sec > 0 and effective_batch_size > 0
        else 0.0
    )
    remaining = max(0, max_steps - step)
    eta_min = round((remaining / steps_per_sec) / 60.0, 2) if steps_per_sec > 0 and max_steps > 0 else None
    payload: dict[str, Any] = {
        "stage": stage,
        "step": int(step),
        "max_steps": int(max_steps),
        "epoch": round(float(epoch), 4) if epoch is not None else None,
        "loss": round(float(loss), 5) if loss is not None else None,
        "elapsed_s": round(float(elapsed_s), 1),
        "steps_per_sec": steps_per_sec,
        "examples_per_sec": examples_per_sec,
        "eta_min": eta_min,
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if device_map_counts is not None:
        payload["device_map_counts"] = dict(device_map_counts)
    if last_checkpoint is not None:
        payload["last_checkpoint"] = last_checkpoint
    if error is not None:
        payload["error"] = error
    if extra:
        payload["extra"] = extra
    return payload


def _upload_json_to_gcs(payload: dict[str, Any], gcs_uri: str) -> None:
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {gcs_uri!r}")
    from google.cloud import storage

    bucket_name, blob_name = gcs_uri[5:].split("/", 1)
    client = storage.Client()
    client.bucket(bucket_name).blob(blob_name).upload_from_string(
        json.dumps(payload, indent=2) + "\n",
        content_type="application/json",
    )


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


def _resolve_hf_token(secret_resource: str | None) -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    if not secret_resource:
        return None
    from google.cloud import secretmanager

    client = secretmanager.SecretManagerServiceClient()
    resp = client.access_secret_version(request={"name": secret_resource})
    return resp.payload.data.decode("utf-8").strip()


def select_device_map(gpu_count: int) -> str:
    """Distribute large checkpoints evenly across GPUs when multiple accelerators are visible."""
    return "balanced" if gpu_count > 1 else "auto"


def _load_model_for_lora(
    model_source: str,
    *,
    hf_token: str | None,
    quant_cfg: Any,
    attn_implementation: str,
) -> Any:
    import torch
    import transformers

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device_map = select_device_map(gpu_count)
    common_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "attn_implementation": attn_implementation,
    }
    if quant_cfg is not None:
        common_kwargs["quantization_config"] = quant_cfg
    if hf_token and not Path(model_source).exists():
        common_kwargs["token"] = hf_token

    loader_names = (
        "AutoModelForCausalLM",
        "AutoModelForMultimodalLM",
        "AutoModelForImageTextToText",
    )
    last_exc: Exception | None = None
    for cls_name in loader_names:
        loader_cls = getattr(transformers, cls_name, None)
        if loader_cls is None:
            continue
        for dtype_key in ("dtype", "torch_dtype"):
            try:
                return loader_cls.from_pretrained(
                    model_source,
                    **common_kwargs,
                    **{dtype_key: torch.bfloat16},
                )
            except TypeError:
                continue
            except ValueError as exc:
                last_exc = exc
                break
    assert last_exc is not None
    raise last_exc


def _evaluate_bidding_accuracy(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int = 32,
    max_samples: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import torch

    subset = list(rows[:max_samples]) if max_samples is not None else list(rows)
    if not subset:
        return compute_eval_metrics([], []), []

    orig_padding_side = tokenizer.padding_side
    orig_use_cache = getattr(model.config, "use_cache", True)
    tokenizer.padding_side = "left"
    model.config.use_cache = True
    model.eval()

    raw_preds: list[str] = []
    targets: list[str] = []
    records: list[dict[str, Any]] = []

    try:
        with torch.inference_mode():
            for start in range(0, len(subset), batch_size):
                batch = subset[start : start + batch_size]
                prompts = [row["prompt"] for row in batch]
                enc = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                )
                device = next(model.parameters()).device
                enc = {k: v.to(device) for k, v in enc.items()}
                input_len = enc["input_ids"].shape[1]
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                gen_ids = out_ids[:, input_len:]
                decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for row, pred_txt in zip(batch, decoded, strict=True):
                    tgt = row["target_call"]
                    raw_preds.append(pred_txt)
                    targets.append(tgt)
                    norm_pred = normalize_predicted_bid(pred_txt)
                    records.append(
                        {
                            "prompt": row["raw_user_prompt"],
                            "target": tgt,
                            "raw_prediction": pred_txt.strip(),
                            "prediction": norm_pred,
                            "correct": norm_pred == tgt,
                            "board_id": row.get("board_id", ""),
                            "seat": row.get("seat", ""),
                        }
                    )
    finally:
        tokenizer.padding_side = orig_padding_side
        model.config.use_cache = orig_use_cache

    return compute_eval_metrics(raw_preds, targets), records


def _load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def train_lora_adapter(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    work_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gcs_base = args.gcs_output_uri.rstrip("/") if args.gcs_output_uri else None
    t_run_start = time.perf_counter()
    eff_batch = max(1, int(args.batch_size) * int(args.grad_accum))

    def _emit_progress(stage: str, **kwargs: Any) -> None:
        kwargs.setdefault("elapsed_s", time.perf_counter() - t_run_start)
        kwargs.setdefault("effective_batch_size", eff_batch)
        payload = format_progress_payload(stage=stage, **kwargs)
        (work_dir / "progress.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"PROGRESS: {json.dumps(payload)}", flush=True)
        if gcs_base is not None:
            try:
                _upload_json_to_gcs(payload, f"{gcs_base}/progress.json")
            except Exception as upload_exc:
                print(f"WARN: failed uploading progress.json: {upload_exc!r}", flush=True)

    try:
        return _run_training_pipeline(
            args=args,
            work_dir=work_dir,
            gcs_base=gcs_base,
            eff_batch=eff_batch,
            emit_progress=_emit_progress,
            torch=torch,
            Dataset=Dataset,
            LoraConfig=LoraConfig,
            AutoTokenizer=AutoTokenizer,
            BitsAndBytesConfig=BitsAndBytesConfig,
            TrainerCallback=TrainerCallback,
            SFTConfig=SFTConfig,
            SFTTrainer=SFTTrainer,
        )
    except BaseException as exc:
        _emit_progress(
            "failed",
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}",
        )
        raise


def _run_training_pipeline(
    *,
    args: argparse.Namespace,
    work_dir: Path,
    gcs_base: str | None,
    eff_batch: int,
    emit_progress: Any,
    torch: Any,
    Dataset: Any,
    LoraConfig: Any,
    AutoTokenizer: Any,
    BitsAndBytesConfig: Any,
    TrainerCallback: Any,
    SFTConfig: Any,
    SFTTrainer: Any,
) -> dict[str, Any]:
    emit_progress("downloading_data")
    train_path = _download_if_gcs_file(args.train_jsonl, work_dir / "data" / "train.jsonl")
    val_path = (
        _download_if_gcs_file(args.val_jsonl, work_dir / "data" / "val.jsonl")
        if args.val_jsonl
        else None
    )

    hf_token = _resolve_hf_token(args.hf_token_secret)
    if args.base_model.startswith("gs://"):
        emit_progress("downloading_model")
        print(f"Downloading base model from {args.base_model} ...", flush=True)
        model_source = str(_download_gcs_model_dir(args.base_model, work_dir / "base_model"))
    else:
        model_source = args.base_model

    tok_kwargs: dict[str, Any] = {}
    if hf_token and not Path(model_source).exists():
        tok_kwargs["token"] = hf_token
    tokenizer = AutoTokenizer.from_pretrained(model_source, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def _prepare_rows(path: Path) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        for rec in _load_jsonl_rows(path):
            msgs = rec["messages"]
            pair = build_prompt_completion_pair(msgs, tokenizer)
            prepared.append(
                {
                    "prompt": pair["prompt"],
                    "completion": pair["completion"],
                    "target_call": str(msgs[-1]["content"]).strip(),
                    "raw_user_prompt": str(msgs[-2]["content"]).strip(),
                    "board_id": str(rec.get("board_id", "")),
                    "seat": str(rec.get("seat", "")),
                }
            )
        return prepared

    train_rows = _prepare_rows(train_path)
    val_rows = _prepare_rows(val_path) if val_path is not None else []
    train_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in train_rows]
    )
    val_ds = (
        Dataset.from_list(
            [{"prompt": r["prompt"], "completion": r["completion"]} for r in val_rows]
        )
        if val_rows
        else None
    )

    quant_cfg = None
    if args.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=[
                "vision_tower",
                "audio_tower",
                "multi_modal_projector",
                "lm_head",
            ],
        )

    emit_progress("loading_model", extra={"load_in_4bit": bool(args.load_in_4bit), "train_examples": len(train_rows)})
    print(f"Loading model {model_source} (4bit={args.load_in_4bit}) ...", flush=True)
    model = _load_model_for_lora(
        model_source,
        hf_token=hf_token,
        quant_cfg=quant_cfg,
        attn_implementation=args.attn_implementation,
    )
    hf_map = getattr(model, "hf_device_map", None)
    device_counts: dict[str, int] | None = None
    if isinstance(hf_map, dict):
        counts: dict[str, int] = {}
        for dev in hf_map.values():
            key = str(dev)
            counts[key] = counts.get(key, 0) + 1
        device_counts = counts
        print(f"Loaded hf_device_map module distribution: {counts}", flush=True)
    emit_progress("model_loaded", device_map_counts=device_counts)

    baseline_metrics: dict[str, Any] = {}
    if val_rows and args.baseline_eval_samples > 0:
        print(
            f"Running zero-shot baseline eval on {min(len(val_rows), args.baseline_eval_samples)} val turns ...",
            flush=True,
        )
        baseline_metrics, baseline_preds = _evaluate_bidding_accuracy(
            model,
            tokenizer,
            val_rows,
            batch_size=args.eval_batch_size,
            max_samples=args.baseline_eval_samples,
        )
        print(f"BASELINE_EVAL: {json.dumps(baseline_metrics)}", flush=True)
        print(
            f"BASELINE_SAMPLES: {json.dumps(baseline_preds[:5], ensure_ascii=False)}",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model = prepare_base_model_for_bf16_lora(model)

    target_modules = resolve_lora_target_modules(name for name, _ in model.named_modules())
    print(f"LoRA target_modules={target_modules}", flush=True)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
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
        warmup_steps=0.05,
        optim="paged_adamw_8bit" if args.load_in_4bit else "adamw_torch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25,
        eval_strategy="epoch" if val_ds is not None else "no",
        save_strategy="epoch",
        max_length=args.max_seq_len,
        completion_only_loss=True,
        report_to="none",
        seed=args.seed,
    )

    class _GcsProgressCallback(TrainerCallback):
        def __init__(self) -> None:
            self._t_train = time.perf_counter()
            self._last_loss: float | None = None
            self._last_ckpt: str | None = None

        def on_train_begin(self, _args: Any, state: Any, _control: Any, **_kw: Any) -> None:
            self._t_train = time.perf_counter()
            emit_progress(
                "training_start",
                step=0,
                max_steps=int(state.max_steps or 0),
                epoch=0.0,
                elapsed_s=0.0,
                device_map_counts=device_counts,
            )

        def on_log(self, _args: Any, state: Any, _control: Any, logs: dict[str, Any] | None = None, **_kw: Any) -> None:
            if logs and isinstance(logs.get("loss"), (int, float)):
                self._last_loss = float(logs["loss"])
                step = int(state.global_step or 0)
                max_steps = int(state.max_steps or 0)
                if step > 0:
                    emit_progress(
                        "training",
                        step=step,
                        max_steps=max_steps,
                        epoch=state.epoch,
                        loss=self._last_loss,
                        elapsed_s=time.perf_counter() - self._t_train,
                        effective_batch_size=eff_batch,
                        device_map_counts=device_counts,
                        last_checkpoint=self._last_ckpt,
                    )

        def on_step_end(self, _args: Any, state: Any, _control: Any, **kw: Any) -> None:
            step = int(state.global_step or 0)
            max_steps = int(state.max_steps or 0)
            ckpt_every = int(getattr(args, "gcs_checkpoint_steps", 0) or 0)
            uploaded_ckpt = False
            if (
                gcs_base is not None
                and ckpt_every > 0
                and step > 0
                and (max_steps == 0 or step < max_steps)
                and step % ckpt_every == 0
                and kw.get("model") is not None
            ):
                ckpt_name = f"step_{step}"
                ckpt_dir = work_dir / "tmp_gcs_ckpt" / ckpt_name
                try:
                    if ckpt_dir.exists():
                        shutil.rmtree(ckpt_dir)
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    kw["model"].save_pretrained(str(ckpt_dir))
                    _upload_dir_to_gcs(ckpt_dir, f"{gcs_base}/checkpoints/{ckpt_name}")
                    self._last_ckpt = ckpt_name
                    uploaded_ckpt = True
                except Exception as ckpt_exc:
                    print(f"WARN: failed uploading checkpoint {ckpt_name}: {ckpt_exc!r}", flush=True)
                finally:
                    shutil.rmtree(ckpt_dir, ignore_errors=True)

            every = int(getattr(args, "progress_every_steps", 25) or 0)
            if uploaded_ckpt or (
                every > 0 and (step == 1 or step % every == 0 or (max_steps > 0 and step == max_steps))
            ):
                emit_progress(
                    "training",
                    step=step,
                    max_steps=max_steps,
                    epoch=state.epoch,
                    loss=self._last_loss,
                    elapsed_s=time.perf_counter() - self._t_train,
                    effective_batch_size=eff_batch,
                    device_map_counts=device_counts,
                    last_checkpoint=self._last_ckpt,
                )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[_GcsProgressCallback()],
    )
    train_result = trainer.train()
    emit_progress("evaluating", step=int(trainer.state.global_step or 0), max_steps=int(trainer.state.max_steps or 0), loss=float(train_result.training_loss))
    eval_loss_metrics = trainer.evaluate() if val_ds is not None else {}

    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    post_eval_metrics: dict[str, Any] = {}
    if val_rows:
        print(
            f"Running post-LoRA exact-match eval on all {len(val_rows)} val turns ...",
            flush=True,
        )
        post_eval_metrics, pred_records = _evaluate_bidding_accuracy(
            trainer.model,
            tokenizer,
            val_rows,
            batch_size=args.eval_batch_size,
        )
        print(f"POST_LORA_EVAL: {json.dumps(post_eval_metrics)}", flush=True)
        print(
            f"POST_LORA_SAMPLES: {json.dumps(pred_records[:5], ensure_ascii=False)}",
            flush=True,
        )
        with (adapter_dir / "eval_predictions.jsonl").open("w", encoding="utf-8") as fh:
            for rec in pred_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "system_id": args.system_id,
        "base_model": args.base_model,
        "target_modules": target_modules,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "train_loss": float(train_result.training_loss),
        "eval_loss_metrics": {
            k: float(v) for k, v in eval_loss_metrics.items() if isinstance(v, (int, float))
        },
        "baseline_eval": baseline_metrics,
        "post_lora_eval": post_eval_metrics,
    }
    (adapter_dir / "tenace_lora_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    if args.gcs_output_uri:
        emit_progress("uploading", step=int(trainer.state.global_step or 0), max_steps=int(trainer.state.max_steps or 0), extra={"post_lora_eval": post_eval_metrics})
        print(f"Uploading adapter & eval artifacts to {args.gcs_output_uri} ...", flush=True)
        _upload_dir_to_gcs(adapter_dir, args.gcs_output_uri)
    emit_progress(
        "completed",
        step=int(trainer.state.global_step or 0),
        max_steps=int(trainer.state.max_steps or 0),
        epoch=args.epochs,
        loss=float(train_result.training_loss),
        extra={"post_lora_eval": post_eval_metrics, "eval_loss_metrics": meta["eval_loss_metrics"]},
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune a per-bidding-system LoRA adapter for Tenace."
    )
    parser.add_argument(
        "--base-model",
        default="gs://vertex-model-garden-public-us/gemma4/gemma-4-E4B-it",
        help="HuggingFace model ID, local dir, or gs:// model directory URI.",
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
    parser.add_argument(
        "--hf-token-secret",
        default=None,
        help="Optional GCP Secret Manager version resource name for HF token.",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--baseline-eval-samples", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--progress-every-steps", type=int, default=25)
    parser.add_argument("--gcs-checkpoint-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    meta = train_lora_adapter(args)
    print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
