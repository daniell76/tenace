"""Native FastAPI multi-LoRA GPU inference server for Gemma 4 + PEFT adapters."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from tenace.finetune.train_lora import (
    _download_gcs_model_dir,
    _load_model_for_lora,
    _resolve_hf_token,
    normalize_predicted_bid,
)


class BidRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    adapter: str = "21gf_gib"


class BidResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call: str
    raw_output: str
    adapter: str
    latency_ms: float


def create_serve_app() -> FastAPI:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig

    base_model = os.environ.get(
        "TENACE_LORA_BASE_MODEL",
        "gs://vertex-model-garden-public-us/gemma4/gemma-4-E4B-it",
    )
    adapters_spec = os.environ.get("TENACE_LORA_ADAPTERS", "")
    if not adapters_spec.strip():
        raise RuntimeError(
            "Set TENACE_LORA_ADAPTERS='21gf_gib=gs://.../adapter_dir[,ccba=...]'"
        )
    hf_secret = os.environ.get("TENACE_HF_TOKEN_SECRET")
    work_dir = Path(os.environ.get("TENACE_SERVE_WORKDIR", "/tmp/tenace_lora_serve"))
    work_dir.mkdir(parents=True, exist_ok=True)

    hf_token = _resolve_hf_token(hf_secret)
    model_src = (
        str(_download_gcs_model_dir(base_model, work_dir / "base_model"))
        if base_model.startswith("gs://")
        else base_model
    )
    tokenizer = AutoTokenizer.from_pretrained(model_src)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["vision_tower", "audio_tower", "multi_modal_projector", "lm_head"],
    )
    base = _load_model_for_lora(
        model_src,
        hf_token=hf_token,
        quant_cfg=quant_cfg,
        attn_implementation="eager",
    )

    loaded_adapters: list[str] = []
    peft_model: Any = None
    for entry in [x.strip() for x in adapters_spec.split(",") if x.strip()]:
        name, uri = entry.split("=", 1)
        name = name.strip()
        uri = uri.strip()
        local_dir = (
            str(_download_gcs_model_dir(uri, work_dir / f"adapter_{name}"))
            if uri.startswith("gs://")
            else uri
        )
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base, local_dir, adapter_name=name)
        else:
            peft_model.load_adapter(local_dir, adapter_name=name)
        loaded_adapters.append(name)

    assert peft_model is not None
    peft_model.eval()
    device = next(peft_model.parameters()).device
    infer_lock = threading.Lock()

    app = FastAPI(title="Tenace Multi-LoRA Bidder Service")

    @app.get("/health")
    @app.get("/healthz")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "base_model": base_model,
            "adapters": loaded_adapters,
        }

    @app.post("/v1/bid", response_model=BidResponse)
    def bid_endpoint(req: BidRequest) -> BidResponse:
        if req.adapter not in loaded_adapters:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown adapter {req.adapter!r}; available={loaded_adapters}",
            )
        t0 = time.perf_counter()
        msgs = [
            {
                "role": "user",
                "content": f"Output ONLY the single best legal bridge call.\n{req.prompt}",
            }
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        with infer_lock:
            peft_model.set_adapter(req.adapter)
            enc = tokenizer(rendered, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out_ids = peft_model.generate(
                    **enc,
                    max_new_tokens=6,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            raw = str(tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True)).strip()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        call = normalize_predicted_bid(raw) or "Pass"
        return BidResponse(
            call=call,
            raw_output=raw,
            adapter=req.adapter,
            latency_ms=dt_ms,
        )

    return app
