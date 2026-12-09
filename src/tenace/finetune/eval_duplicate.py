"""Duplicate Bridge IMP benchmark harness & Tenace Strategist adapter for PEFT LoRA bidders."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import re
import time
from typing import Any, TypeVar

from pydantic import BaseModel

from tenace.domain.types import Seat, StrategyState
from tenace.finetune.dataset import format_compact_auction_prompt
from tenace.finetune.train_lora import (
    _download_gcs_model_dir,
    _download_if_gcs_file,
    _load_jsonl_rows,
    _load_model_for_lora,
    _resolve_hf_token,
    _upload_dir_to_gcs,
    build_prompt_completion_pair,
    compute_eval_metrics,
    normalize_predicted_bid,
)

T = TypeVar("T", bound=BaseModel)

_SEAT_RE = re.compile(r"\bSeat:\s*(NORTH|EAST|SOUTH|WEST)\b", flags=re.IGNORECASE)
_DEALER_RE = re.compile(r"\bDealer:\s*(NORTH|EAST|SOUTH|WEST)\b", flags=re.IGNORECASE)
_SCORING_RE = re.compile(r"\bScoring:\s*([^\n|]+)", flags=re.IGNORECASE)
_VUL_RE = re.compile(r"\b(?:Vul|Vulnerability):\s*([^\n(|]+)", flags=re.IGNORECASE)
_HAND_LINE_RE = re.compile(r"Own Hand[^:]*:\s*(.+)", flags=re.IGNORECASE)
_SUIT_SEG_RE = re.compile(r"\b([SHDC]):\s*([^|\n]+)", flags=re.IGNORECASE)
_AUCT_LINE_RE = re.compile(r"Auction(?:\s+Sequence|\s+so\s+far)?:\s*(.+)", flags=re.IGNORECASE)
_AUCT_TOKEN_RE = re.compile(
    r"\b(NORTH|EAST|SOUTH|WEST|N|E|S|W):([1-7](?:NT|N|[CDHS])|Pass|Dbl|RDbl|X|XX)\b",
    flags=re.IGNORECASE,
)


def _extract_hand_pbn(user_prompt: str) -> str:
    m_line = _HAND_LINE_RE.search(user_prompt)
    if m_line is None:
        raise ValueError("Could not parse Own Hand line from Strategist user_prompt")
    suit_map: dict[str, str] = {"S": "", "H": "", "D": "", "C": ""}
    for sm in _SUIT_SEG_RE.finditer(m_line.group(1)):
        s_key = sm.group(1).upper()
        raw_ranks = sm.group(2).strip()
        if raw_ranks.lower() in ("none", "-", "(none)"):
            suit_map[s_key] = ""
        else:
            suit_map[s_key] = "".join(raw_ranks.upper().split())
    return f"{suit_map['S']}.{suit_map['H']}.{suit_map['D']}.{suit_map['C']}"


def _extract_vul_flags(user_prompt: str) -> tuple[bool, bool]:
    m = _VUL_RE.search(user_prompt)
    if m is None:
        return False, False
    v = m.group(1).strip().upper()
    if "BOTH" in v or "ALL" in v:
        return True, True
    if "N/S" in v or "NS" in v:
        return True, False
    if "E/W" in v or "EW" in v:
        return False, True
    return False, False


def _extract_scoring_mode(user_prompt: str) -> str:
    m = _SCORING_RE.search(user_prompt)
    if m is None:
        return "IMP"
    s = m.group(1).upper()
    if "MATCHPOINT" in s or re.search(r"\bMP\b", s):
        return "MP"
    return "IMP"


def _extract_auction_calls(user_prompt: str) -> list[tuple[str, str]]:
    m = _AUCT_LINE_RE.search(user_prompt)
    if m is None:
        return []
    raw = m.group(1).strip()
    if raw.lower().startswith("(no"):
        return []
    calls: list[tuple[str, str]] = []
    for seat_raw, call_raw in _AUCT_TOKEN_RE.findall(raw):
        norm = normalize_predicted_bid(call_raw)
        if norm is not None:
            calls.append((seat_raw.upper(), norm))
    return calls


class LoRAAuctionStrategist:
    """Tenace `StructuredModelClient` bridging auction prompts to a fine-tuned LoRA bidder."""

    def __init__(
        self,
        *,
        predict_fn: Callable[[str], str],
        system_id: str = "21gf_gib",
        prompt_version: str = "v2",
    ) -> None:
        self._predict_fn = predict_fn
        self.system_id = system_id
        self.prompt_version = prompt_version
        self.call_count = 0
        self.total_latency_s = 0.0

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        del system_prompt
        if schema is not StrategyState:
            raise ValueError(f"LoRAAuctionStrategist only produces StrategyState, got {schema!r}")

        m_seat = _SEAT_RE.search(user_prompt)
        if m_seat is None:
            raise ValueError("Missing Seat in Strategist prompt")
        seat = m_seat.group(1).upper()
        auction_calls = _extract_auction_calls(user_prompt)
        m_dealer = _DEALER_RE.search(user_prompt)
        if m_dealer is not None:
            dealer = m_dealer.group(1).upper()
        elif auction_calls:
            dealer = auction_calls[0][0]
        else:
            dealer = seat

        ns_vul, ew_vul = _extract_vul_flags(user_prompt)
        scoring = _extract_scoring_mode(user_prompt)
        hand_pbn = _extract_hand_pbn(user_prompt)

        compact_prompt = format_compact_auction_prompt(
            system_id=self.system_id,
            scoring_mode=scoring,
            dealer=dealer,
            ns_vulnerable=ns_vul,
            ew_vulnerable=ew_vul,
            seat=seat,
            hand_pbn=hand_pbn,
            auction_calls=auction_calls,
            prompt_version=self.prompt_version,
        )
        t0 = time.perf_counter()
        raw_out = self._predict_fn(compact_prompt)
        self.total_latency_s += time.perf_counter() - t0
        self.call_count += 1

        call = normalize_predicted_bid(raw_out) or "Pass"
        directive = "Pass" if call == "Pass" else f"Bid {call}"
        return StrategyState(  # type: ignore[return-value]
            phase="auction",
            plan_summary=f"{directive}; LoRA {self.system_id} auction call.",
            target_or_threat="System auction",
            assumptions=[],
            seat_constraints={},
            revision=1,
        )


def resolve_pass_token_ids(tokenizer: Any) -> list[int]:
    """Return unique single-token vocabulary IDs representing `Pass` without biasing spaces."""
    ids: list[int] = []
    for text in ("Pass", " Pass"):
        encoded = list(tokenizer.encode(text, add_special_tokens=False))
        if len(encoded) == 1 and int(encoded[0]) not in ids:
            ids.append(int(encoded[0]))
    if not ids:
        fallback = list(tokenizer.encode("Pass", add_special_tokens=False))
        if fallback:
            ids.append(int(fallback[0]))
    return ids


def sweep_pass_logit_biases(
    records: Sequence[dict[str, Any]],
    biases: Sequence[float],
) -> list[dict[str, Any]]:
    """Exactly evaluate non-negative step-0 greedy `Pass` logit biases from saved margins."""
    targets = [str(r["target"]) for r in records]
    results: list[dict[str, Any]] = []
    for raw_bias in biases:
        bias = float(raw_bias)
        if bias < 0.0:
            raise ValueError(f"sweep_pass_logit_biases requires non-negative biases, got {bias!r}")
        preds: list[str] = []
        miss_tgt_pass = 0
        miss_pred_pass = 0
        for rec in records:
            base_pred = str(rec.get("base_prediction") or "")
            best_pass = float(rec["best_pass_logit"])
            best_other = float(rec["best_other_logit"])
            pred = "Pass" if (best_pass + bias > best_other or base_pred == "Pass") else base_pred
            preds.append(pred)
            tgt = str(rec["target"])
            if pred != tgt:
                if tgt == "Pass":
                    miss_tgt_pass += 1
                if pred == "Pass":
                    miss_pred_pass += 1
        metrics = compute_eval_metrics(preds, targets)
        metrics["bias"] = round(bias, 4)
        metrics["miss_tgt_pass"] = miss_tgt_pass
        metrics["miss_pred_pass"] = miss_pred_pass
        results.append(metrics)
    return results


def select_best_pass_bias(sweep_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the sweep entry maximizing exact match, breaking ties by error balance."""
    if not sweep_rows:
        raise ValueError("sweep_rows must not be empty")
    return min(
        sweep_rows,
        key=lambda row: (
            -float(row["exact_match"]),
            abs(int(row["miss_tgt_pass"]) - int(row["miss_pred_pass"])),
            abs(float(row["bias"])),
        ),
    )


def _run_pass_bias_sweep(
    *,
    model: Any,
    tokenizer: Any,
    val_jsonl: str,
    work_dir: Path,
    biases: Sequence[float],
    pass_token_ids: Sequence[int],
    batch_size: int = 32,
    adapter_name: str | None = None,
) -> dict[str, Any]:
    import torch

    val_path = _download_if_gcs_file(val_jsonl, work_dir / "data" / "sweep_val.jsonl")
    raw_rows = _load_jsonl_rows(val_path)
    prepared = []
    for rec in raw_rows:
        msgs = rec["messages"]
        pair = build_prompt_completion_pair(msgs, tokenizer)
        prepared.append(
            {
                "prompt": pair["prompt"],
                "target": normalize_predicted_bid(str(msgs[-1]["content"])) or str(msgs[-1]["content"]).strip(),
            }
        )

    if adapter_name is not None:
        model.set_adapter(adapter_name)
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    records: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(prepared), batch_size):
                batch = prepared[start : start + batch_size]
                enc = tokenizer(
                    [r["prompt"] for r in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                in_len = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc,
                    max_new_tokens=6,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                step0 = out.scores[0].float()
                best_pass = step0[:, list(pass_token_ids)].max(dim=-1).values
                masked = step0.clone()
                masked[:, list(pass_token_ids)] = float("-inf")
                best_other = masked.max(dim=-1).values
                decoded = tokenizer.batch_decode(out.sequences[:, in_len:], skip_special_tokens=True)
                for row, txt, bp, bo in zip(
                    batch, decoded, best_pass.tolist(), best_other.tolist(), strict=True
                ):
                    records.append(
                        {
                            "target": row["target"],
                            "base_prediction": normalize_predicted_bid(txt) or "",
                            "best_pass_logit": float(bp),
                            "best_other_logit": float(bo),
                        }
                    )
    finally:
        tokenizer.padding_side = orig_padding_side

    sweep_rows = sweep_pass_logit_biases(records, biases)
    best = select_best_pass_bias(sweep_rows)
    return {
        "val_jsonl": val_jsonl,
        "total": len(records),
        "pass_token_ids": list(pass_token_ids),
        "best": best,
        "rows": sweep_rows,
    }


def _load_peft_bundle(
    *,
    base_model: str,
    adapter_uri: str,
    work_dir: Path,
    opponent_adapter_uri: str | None = None,
    hf_token_secret: str | None = None,
    attn_implementation: str = "eager",
) -> tuple[Any, Any, bool, list[int]]:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig

    hf_token = _resolve_hf_token(hf_token_secret)
    model_src = (
        str(_download_gcs_model_dir(base_model, work_dir / "base_model"))
        if base_model.startswith("gs://")
        else base_model
    )
    adapter_src = (
        str(_download_gcs_model_dir(adapter_uri, work_dir / "adapter_team_a"))
        if adapter_uri.startswith("gs://")
        else adapter_uri
    )
    opp_src = (
        (
            str(_download_gcs_model_dir(opponent_adapter_uri, work_dir / "adapter_team_b"))
            if opponent_adapter_uri.startswith("gs://")
            else opponent_adapter_uri
        )
        if opponent_adapter_uri
        else None
    )

    tok_kwargs: dict[str, Any] = {}
    if hf_token and not Path(model_src).exists():
        tok_kwargs["token"] = hf_token
    tokenizer = AutoTokenizer.from_pretrained(model_src, **tok_kwargs)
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
        attn_implementation=attn_implementation,
    )
    model = PeftModel.from_pretrained(base, adapter_src, adapter_name="team_a")
    has_opp = opp_src is not None
    if has_opp:
        model.load_adapter(opp_src, adapter_name="team_b")
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()
    return model, tokenizer, has_opp, resolve_pass_token_ids(tokenizer)


def _make_adapter_predictor(
    *,
    model: Any,
    tokenizer: Any,
    adapter_name: str,
    switch_adapter: bool,
    pass_token_ids: Sequence[int],
    pass_logit_bias: float = 0.0,
) -> Callable[[str], str]:
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    device = next(model.parameters()).device
    ids_list = list(pass_token_ids)
    bias_val = float(pass_logit_bias)

    class _FirstStepBias(LogitsProcessor):
        def __init__(self, prompt_len: int) -> None:
            self._prompt_len = prompt_len

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if input_ids.shape[1] == self._prompt_len:
                scores = scores.clone()
                scores[:, ids_list] = scores[:, ids_list] + bias_val
            return scores

    def _predict(compact_prompt: str) -> str:
        if switch_adapter:
            model.set_adapter(adapter_name)
        msgs = [
            {
                "role": "user",
                "content": f"Output ONLY the single best legal bridge call.\n{compact_prompt}",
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
        enc = tokenizer(rendered, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": 6,
            "do_sample": False,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if bias_val != 0.0 and ids_list:
            gen_kwargs["logits_processor"] = LogitsProcessorList([_FirstStepBias(in_len)])
        with torch.inference_mode():
            out_ids = model.generate(**enc, **gen_kwargs)
        return str(tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True)).strip()

    return _predict


def _build_local_peft_predictors(
    *,
    base_model: str,
    adapter_uri: str,
    work_dir: Path,
    opponent_adapter_uri: str | None = None,
    pass_logit_bias: float = 0.0,
    opponent_pass_logit_bias: float = 0.0,
    hf_token_secret: str | None = None,
    attn_implementation: str = "eager",
) -> tuple[Callable[[str], str], Callable[[str], str] | None]:
    model, tokenizer, has_opp, pass_ids = _load_peft_bundle(
        base_model=base_model,
        adapter_uri=adapter_uri,
        work_dir=work_dir,
        opponent_adapter_uri=opponent_adapter_uri,
        hf_token_secret=hf_token_secret,
        attn_implementation=attn_implementation,
    )
    pred_a = _make_adapter_predictor(
        model=model,
        tokenizer=tokenizer,
        adapter_name="team_a",
        switch_adapter=has_opp,
        pass_token_ids=pass_ids,
        pass_logit_bias=pass_logit_bias,
    )
    pred_b = (
        _make_adapter_predictor(
            model=model,
            tokenizer=tokenizer,
            adapter_name="team_b",
            switch_adapter=True,
            pass_token_ids=pass_ids,
            pass_logit_bias=opponent_pass_logit_bias,
        )
        if has_opp
        else None
    )
    return pred_a, pred_b


def _build_local_peft_predictor(
    *,
    base_model: str,
    adapter_uri: str,
    work_dir: Path,
    hf_token_secret: str | None = None,
    attn_implementation: str = "eager",
) -> Callable[[str], str]:
    pred_a, _ = _build_local_peft_predictors(
        base_model=base_model,
        adapter_uri=adapter_uri,
        work_dir=work_dir,
        hf_token_secret=hf_token_secret,
        attn_implementation=attn_implementation,
    )
    return pred_a


class TimedStructuredClient:
    """Thin latency/call-count wrapper around any Tenace `StructuredModelClient`."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.call_count = 0
        self.total_latency_s = 0.0

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        t0 = time.perf_counter()
        result = self._inner.generate_structured(system_prompt, user_prompt, schema)
        self.total_latency_s += time.perf_counter() - t0
        self.call_count += 1
        return result


def build_benchmark_result(
    *,
    summary: Any,
    system_id: str,
    adapter_uri: str,
    boards: int,
    seed: int,
    lora_calls: int,
    total_latency_s: float,
    opponent_adapter_uri: str | None = None,
    opponent_model: str | None = None,
    opponent_usage: dict[str, Any] | None = None,
    pass_logit_bias: float = 0.0,
    opponent_pass_logit_bias: float = 0.0,
    opponent_lora_calls: int = 0,
    opponent_total_latency_s: float = 0.0,
    use_double_dummy_result: bool = True,
) -> dict[str, Any]:
    """Serialize a `MatchSummary` and LoRA timing counters into benchmark JSON."""
    avg_ms = round(1000.0 * total_latency_s / lora_calls, 1) if lora_calls else 0.0
    opp_avg_ms = (
        round(1000.0 * opponent_total_latency_s / opponent_lora_calls, 1)
        if opponent_lora_calls
        else 0.0
    )
    board_count = len(summary.boards)
    mean_imp = round(summary.total_imps_team_a / board_count, 3) if board_count else 0.0
    payload: dict[str, Any] = {
        "system_id": system_id,
        "adapter_uri": adapter_uri,
        "opponent_adapter_uri": opponent_adapter_uri,
        "opponent_model": opponent_model,
        "pass_logit_bias": float(pass_logit_bias),
        "opponent_pass_logit_bias": float(opponent_pass_logit_bias),
        "boards": boards,
        "seed": seed,
        "use_double_dummy_result": use_double_dummy_result,
        "lora_calls": lora_calls,
        "avg_ms_per_bid": avg_ms,
        "opponent_lora_calls": opponent_lora_calls,
        "opponent_avg_ms_per_bid": opp_avg_ms,
        "team_a_total_imps": summary.total_imps_team_a,
        "team_b_total_imps": summary.total_imps_team_b,
        "mean_imp_per_board": mean_imp,
        "telemetry": dict(summary.telemetry),
        "board_results": [b.model_dump(mode="json") for b in summary.boards],
    }
    if opponent_usage is not None:
        payload["opponent_usage"] = dict(opponent_usage)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a Duplicate Bridge IMP benchmark of a fine-tuned LoRA bidder."
    )
    parser.add_argument(
        "--base-model",
        default="gs://vertex-model-garden-public-us/gemma4/gemma-4-E4B-it",
    )
    parser.add_argument("--adapter-uri", required=True, help="Local dir or gs:// adapter URI.")
    parser.add_argument(
        "--opponent-adapter-uri",
        default=None,
        help="Optional local dir or gs:// PEFT adapter URI for Team B head-to-head.",
    )
    parser.add_argument(
        "--opponent-gemini-model",
        default=None,
        help="Optional Vertex Gemini model ID for Team B head-to-head (e.g. gemini-4-neon).",
    )
    parser.add_argument("--opponent-thinking-level", default="LOW")
    parser.add_argument("--opponent-fallback-model", default="gemini-3.8-flash")
    parser.add_argument("--opponent-evaluator-model", default="gemini-3.8-flash")
    parser.add_argument("--opponent-gcp-project", default=None)
    parser.add_argument("--opponent-gcp-location", default="global")
    parser.add_argument("--opponent-timeout-s", type=float, default=25.0)
    parser.add_argument("--system-id", default="21gf_gib")
    parser.add_argument("--pass-logit-bias", type=float, default=0.0)
    parser.add_argument("--opponent-pass-logit-bias", type=float, default=0.0)
    parser.add_argument("--sweep-val-jsonl", default=None)
    parser.add_argument(
        "--sweep-biases",
        default="0.0,0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.25,3.5,3.75,4.0",
    )
    parser.add_argument("--sweep-batch-size", type=int, default=32)
    parser.add_argument("--auto-select-bias", action="store_true", default=False)
    parser.add_argument("--boards", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7001)
    parser.add_argument("--dds-worlds", type=int, default=12)
    parser.add_argument("--output-dir", default="/tmp/tenace_dup_bench")
    parser.add_argument("--gcs-output-uri", default=None)
    parser.add_argument("--hf-token-secret", default=None)
    args = parser.parse_args(argv)
    if args.opponent_adapter_uri and args.opponent_gemini_model:
        parser.error("Specify at most one of --opponent-adapter-uri or --opponent-gemini-model")

    from tenace.agent import TenaceAgent
    from tenace.cli import HeuristicMockModelClient
    from tenace.harness.duplicate import DuplicateMatchRunner
    from tenace.layer3_rules import RuleDDSEvaluator
    from tenace.models.clients import ModelUsageTracker, VertexGeminiClient
    from tenace.skills import load_bidding_skill

    work_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / "results"
    out_path.mkdir(parents=True, exist_ok=True)

    model, tokenizer, has_opp, pass_ids = _load_peft_bundle(
        base_model=args.base_model,
        adapter_uri=args.adapter_uri,
        opponent_adapter_uri=args.opponent_adapter_uri,
        work_dir=work_dir,
        hf_token_secret=args.hf_token_secret,
    )
    team_a_bias = float(args.pass_logit_bias)
    if args.sweep_val_jsonl:
        biases = [float(x.strip()) for x in args.sweep_biases.split(",") if x.strip()]
        t_sweep = time.perf_counter()
        sweep_report = _run_pass_bias_sweep(
            model=model,
            tokenizer=tokenizer,
            val_jsonl=args.sweep_val_jsonl,
            work_dir=work_dir,
            biases=biases,
            pass_token_ids=pass_ids,
            batch_size=args.sweep_batch_size,
            adapter_name="team_a" if has_opp else None,
        )
        (out_path / "pass_bias_sweep.json").write_text(
            json.dumps(sweep_report, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"PASS_BIAS_SWEEP ({time.perf_counter() - t_sweep:.1f}s) best={json.dumps(sweep_report['best'])}",
            flush=True,
        )
        if args.auto_select_bias:
            team_a_bias = float(sweep_report["best"]["bias"])
        if args.boards <= 0:
            if args.gcs_output_uri:
                _upload_dir_to_gcs(out_path, args.gcs_output_uri)
            return 0

    predict_a = _make_adapter_predictor(
        model=model,
        tokenizer=tokenizer,
        adapter_name="team_a",
        switch_adapter=has_opp,
        pass_token_ids=pass_ids,
        pass_logit_bias=team_a_bias,
    )
    predict_b = (
        _make_adapter_predictor(
            model=model,
            tokenizer=tokenizer,
            adapter_name="team_b",
            switch_adapter=True,
            pass_token_ids=pass_ids,
            pass_logit_bias=float(args.opponent_pass_logit_bias),
        )
        if has_opp
        else None
    )
    lora_client = LoRAAuctionStrategist(
        predict_fn=predict_a,
        system_id=args.system_id,
        prompt_version="v2",
    )
    opp_lora_client = (
        LoRAAuctionStrategist(
            predict_fn=predict_b,
            system_id=args.system_id,
            prompt_version="v2",
        )
        if predict_b is not None
        else None
    )
    play_client = HeuristicMockModelClient()
    eval_client = HeuristicMockModelClient()
    card = load_bidding_skill(args.system_id).to_convention_card()

    opp_strategist_client: Any = opp_lora_client if opp_lora_client is not None else play_client
    opp_eval_client: Any = eval_client
    opp_model_label: str | None = None
    opp_usage_tracker: ModelUsageTracker | None = None
    if args.opponent_gemini_model:
        opp_usage_tracker = ModelUsageTracker()
        opp_thinking = str(args.opponent_thinking_level).upper()
        fallback_cli = (
            VertexGeminiClient(
                project=args.opponent_gcp_project,
                location=args.opponent_gcp_location,
                model=args.opponent_fallback_model,
                thinking_level="LOW",
                seed=args.seed,
                usage_tracker=opp_usage_tracker,
            )
            if args.opponent_fallback_model
            else None
        )
        raw_gemini = VertexGeminiClient(
            project=args.opponent_gcp_project,
            location=args.opponent_gcp_location,
            model=args.opponent_gemini_model,
            thinking_level=opp_thinking,  # type: ignore[arg-type]
            seed=args.seed,
            request_timeout_s=args.opponent_timeout_s,
            fallback_client=fallback_cli,
            usage_tracker=opp_usage_tracker,
        )
        opp_strategist_client = TimedStructuredClient(raw_gemini)
        if args.opponent_evaluator_model:
            opp_eval_client = VertexGeminiClient(
                project=args.opponent_gcp_project,
                location=args.opponent_gcp_location,
                model=args.opponent_evaluator_model,
                thinking_level="LOW",
                seed=args.seed,
                usage_tracker=opp_usage_tracker,
            )
        opp_model_label = f"{args.opponent_gemini_model}@{opp_thinking}"

    def lora_team(seat: Seat) -> TenaceAgent:
        return TenaceAgent(
            seat=seat,
            strategist_client=lora_client,
            play_strategist_client=play_client,
            evaluator_client=eval_client,
            dds_evaluator=RuleDDSEvaluator(
                num_worlds=args.dds_worlds, rng_seed=(args.seed * 31) + int(seat)
            ),
            convention_card=card,
            fast_auction=True,
            max_play_replans=1,
        )

    def opponent_team(seat: Seat) -> TenaceAgent:
        return TenaceAgent(
            seat=seat,
            strategist_client=opp_strategist_client,
            play_strategist_client=play_client,
            evaluator_client=opp_eval_client,
            dds_evaluator=RuleDDSEvaluator(
                num_worlds=args.dds_worlds, rng_seed=(args.seed * 37) + int(seat) + 100
            ),
            convention_card=card,
            fast_auction=True,
            max_play_replans=1,
        )

    runner = DuplicateMatchRunner(
        tournament_seed=args.seed,
        use_double_dummy_result=True,
    )
    team_b_desc = opp_model_label or args.opponent_adapter_uri or "mock"
    print(
        f"Running {args.boards}-board duplicate IMP benchmark "
        f"(system={args.system_id}, seed={args.seed}, dds_worlds={args.dds_worlds}, "
        f"team_a={args.adapter_uri} [pass_bias={team_a_bias}], "
        f"team_b={team_b_desc} [pass_bias={args.opponent_pass_logit_bias}]) ...",
        flush=True,
    )
    t_match = time.perf_counter()
    summary = runner.play_match(
        team_a_factory=lora_team,
        team_b_factory=opponent_team,
        num_boards=args.boards,
    )
    print(f"Completed {len(summary.boards)} boards in {time.perf_counter() - t_match:.1f}s.", flush=True)
    opp_calls = int(getattr(opp_strategist_client, "call_count", 0))
    opp_lat_s = float(getattr(opp_strategist_client, "total_latency_s", 0.0))
    result = build_benchmark_result(
        summary=summary,
        system_id=args.system_id,
        adapter_uri=args.adapter_uri,
        opponent_adapter_uri=args.opponent_adapter_uri,
        opponent_model=opp_model_label,
        opponent_usage=opp_usage_tracker.snapshot() if opp_usage_tracker is not None else None,
        pass_logit_bias=team_a_bias,
        opponent_pass_logit_bias=float(args.opponent_pass_logit_bias),
        boards=args.boards,
        seed=args.seed,
        lora_calls=lora_client.call_count,
        total_latency_s=lora_client.total_latency_s,
        opponent_lora_calls=opp_calls,
        opponent_total_latency_s=opp_lat_s,
        use_double_dummy_result=True,
    )
    (out_path / "duplicate_benchmark.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DUPLICATE_BENCHMARK: {json.dumps({k: v for k, v in result.items() if k != 'board_results'})}", flush=True)
    if args.gcs_output_uri:
        _upload_dir_to_gcs(out_path, args.gcs_output_uri)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
