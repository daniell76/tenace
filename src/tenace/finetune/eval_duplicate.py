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
    _load_model_for_lora,
    _resolve_hf_token,
    _upload_dir_to_gcs,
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


def _build_local_peft_predictors(
    *,
    base_model: str,
    adapter_uri: str,
    work_dir: Path,
    opponent_adapter_uri: str | None = None,
    hf_token_secret: str | None = None,
    attn_implementation: str = "eager",
) -> tuple[Callable[[str], str], Callable[[str], str] | None]:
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
    if opp_src is not None:
        model.load_adapter(opp_src, adapter_name="team_b")
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()
    device = next(model.parameters()).device

    def _make_predict(adapter_name: str) -> Callable[[str], str]:
        def _predict(compact_prompt: str) -> str:
            if opp_src is not None:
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
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=6,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            return str(tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True)).strip()

        return _predict

    return _make_predict("team_a"), (_make_predict("team_b") if opp_src is not None else None)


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
    return {
        "system_id": system_id,
        "adapter_uri": adapter_uri,
        "opponent_adapter_uri": opponent_adapter_uri,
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
    parser.add_argument("--system-id", default="21gf_gib")
    parser.add_argument("--boards", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7001)
    parser.add_argument("--dds-worlds", type=int, default=12)
    parser.add_argument("--output-dir", default="/tmp/tenace_dup_bench")
    parser.add_argument("--gcs-output-uri", default=None)
    parser.add_argument("--hf-token-secret", default=None)
    args = parser.parse_args(argv)

    from tenace.agent import TenaceAgent
    from tenace.cli import HeuristicMockModelClient
    from tenace.harness.duplicate import DuplicateMatchRunner
    from tenace.layer3_rules import RuleDDSEvaluator
    from tenace.skills import load_bidding_skill

    work_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    predict_a, predict_b = _build_local_peft_predictors(
        base_model=args.base_model,
        adapter_uri=args.adapter_uri,
        opponent_adapter_uri=args.opponent_adapter_uri,
        work_dir=work_dir,
        hf_token_secret=args.hf_token_secret,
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
            strategist_client=opp_lora_client if opp_lora_client is not None else play_client,
            play_strategist_client=play_client,
            evaluator_client=eval_client,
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
    print(
        f"Running {args.boards}-board duplicate IMP benchmark "
        f"(system={args.system_id}, seed={args.seed}, dds_worlds={args.dds_worlds}, "
        f"team_a={args.adapter_uri}, team_b={args.opponent_adapter_uri or 'mock'}) ...",
        flush=True,
    )
    t_match = time.perf_counter()
    summary = runner.play_match(
        team_a_factory=lora_team,
        team_b_factory=opponent_team,
        num_boards=args.boards,
    )
    print(f"Completed {len(summary.boards)} boards in {time.perf_counter() - t_match:.1f}s.", flush=True)
    result = build_benchmark_result(
        summary=summary,
        system_id=args.system_id,
        adapter_uri=args.adapter_uri,
        opponent_adapter_uri=args.opponent_adapter_uri,
        boards=args.boards,
        seed=args.seed,
        lora_calls=lora_client.call_count,
        total_latency_s=lora_client.total_latency_s,
        opponent_lora_calls=opp_lora_client.call_count if opp_lora_client is not None else 0,
        opponent_total_latency_s=(
            opp_lora_client.total_latency_s if opp_lora_client is not None else 0.0
        ),
        use_double_dummy_result=True,
    )
    out_path = work_dir / "results"
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "duplicate_benchmark.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DUPLICATE_BENCHMARK: {json.dumps({k: v for k, v in result.items() if k != 'board_results'})}", flush=True)
    if args.gcs_output_uri:
        _upload_dir_to_gcs(out_path, args.gcs_output_uri)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
