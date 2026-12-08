from __future__ import annotations

from types import SimpleNamespace

from tenace.agent import extract_recommended_auction_action
from tenace.domain.types import PASS_ACTION, CandidateOption, StrategyState
from tenace.finetune.eval_duplicate import LoRAAuctionStrategist, build_benchmark_result
from tenace.finetune.train_lora import build_parser, format_progress_payload


def test_extract_recommended_auction_action_accepts_bid_pass_prefix() -> None:
    candidates = [
        CandidateOption(action=PASS_ACTION, label="Pass"),
        CandidateOption(action=55, label="1C"),
    ]
    assert (
        extract_recommended_auction_action("Bid Pass; LoRA 21gf_gib auction call.", candidates)
        == PASS_ACTION
    )
    assert extract_recommended_auction_action("Pass; LoRA 21gf_gib auction call.", candidates) == PASS_ACTION


def test_lora_auction_strategist_formats_pass_without_bid_prefix() -> None:
    client = LoRAAuctionStrategist(predict_fn=lambda _prompt: "Pass", system_id="21gf_gib")
    user_prompt = (
        "Phase: auction | Seat: NORTH | Dealer: NORTH | Vulnerability: None | Scoring: IMP\n"
        "Own Hand (4 HCP): S:9 7 4 2 | H:8 6 3 | D:K 5 2 | C:T 4 3\n"
        "Auction so far: (none)\n"
    )
    strat = client.generate_structured("sys", user_prompt, StrategyState)
    assert strat.plan_summary.startswith("Pass;")
    cands = [CandidateOption(action=PASS_ACTION, label="Pass"), CandidateOption(action=55, label="1C")]
    assert extract_recommended_auction_action(strat.plan_summary, cands) == PASS_ACTION


def test_build_benchmark_result_records_opponent_adapter_uri() -> None:
    fake_summary = SimpleNamespace(
        total_imps_team_a=12,
        total_imps_team_b=-12,
        boards=[],
        telemetry={"team_a_evaluator_calls": 0, "team_b_evaluator_calls": 0},
    )
    payload = build_benchmark_result(
        summary=fake_summary,
        system_id="21gf_gib",
        adapter_uri="gs://bucket/adapters/run3a",
        opponent_adapter_uri="gs://bucket/adapters/run2",
        boards=32,
        seed=7001,
        lora_calls=200,
        total_latency_s=80.0,
    )
    assert payload["opponent_adapter_uri"] == "gs://bucket/adapters/run2"
    assert payload["opponent_lora_calls"] == 0
    assert payload["team_a_total_imps"] == 12


def test_format_progress_payload_computes_throughput_and_eta() -> None:
    payload = format_progress_payload(
        stage="training",
        step=50,
        max_steps=500,
        epoch=0.1,
        loss=0.1923,
        elapsed_s=100.0,
        effective_batch_size=16,
    )
    assert payload["stage"] == "training"
    assert payload["step"] == 50
    assert payload["max_steps"] == 500
    assert payload["steps_per_sec"] == 0.5
    assert payload["examples_per_sec"] == 8.0
    assert payload["eta_min"] == 15.0
    assert payload["loss"] == 0.1923
    assert payload["updated_at_utc"].endswith("Z")


def test_train_parser_exposes_progress_and_checkpoint_flags() -> None:
    args = build_parser().parse_args(
        [
            "--train-jsonl=/tmp/train.jsonl",
            "--progress-every-steps=25",
            "--gcs-checkpoint-steps=625",
        ]
    )
    assert args.progress_every_steps == 25
    assert args.gcs_checkpoint_steps == 625
