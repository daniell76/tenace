from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient

from tenace.agent import TenaceAgent
from tenace.cli import HeuristicMockModelClient, ModelProfile
from tenace.domain.types import Seat, StrategyState
from tenace.finetune.dataset import extract_pbn_bidding_examples
from tenace.finetune.eval_duplicate import LoRAAuctionStrategist, build_benchmark_result
from tenace.finetune.train_lora import resolve_lora_target_modules, select_device_map
from tenace.harness.duplicate import DuplicateMatchRunner
from tenace.layer3_rules import RuleDDSEvaluator
from tenace.server import create_app


class _CountingMockClient(HeuristicMockModelClient):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate_structured(self, system_prompt: str, user_prompt: str, schema: Any) -> Any:
        phase = self._parse_phase(user_prompt)
        self.calls.append(phase)
        return super().generate_structured(system_prompt, user_prompt, schema)


def test_agent_routes_play_phase_to_play_strategist_client() -> None:
    auction_strat = _CountingMockClient()
    play_strat = _CountingMockClient()
    evaluator = HeuristicMockModelClient()

    runner = DuplicateMatchRunner(tournament_seed=101, use_double_dummy_result=False)
    state = runner._new_dealt_board_state(1)

    agents = {
        seat: TenaceAgent(
            seat=seat,
            strategist_client=auction_strat,
            play_strategist_client=play_strat,
            evaluator_client=evaluator,
            dds_evaluator=RuleDDSEvaluator(num_worlds=2, rng_seed=10 + int(seat)),
            fast_auction=True,
            max_play_replans=1,
        )
        for seat in Seat
    }

    # Step through auction + first 6 play tricks
    steps = 0
    while not state.is_terminal() and steps < 60:
        cur = Seat(state.current_player())
        act = agents[cur].step(state)
        state.apply_action(act)
        steps += 1

    assert auction_strat.calls, "Expected auction calls on primary strategist"
    assert all(p == "auction" for p in auction_strat.calls)
    if play_strat.calls:
        assert all(p == "play" for p in play_strat.calls)


def test_server_accepts_play_strategist_config() -> None:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="21gf_gib",
        seat_api_only=True,
        play_strategist_model="gemini-3.8-flash",
        play_strategist_thinking_level="LOW",
    )
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200


def test_pbn_cc_filter_keeps_only_matching_partnership_seats(tmp_path: Path) -> None:
    sample = """
% PBN 2.1
% CC1 - /tmp/Precision.bbsa
% CC2 - /tmp/21GF-GIB.bbsa
[Event "MixedCC"]
[Board "1"]
[West "EPBot"]
[North "EPBot"]
[East "EPBot"]
[South "EPBot"]
[Dealer "N"]
[Vulnerable "None"]
[Deal "N:KT92.T75.864.K63 Q4.Q962.AT7.AT94 A73.3.KQ952.QJ72 J865.AKJ84.J3.85"]
[Scoring "MP"]
[Auction "N"]
1C 1D 1H 1S
Pass Pass Pass
"""
    pbn = tmp_path / "mixed.pbn"
    pbn.write_text(sample.strip() + "\n", encoding="utf-8")

    # CC1=Precision (NS), CC2=21GF-GIB (EW) -> only E and W turns should be emitted!
    exs = extract_pbn_bidding_examples(
        pbn,
        system_id="21gf_gib",
        prompt_version="v2",
        cc_filter="21GF-GIB",
    )
    assert len(exs) == 3  # E:1D, W:1S, E:Pass
    assert {e.seat for e in exs} == {"EAST", "WEST"}
    # Full auction history (including N:1C) must still appear in E's prompt!
    assert "N:1C" in exs[0].prompt
    assert exs[0].target_call == "1D"


def test_resolve_lora_target_modules_skips_moe_experts() -> None:
    moe_names = [
        "model.vision_tower.encoder.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.experts.down_proj",
        "model.language_model.layers.0.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.o_proj",
    ]
    pattern = resolve_lora_target_modules(moe_names)
    assert isinstance(pattern, str)
    rx = re.compile(pattern)
    assert rx.match("model.language_model.layers.0.self_attn.q_proj")
    assert rx.match("model.language_model.layers.0.mlp.down_proj")
    assert not rx.match("model.language_model.layers.0.experts.down_proj")
    assert not rx.match("model.language_model.layers.0.experts.gate_up_proj")
    assert not rx.match("model.vision_tower.encoder.layers.0.self_attn.q_proj")


def test_lora_auction_strategist_converts_tenace_prompt_to_v2_and_returns_strategy() -> None:
    seen_prompts: list[str] = []

    def fake_predict(v2_prompt: str) -> str:
        seen_prompts.append(v2_prompt)
        return "2C"

    client = LoRAAuctionStrategist(
        predict_fn=fake_predict,
        system_id="21gf_gib",
    )
    user_prompt = (
        "Phase: auction | Seat: NORTH | Dealer: SOUTH | Vulnerability: None | Scoring: MP\n"
        "Own Hand (16 HCP): S:K Q 9 7 | H:8 7 6 | D:A K 4 | C:A 5 2\n"
        "Auction so far: SOUTH:1NT, WEST:Pass\n"
    )
    strat = client.generate_structured("sys", user_prompt, StrategyState)
    assert strat.phase == "auction"
    assert strat.plan_summary.startswith("Bid 2C;")
    assert len(seen_prompts) == 1
    assert "HCP:16" in seen_prompts[0]
    assert "SHAPE:4-3-3-3" in seen_prompts[0]
    assert "HAND:S(4):KQ97 H(3):876 D(3):AK4 C(3):A52" in seen_prompts[0]
    assert "LAST:1NT" in seen_prompts[0]
    assert "PRT:1NT" in seen_prompts[0]


def test_build_benchmark_result_matches_real_match_summary() -> None:
    runner = DuplicateMatchRunner(tournament_seed=7001, use_double_dummy_result=True)
    mock = HeuristicMockModelClient()

    def make_bot(seat: Seat) -> TenaceAgent:
        return TenaceAgent(
            seat=seat,
            strategist_client=mock,
            evaluator_client=mock,
            dds_evaluator=RuleDDSEvaluator(num_worlds=1, rng_seed=7 + int(seat)),
            fast_auction=True,
            max_play_replans=1,
        )

    summary = runner.play_match(team_a_factory=make_bot, team_b_factory=make_bot, num_boards=1)
    payload = build_benchmark_result(
        summary=summary,
        system_id="21gf_gib",
        adapter_uri="gs://bucket/adapters/run3a",
        boards=1,
        seed=7001,
        lora_calls=4,
        total_latency_s=0.5,
    )
    assert payload["team_a_total_imps"] == summary.total_imps_team_a
    assert payload["team_b_total_imps"] == summary.total_imps_team_b
    assert payload["mean_imp_per_board"] == round(summary.total_imps_team_a / 1, 3)
    assert payload["avg_ms_per_bid"] == 125.0
    assert len(payload["board_results"]) == 1
    assert payload["telemetry"] == summary.telemetry


def test_select_device_map_balances_across_multiple_gpus() -> None:
    assert select_device_map(0) == "auto"
    assert select_device_map(1) == "auto"
    assert select_device_map(2) == "balanced"
