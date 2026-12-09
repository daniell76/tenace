from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from tenace.domain.types import StrategyState
from tenace.finetune.eval_duplicate import (
    TimedStructuredClient,
    build_benchmark_result,
)


class _StubClient:
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[Any],
    ) -> Any:
        del system_prompt, user_prompt
        return schema(
            phase="auction",
            plan_summary="Bid 1NT; balanced 15-17 HCP.",
            target_or_threat="Game",
            assumptions=[],
            seat_constraints={},
            revision=1,
        )


def test_timed_structured_client_tracks_calls_and_latency() -> None:
    timed = TimedStructuredClient(_StubClient())
    out = timed.generate_structured("sys", "usr", StrategyState)
    assert out.plan_summary.startswith("Bid 1NT;")
    assert timed.call_count == 1
    assert timed.total_latency_s >= 0.0


def test_build_benchmark_result_records_gemini_opponent_metadata() -> None:
    fake_summary = SimpleNamespace(
        total_imps_team_a=-4,
        total_imps_team_b=4,
        boards=[],
        telemetry={"team_a_strategist_calls": 100, "team_b_strategist_calls": 98},
    )
    payload = build_benchmark_result(
        summary=fake_summary,
        system_id="21gf_gib",
        adapter_uri="gs://bucket/adapters/run4",
        opponent_model="gemini-4-neon@LOW",
        opponent_usage={"l1_calls": 98, "estimated_usd": 1.25},
        boards=32,
        seed=7001,
        lora_calls=100,
        total_latency_s=50.0,
        opponent_lora_calls=98,
        opponent_total_latency_s=637.0,
    )
    assert payload["opponent_model"] == "gemini-4-neon@LOW"
    assert payload["opponent_avg_ms_per_bid"] == 6500.0
    assert payload["opponent_usage"] == {"l1_calls": 98, "estimated_usd": 1.25}
