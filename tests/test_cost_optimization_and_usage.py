from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from tenace.domain.types import StrategyState
from tenace.models.clients import (
    GLOBAL_USAGE_TRACKER,
    ModelUsageTracker,
    VertexGeminiClient,
    estimate_gemini_call_usd,
)
from tenace.server import ModelProfile, create_app


def test_vertex_client_places_schema_in_system_instruction_for_prefix_caching() -> None:
    captured_calls: list[dict[str, Any]] = []

    class _FakeUsage:
        prompt_token_count = 3000
        cached_content_token_count = 2500
        candidates_token_count = 200
        thoughts_token_count = 400

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            captured_calls.append({"model": model, "contents": contents, "config": config})
            return type(
                "_Resp",
                (),
                {
                    "text": '{"phase": "auction", "plan_summary": "Recommend 1D.", "assumptions": [], "seat_constraints": {}}',
                    "usage_metadata": _FakeUsage(),
                },
            )()

    tracker = ModelUsageTracker()
    fake_genai = type("_FakeGenai", (), {"models": _FakeModels()})()
    client = VertexGeminiClient(
        model="gemini-4-neon",
        thinking_level="LOW",
        genai_client=fake_genai,
        usage_tracker=tracker,
    )

    client.generate_structured("STATIC SYSTEM CARD", "Board 1: S:AKQ", StrategyState)
    client.generate_structured("STATIC SYSTEM CARD", "Board 2: S:JT9", StrategyState)

    assert len(captured_calls) == 2
    sys_1 = captured_calls[0]["config"].system_instruction
    sys_2 = captured_calls[1]["config"].system_instruction
    # Exact byte-identical system_instruction across boards, containing the JSON schema!
    assert sys_1 == sys_2
    assert "JSON Schema" in sys_1
    assert "STATIC SYSTEM CARD" in sys_1
    # Dynamic user contents do NOT repeat the JSON schema
    assert "JSON Schema" not in captured_calls[0]["contents"]
    assert captured_calls[0]["contents"] == "Board 1: S:AKQ"
    assert captured_calls[1]["contents"] == "Board 2: S:JT9"

    snap = tracker.snapshot()
    assert snap["l1_calls"] == 2
    assert snap["l1_prompt_tokens"] == 6000
    assert snap["l1_cached_tokens"] == 5000
    assert snap["l1_output_tokens"] == 400
    assert snap["l1_thought_tokens"] == 800
    assert snap["estimated_usd"] > 0.0


def test_estimate_gemini_call_usd_applies_95pct_cached_input_discount() -> None:
    # 1M uncached input ($3.00) + 0 cached + 0 output = $3.00
    assert abs(estimate_gemini_call_usd("gemini-4-neon", 1_000_000, 0, 0, 0) - 3.00) < 1e-6
    # 1M cached input ($0.15) + 0 uncached + 0 output = $0.15
    assert abs(estimate_gemini_call_usd("gemini-4-neon", 1_000_000, 1_000_000, 0, 0) - 0.15) < 1e-6
    # 1M output+thought ($15.00) = $15.00
    assert abs(estimate_gemini_call_usd("gemini-4-neon", 0, 0, 400_000, 600_000) - 15.00) < 1e-6


def test_health_endpoint_exposes_usage_since_start() -> None:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
    )
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "usage_since_start" in data
    usage = data["usage_since_start"]
    assert set(usage.keys()) >= {
        "l1_calls",
        "l1_prompt_tokens",
        "l1_cached_tokens",
        "l1_output_tokens",
        "l1_thought_tokens",
        "l2_calls",
        "estimated_usd",
    }
    assert GLOBAL_USAGE_TRACKER is not None


def test_cost_logger_emits_info_lines_even_under_default_uvicorn_warning_root() -> None:
    import logging

    cost_logger = logging.getLogger("tenace.cost")
    assert cost_logger.isEnabledFor(logging.INFO)
    assert any(isinstance(h, logging.StreamHandler) for h in cost_logger.handlers)


def test_compact_strategy_state_json_template_and_deduped_21gf_gib_skill() -> None:
    from tenace.models.clients import _format_schema_instruction
    from tenace.skills import load_bidding_skill

    tmpl = _format_schema_instruction(StrategyState)
    assert "Respond ONLY with a single valid JSON object matching this JSON Schema:" in tmpl
    assert len(tmpl) < 700
    assert "20 words" in tmpl

    card = load_bidding_skill("21gf_gib").to_convention_card()
    assert len(card.summary_rules) + len(card.detailed_rules) < 5500
    combined = f"{card.summary_rules}\n{card.detailed_rules}\n{card.calibration_notes}"
    assert "2M–2NT–3NT" in combined or "2H–2NT–3NT" in combined
    assert "3-3-5-2" in combined
    assert "weak 2" in combined.lower() and "takeout" in combined.lower()
