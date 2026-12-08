from __future__ import annotations

from types import SimpleNamespace

from tenace.finetune.eval_duplicate import (
    build_benchmark_result,
    resolve_pass_token_ids,
    select_best_pass_bias,
    sweep_pass_logit_biases,
)


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        mapping = {"Pass": [101], " Pass": [102]}
        return mapping.get(text, [])


class _MultiTokenSpaceTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        mapping = {"Pass": [101], " Pass": [7, 101]}
        return mapping.get(text, [])


def test_resolve_pass_token_ids_collects_unique_single_tokens() -> None:
    assert resolve_pass_token_ids(_FakeTokenizer()) == [101, 102]
    assert resolve_pass_token_ids(_MultiTokenSpaceTokenizer()) == [101]


def test_sweep_pass_logit_biases_flips_only_when_biased_pass_beats_other() -> None:
    records = [
        # Margin = 0.8 -> stays 4D at 0.0 and 0.5, flips to Pass at 1.0 (fixes overbid!)
        {"target": "Pass", "base_prediction": "4D", "best_pass_logit": 1.0, "best_other_logit": 1.8},
        # Margin = 2.5 -> stays 1NT up to 2.0, flips to Pass at 3.0 (hurts constructive bid)
        {"target": "1NT", "base_prediction": "1NT", "best_pass_logit": 0.0, "best_other_logit": 2.5},
        # Already Pass -> remains Pass for all non-negative biases
        {"target": "Pass", "base_prediction": "Pass", "best_pass_logit": 3.0, "best_other_logit": 1.0},
    ]
    rows = sweep_pass_logit_biases(records, [0.0, 0.5, 1.0, 2.0, 3.0])
    by_bias = {r["bias"]: r for r in rows}

    assert by_bias[0.0]["exact_match"] == round(2 / 3, 4)
    assert by_bias[0.0]["miss_tgt_pass"] == 1
    assert by_bias[0.0]["miss_pred_pass"] == 0

    assert by_bias[0.5]["exact_match"] == round(2 / 3, 4)
    assert by_bias[1.0]["exact_match"] == 1.0
    assert by_bias[1.0]["miss_tgt_pass"] == 0
    assert by_bias[1.0]["miss_pred_pass"] == 0

    assert by_bias[3.0]["exact_match"] == round(2 / 3, 4)
    assert by_bias[3.0]["miss_tgt_pass"] == 0
    assert by_bias[3.0]["miss_pred_pass"] == 1

    best = select_best_pass_bias(rows)
    assert best["bias"] == 1.0


def test_build_benchmark_result_records_pass_logit_biases() -> None:
    fake_summary = SimpleNamespace(
        total_imps_team_a=24,
        total_imps_team_b=-24,
        boards=[],
        telemetry={},
    )
    payload = build_benchmark_result(
        summary=fake_summary,
        system_id="21gf_gib",
        adapter_uri="gs://bucket/a",
        opponent_adapter_uri="gs://bucket/b",
        pass_logit_bias=1.5,
        opponent_pass_logit_bias=0.0,
        boards=32,
        seed=7001,
        lora_calls=100,
        total_latency_s=50.0,
    )
    assert payload["pass_logit_bias"] == 1.5
    assert payload["opponent_pass_logit_bias"] == 0.0
