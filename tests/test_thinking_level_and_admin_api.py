from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tenace.cli import (
    ModelProfile,
    build_arg_parser,
    build_clients_for_profile,
    resolve_model_profiles,
)
from tenace.server import (
    _profile_cache_key,
    create_app,
    default_profile_from_env,
)


def test_model_profile_thinking_level_normalization_cli_and_client_forwarding() -> None:
    profile = ModelProfile(
        mode="vertex",
        project="demo-proj",
        strategist_model="gemini-4-neon",
        strategist_thinking_level="medium",  # type: ignore[arg-type]
        evaluator_backend="gemini",
        evaluator_thinking_level="low",  # type: ignore[arg-type]
    )
    assert profile.strategist_thinking_level == "MEDIUM"
    assert profile.evaluator_thinking_level == "LOW"
    assert "@MEDIUM" in profile.short_label()

    cleared = ModelProfile(
        mode="mock",
        strategist_thinking_level="default",  # type: ignore[arg-type]
        evaluator_thinking_level="",  # type: ignore[arg-type]
    )
    assert cleared.strategist_thinking_level is None
    assert cleared.evaluator_thinking_level is None

    with pytest.raises(ValueError):
        ModelProfile(mode="mock", strategist_thinking_level="ULTRA")  # type: ignore[arg-type]

    # CLI env + flag resolution (including --opponent tenace)
    parser = build_arg_parser(
        env={
            "TENACE_STRATEGIST_MODEL": "gemini-4-neon",
            "TENACE_STRATEGIST_THINKING_LEVEL": "medium",
            "TENACE_EVALUATOR_THINKING_LEVEL": "low",
        }
    )
    args = parser.parse_args(
        [
            "--mode",
            "mock",
            "--opponent",
            "tenace",
            "--opponent-strategist-thinking-level",
            "HIGH",
            "--opponent-evaluator-thinking-level",
            "MINIMAL",
        ]
    )
    team_a, team_b = resolve_model_profiles(args)
    assert team_a.strategist_thinking_level == "MEDIUM"
    assert team_a.evaluator_thinking_level == "LOW"
    assert team_b is not None
    assert team_b.strategist_thinking_level == "HIGH"
    assert team_b.evaluator_thinking_level == "MINIMAL"

    # Client construction forwards thinking_level to VertexGeminiClient
    with patch("tenace.cli.VertexGeminiClient") as mock_vgc:
        build_clients_for_profile(profile)
        assert mock_vgc.call_count == 2
        strat_kwargs = mock_vgc.call_args_list[0].kwargs
        eval_kwargs = mock_vgc.call_args_list[1].kwargs
        assert strat_kwargs["model"] == "gemini-4-neon"
        assert strat_kwargs["thinking_level"] == "MEDIUM"
        assert eval_kwargs["thinking_level"] == "LOW"


def test_server_env_cache_key_and_admin_config_api_hot_update() -> None:
    env_profile = default_profile_from_env(
        {
            "TENACE_MODE": "mock",
            "TENACE_STRATEGIST_MODEL": "gemini-4-neon",
            "TENACE_STRATEGIST_THINKING_LEVEL": "MEDIUM",
            "TENACE_EVALUATOR_THINKING_LEVEL": "LOW",
        }
    )
    assert env_profile.strategist_thinking_level == "MEDIUM"
    assert env_profile.evaluator_thinking_level == "LOW"

    other_profile = env_profile.model_copy(update={"strategist_thinking_level": "HIGH"})
    assert _profile_cache_key(env_profile) != _profile_cache_key(other_profile)

    app = create_app(
        default_profile=env_profile,
        default_dds_worlds=4,
        default_system="ccba",
    )
    client = TestClient(app)

    r_get = client.get("/v1/admin/config")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["profile"]["strategist_model"] == "gemini-4-neon"
    assert body["profile"]["strategist_thinking_level"] == "MEDIUM"
    assert body["profile"]["evaluator_thinking_level"] == "LOW"
    assert body["dds_worlds"] == 4
    assert body["default_system"] == "ccba"

    # Hot-update thinking level, strategist model, and dds_worlds via PATCH
    r_patch = client.patch(
        "/v1/admin/config",
        json={
            "strategist_model": "gemini-3.8-flash",
            "strategist_thinking_level": "LOW",
            "evaluator_thinking_level": "MEDIUM",
            "dds_worlds": 8,
            "default_system": "21gf",
        },
    )
    assert r_patch.status_code == 200
    updated = r_patch.json()
    assert updated["profile"]["strategist_model"] == "gemini-3.8-flash"
    assert updated["profile"]["strategist_thinking_level"] == "LOW"
    assert updated["profile"]["evaluator_thinking_level"] == "MEDIUM"
    assert updated["dds_worlds"] == 8
    assert updated["default_system"] == "21gf"

    # Reflected immediately in /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["profile"]["strategist_thinking_level"] == "LOW"
    assert r_health.json()["dds_worlds"] == 8

    # Clearing thinking level back to model default (null)
    r_clear = client.patch(
        "/v1/admin/config",
        json={"strategist_thinking_level": None},
    )
    assert r_clear.status_code == 200
    assert r_clear.json()["profile"]["strategist_thinking_level"] is None

    # Invalid thinking level rejected with 422
    r_bad = client.patch(
        "/v1/admin/config",
        json={"strategist_thinking_level": "SUPER_HIGH"},
    )
    assert r_bad.status_code == 422


def test_admin_config_token_guard_and_seat_api_thinking_level() -> None:
    app = create_app(
        default_profile=ModelProfile(mode="mock", strategist_thinking_level="MEDIUM"),
        default_dds_worlds=2,
        default_system="ccba",
        admin_token="secret-admin-tok",
    )
    client = TestClient(app)

    # GET works (read-only config), PATCH requires token
    assert client.get("/v1/admin/config").status_code == 200
    assert (
        client.patch("/v1/admin/config", json={"strategist_thinking_level": "LOW"}).status_code
        == 403
    )
    assert (
        client.patch(
            "/v1/admin/config",
            headers={"X-Admin-Token": "wrong"},
            json={"strategist_thinking_level": "LOW"},
        ).status_code
        == 403
    )

    ok_hdr = client.patch(
        "/v1/admin/config",
        headers={"X-Admin-Token": "secret-admin-tok"},
        json={"strategist_thinking_level": "LOW"},
    )
    assert ok_hdr.status_code == 200
    assert ok_hdr.json()["profile"]["strategist_thinking_level"] == "LOW"

    ok_bearer = client.patch(
        "/v1/admin/config",
        headers={"Authorization": "Bearer secret-admin-tok"},
        json={"strategist_thinking_level": "HIGH"},
    )
    assert ok_bearer.status_code == 200
    assert ok_bearer.json()["profile"]["strategist_thinking_level"] == "HIGH"

    # Seat Robot API accepts valid thinkingLevel and rejects invalid
    r_seat_ok = client.get(
        "/seat/bid",
        params={
            "dealer": "N",
            "seat": "N",
            "vul": "None",
            "ctx": "",
            "hand": "AKQ32.KJ4.A82.73",
            "thinkingLevel": "LOW",
        },
    )
    assert r_seat_ok.status_code == 200
    assert "bid" in r_seat_ok.json()

    r_seat_bad = client.get(
        "/seat/bid",
        params={
            "dealer": "N",
            "seat": "N",
            "vul": "None",
            "ctx": "",
            "hand": "AKQ32.KJ4.A82.73",
            "thinkingLevel": "BOGUS",
        },
    )
    assert r_seat_bad.status_code == 400
