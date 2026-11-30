from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from tenace.cli import ModelProfile
from tenace.domain.types import StrategyState, Suit, card_id
from tenace.layer3_rules.tracker import collapse_equivalent_actions
from tenace.models.clients import VertexGeminiClient
from tenace.server import create_app
from tenace.skills import load_bidding_skill


def test_collapse_equivalent_actions_exposes_king_from_ak_and_low_from_doubleton() -> None:
    # Holding S:AK4 and H:87 -> with preserve_signals=True, both S:A and S:K must be exposed,
    # and both H:8 and H:7 must be exposed so GIB can lead K from AK and low from xx.
    legal = [
        card_id(Suit.SPADES, 12),  # S:A
        card_id(Suit.SPADES, 11),  # S:K
        card_id(Suit.SPADES, 2),   # S:4
        card_id(Suit.HEARTS, 6),   # H:8
        card_id(Suit.HEARTS, 5),   # H:7
    ]
    opts = collapse_equivalent_actions(
        legal,
        preserve_signals=True,
        preserve_ak_lead=True,
    )
    labels = {o.label for o in opts}
    assert "S:A" in labels
    assert "S:K" in labels
    assert "H:8" in labels
    assert "H:7" in labels


def test_21gf_gib_includes_up_the_line_1c_and_1nt_2c_transfers_and_carding() -> None:
    skill = load_bidding_skill("21gf_gib")
    combined = f"{skill.summary_rules}\n{skill.detailed_rules}".lower()
    assert "up the line" in combined
    assert "1nt–(2c)" in combined or "1nt-(2c)" in combined
    assert "small doubleton" in combined
    assert "third hand" in combined and "attitude" in combined


def test_vertex_gemini_client_defaults_deterministic_temperature_and_seed() -> None:
    captured: dict[str, Any] = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            captured["model"] = model
            captured["config"] = config
            return type(
                "_Resp",
                (),
                {
                    "text": (
                        '{"phase":"auction","plan_summary":"Open 1S",'
                        '"target_or_threat":"Major fit","assumptions":[],"revision":1}'
                    )
                },
            )()

    fake_genai = type("_FakeGenai", (), {"models": _FakeModels()})()
    client = VertexGeminiClient(genai_client=fake_genai)
    assert client.temperature == 0.0
    assert client.seed == 42
    client.generate_structured("sys", "usr", StrategyState)
    assert captured["config"].temperature == 0.0
    assert captured["config"].seed == 42


def test_seat_api_exact_replay_is_100_percent_deterministic() -> None:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
    )
    client = TestClient(app)

    params = {
        "dealer": "N",
        "seat": "N",
        "vul": "None",
        "ctx": "",
        "hand": "AKQ32.KJ4.A82.73",
        "ourSystem": "21GF-GIB",
        "theirSystem": "21GF-GIB",
        "details": "true",
    }
    r1 = client.get("/seat/bid", params=params)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["telemetry"]["strategist_calls"] == 1

    # Exact replay hits response cache -> identical bid and 0 extra strategist calls
    r2 = client.get("/seat/bid", params=params)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["bid"] == d1["bid"]
    assert d2["telemetry"]["strategist_calls"] == 0


def test_seat_api_rotated_table_determinism() -> None:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
    )
    client = TestClient(app)

    # Original table: dealer=N, seat=S (rel_pos=2), vul=NS (our_vul=True, their_vul=False)
    p_orig = {
        "dealer": "N",
        "seat": "S",
        "vul": "NS",
        "ctx": "1C--",
        "hand": "K74.Q983.KJ84.52",
        "ourSystem": "21GF-GIB",
        "theirSystem": "21GF-GIB",
        "details": "true",
    }
    r1 = client.get("/seat/bid", params=p_orig)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["telemetry"]["strategist_calls"] == 1

    # Rotated 90 deg: dealer=E, seat=W (rel_pos=2), vul=EW (our_vul=True, their_vul=False)
    p_rot = {**p_orig, "dealer": "E", "seat": "W", "vul": "EW"}
    r_rot = client.get("/seat/bid", params=p_rot)
    assert r_rot.status_code == 200
    d_rot = r_rot.json()
    assert d_rot["bid"] == d1["bid"]
    assert d_rot["telemetry"]["strategist_calls"] == 0

    # Different side-relative vulnerability (same seat=S, vul=EW -> our_vul=False, their_vul=True)
    # MUST NOT collide with p_orig!
    p_diff_vul = {**p_orig, "vul": "EW"}
    r_diff = client.get("/seat/bid", params=p_diff_vul)
    assert r_diff.status_code == 200
    assert r_diff.json()["telemetry"]["strategist_calls"] == 1
