from __future__ import annotations

from fastapi.testclient import TestClient

from tenace.cli import ModelProfile
from tenace.seat_api import map_our_seat_system_name
from tenace.server import create_app
from tenace.skills import load_bidding_skill


def test_21gf_gib_skill_and_seat_api_routing() -> None:
    skill = load_bidding_skill("21gf_gib")
    assert skill.meta.id == "21gf_gib"
    combined = f"{skill.summary_rules}\n{skill.detailed_rules}"
    for marker in (
        "0314",
        "ROPI",
        "Cappelletti",
        "Lebensohl",
        "Minor Suit Stayman",
        "Transfer to Clubs",
        "New Minor Forcing",
        "Impossible 2S",
        "Mixed Raise",
        "King from `AK",
    ):
        assert marker.lower() in combined.lower(), f"Missing GIB rule marker: {marker}"

    # 21GF-GIB routes to dedicated 21gf_gib; 21GF keeps hill-climbed ccba
    assert map_our_seat_system_name("21GF-GIB") == "21gf_gib"
    assert map_our_seat_system_name("GIB-BBO") == "21gf_gib"
    assert map_our_seat_system_name("21GF") == "ccba"
    assert map_our_seat_system_name("CCBA") == "ccba"


def test_seat_play_reuses_cached_strategy_across_tricks_on_same_board() -> None:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
    )
    client = TestClient(app)

    # Auction: 1N - P - 3N - P - P - P (North declarer, South dummy, East leads SK)
    base_params = {
        "dealer": "N",
        "seat": "N",
        "vul": "None",
        "ctx": "1N--3N------",
        "hand": "A84.KQ3.A96.KQ82",
        "dummy": "J73.AT5.KQT5.A64",
        "ourSystem": "21GF-GIB",
        "theirSystem": "21GF-GIB",
        "details": "true",
    }

    # Trick 1: first play call runs Layer 1 strategist once
    r1 = client.get("/seat/play", params={**base_params, "played": "SK"})
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["telemetry"]["strategist_calls"] == 1
    card1 = d1["card"]

    # Trick 1 completion + Trick 2 lead back to declarer: reuses cached StrategyState (0 L1 calls!)
    # East led SK, dummy played card1, West follows S2, North plays S4 (or whatever legal)
    # Use a clean second play turn after East leads SK, dummy S3, West S2, North SA (North wins trick 1)
    r2 = client.get("/seat/play", params={**base_params, "played": "SKS3S2SA"})
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["telemetry"]["strategist_calls"] == 0, (
        f"Expected cached strategy reuse (0 L1 calls), got {d2['telemetry']}"
    )
    assert card1 != ""
