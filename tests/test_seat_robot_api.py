from __future__ import annotations

from fastapi.testclient import TestClient

from tenace.cli import ModelProfile
from tenace.domain.types import Seat
from tenace.server import create_app


def _mock_client() -> TestClient:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
    )
    return TestClient(app)


def test_seat_api_capabilities_endpoint() -> None:
    client = _mock_client()
    resp = client.get("/seat")
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "Tenace"
    assert data["playsSystems"] == ["21GF", "21GF-GIB"]
    assert "SAYC" not in data["playsSystems"]
    assert "21GF-GIB" in data["readsSystems"]
    assert "SAYC" in data["readsSystems"]
    assert "PRECISION" in data["readsSystems"]
    assert "STANDARD" in data["cardings"]
    assert data["defaults"]["ourSystem"] == "21GF"
    assert data["defaults"]["theirSystem"] == "21GF-GIB"

    # Unsupported ourSystem (e.g., ACOL) is rejected with 400 while 21GF/21GF-GIB succeed
    r_ok = client.get(
        "/seat/bid",
        params={
            "hand": "AK97543.K.T3.AK7",
            "seat": "S",
            "dealer": "N",
            "vul": "None",
            "ctx": "----",
            "ourSystem": "21GF-GIB",
            "theirSystem": "PRECISION",
        },
    )
    assert r_ok.status_code == 200
    r_bad = client.get(
        "/seat/bid",
        params={
            "hand": "AK97543.K.T3.AK7",
            "seat": "S",
            "dealer": "N",
            "vul": "None",
            "ctx": "----",
            "ourSystem": "ACOL",
        },
    )
    assert r_bad.status_code == 400


def test_seat_api_parsers_and_board_bijection() -> None:
    from tenace.seat_api import (
        dealer_vul_to_board_number,
        parse_ctx_to_tenace_calls,
        parse_pbn_hand,
        parse_played_cards,
        parse_vuln,
        tenace_call_to_seat_bid,
        tenace_card_to_seat_card,
    )

    cards = parse_pbn_hand("AK97543.K.T3.AK7")
    assert len(cards) == 13
    assert cards[0] == "S:A" and "H:K" in cards and "D:T" in cards and "C:7" in cards
    assert parse_pbn_hand("AK97543_K_T3_AK7") == cards

    # All 3 ctx formats
    assert parse_ctx_to_tenace_calls("--1N--3N------") == [
        "Pass", "1NT", "Pass", "3NT", "Pass", "Pass", "Pass"
    ]
    assert parse_ctx_to_tenace_calls("P-1S-Db-Rd-2N-P-P-P") == [
        "Pass", "1S", "Dbl", "Rdbl", "2NT", "Pass", "Pass", "Pass"
    ]
    assert parse_ctx_to_tenace_calls("") == []

    assert parse_played_cards("DQD2D4") == ["D:Q", "D:2", "D:4"]
    assert parse_vuln("") == (False, False)
    assert parse_vuln("NS") == (True, False)
    assert parse_vuln("E-W") == (False, True)
    assert parse_vuln("All") == (True, True)

    # All 16 (dealer, vul_ns, vul_ew) combinations map uniquely to 1..16
    seen = set()
    for d in Seat:
        for vns in (False, True):
            for vew in (False, True):
                bn = dealer_vul_to_board_number(d, vns, vew)
                assert 1 <= bn <= 16
                seen.add(bn)
    assert len(seen) == 16

    assert tenace_call_to_seat_bid("Pass") == "PASS"
    assert tenace_call_to_seat_bid("Dbl") == "X"
    assert tenace_call_to_seat_bid("Rdbl") == "XX"
    assert tenace_call_to_seat_bid("3NT") == "3N"
    assert tenace_card_to_seat_card("C:A") == "CA"


def test_seat_api_bid_lead_and_play_endpoints() -> None:
    client = _mock_client()

    # 1. /bid (both top-level and /seat/bid)
    r_bid = client.get(
        "/bid",
        params={
            "hand": "AK97543.K.T3.AK7",
            "seat": "S",
            "dealer": "N",
            "vul": "None",
            "ctx": "----",
            "ourSystem": "CCBA",
            "theirSystem": "21GF-GIB",
        },
    )
    assert r_bid.status_code == 200, r_bid.text
    d_bid = r_bid.json()
    assert "bid" in d_bid and isinstance(d_bid["bid"], str)
    assert d_bid["who"] == "Tenace"

    r_bid2 = client.get(
        "/seat/bid",
        params={
            "hand": "AK97543.K.T3.AK7",
            "seat": "S",
            "dealer": "N",
            "vul": "",
            "ctx": "P-P",
        },
    )
    assert r_bid2.status_code == 200

    # 2. /lead (North opens 1N, South bids 3N -> East is on opening lead!)
    r_lead = client.get(
        "/lead",
        params={
            "hand": "KJ53.KJ7.AT92.K5",
            "seat": "E",
            "dealer": "N",
            "vul": "NS",
            "ctx": "1N--3N------",
        },
    )
    assert r_lead.status_code == 200, r_lead.text
    d_lead = r_lead.json()
    assert "card" in d_lead and len(d_lead["card"]) == 2
    assert d_lead["who"] == "Tenace"

    # 3. /play (South opens 1S, North raises 4S, West leads DQ, dummy N plays D2, East plays D4 -> South to play!)
    r_play = client.get(
        "/play",
        params={
            "hand": "AK97543.K.T3.AK7",
            "dummy": "QJ8.A95.K652.T42",
            "seat": "S",
            "dealer": "S",
            "vul": "All",
            "ctx": "1S--4S------",
            "played": "DQD2D4",
        },
    )
    assert r_play.status_code == 200, r_play.text
    d_play = r_play.json()
    assert d_play["card"] in ("DT", "D3")
    assert d_play["who"] == "Tenace"

    # 4. /play passed-out board returns boardOver=True
    r_over = client.get(
        "/seat/play",
        params={
            "hand": "AK97543.K.T3.AK7",
            "seat": "S",
            "dealer": "N",
            "vul": "None",
            "ctx": "--------",
            "played": "",
        },
    )
    assert r_over.status_code == 200
    assert r_over.json().get("boardOver") is True

    # 5. Unknown system name returns 400 with error field
    r_bad = client.get(
        "/bid",
        params={
            "hand": "AK97543.K.T3.AK7",
            "seat": "S",
            "dealer": "N",
            "vul": "None",
            "ctx": "----",
            "ourSystem": "UNKNOWN_SYSTEM_XYZ",
        },
    )
    assert r_bad.status_code == 400
    assert "error" in r_bad.json()


def test_seat_api_brill_card_name_aliases_and_graceful_opponent_fallback() -> None:
    from tenace.seat_api import map_our_seat_system_name, map_seat_system_name

    assert map_our_seat_system_name("GIB-BBO") == "21gf_gib"
    assert map_seat_system_name("GIB-BBO") == "21gf_gib"
    assert map_seat_system_name("Brill") == "21gf_gib"
    assert map_seat_system_name("BRILL:OWN") == "21gf_gib"
    assert map_seat_system_name("WBridge5-21GF") == "21gf"
    assert map_seat_system_name("BEN-21GF") == "21gf"
    assert map_seat_system_name("WBridge5-SAYC") == "sayc"
    assert map_seat_system_name("WBRIDGE5:OWN") == "sayc"
    assert map_seat_system_name("Jack-Acol") == "acol"
    assert map_seat_system_name("Shark-Precision") == "precision"
    assert map_seat_system_name("PolishClub") == "polish_club"
    # Future unknown opponent card name falls back gracefully instead of 400 forfeit
    assert map_seat_system_name("Meadowlark", default=None) is None
