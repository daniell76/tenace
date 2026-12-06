from __future__ import annotations

from fastapi.testclient import TestClient

from tenace.agent import extract_recommended_auction_action
from tenace.domain.types import CandidateOption, PASS_ACTION, action_label
from tenace.server import ModelProfile, create_app


def test_admin_page_routes_and_isolation() -> None:
    # Play app with invite code: /admin stays reachable (uses its own admin token)
    play_app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=4,
        default_system="ccba",
        admin_token="secret-admin",
        web_invite_code="friends-code",
        fast_auction=True,
    )
    play_client = TestClient(play_app)
    r_adm = play_client.get("/admin")
    assert r_adm.status_code == 200
    assert "text/html" in r_adm.headers["content-type"]
    assert "/v1/admin/config" in r_adm.text

    # Seat-API-only app (tenace-brill): /admin stays locked down (403)
    brill_app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=4,
        default_system="21gf_gib",
        seat_api_only=True,
    )
    brill_client = TestClient(brill_app)
    assert brill_client.get("/admin").status_code == 403


def test_admin_config_toggles_fast_auction_and_model_live() -> None:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=4,
        default_system="ccba",
        admin_token="secret-admin",
        fast_auction=False,
        web_invite_code=None,
    )
    client = TestClient(app)

    r_get = client.get("/v1/admin/config")
    assert r_get.status_code == 200
    cfg = r_get.json()
    assert cfg["fast_auction"] is False

    # Missing token -> 403
    r_denied = client.patch("/v1/admin/config", json={"fast_auction": True})
    assert r_denied.status_code == 403

    # Valid token toggles fast_auction live
    r_ok = client.patch(
        "/v1/admin/config",
        headers={"X-Admin-Token": "secret-admin"},
        json={"fast_auction": True, "dds_worlds": 12},
    )
    assert r_ok.status_code == 200
    updated = r_ok.json()
    assert updated["fast_auction"] is True
    assert updated["dds_worlds"] == 12

    # Subsequent /v1/step uses updated fast_auction=True (Board 2 East flat 5 HCP -> 0 LLM calls)
    r_step = client.post(
        "/v1/step",
        json={
            "seat": "EAST",
            "board_number": 2,
            "tournament_seed": 42,
            "action_history": [],
            "bidding_system": "ccba",
            "scoring_mode": "IMP",
        },
    )
    assert r_step.status_code == 200
    assert r_step.json()["action_label"] == "Pass"
    assert r_step.json()["telemetry"]["strategist_calls"] == 0


def test_extract_recommended_auction_action_accepts_bare_leading_bid() -> None:
    cands = [
        CandidateOption(action=PASS_ACTION, label="Pass"),
        CandidateOption(action=58, label=action_label(58)),  # 1S
        CandidateOption(action=59, label=action_label(59)),  # 1NT
        CandidateOption(action=62, label=action_label(62)),  # 2H
    ]
    assert extract_recommended_auction_action("1S opening with 17 HCP.", cands) == 58
    assert extract_recommended_auction_action("2H establishing 2/1 GF.", cands) == 62
    assert extract_recommended_auction_action("Bid 1S; 17 HCP.", cands) == 58
    # Still rejects explicit hedging
    assert extract_recommended_auction_action("1S or 1NT depending on style.", cands) is None


def test_mobile_html_includes_persistent_terminal_next_board_bar() -> None:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
        web_invite_code=None,
    )
    client = TestClient(app)
    r = client.get("/mobile")
    assert r.status_code == 200
    assert 'id="terminal-action-bar"' in r.text
    assert 'id="term-reopen-result-btn"' in r.text
    assert 'id="term-next-board-btn"' in r.text
