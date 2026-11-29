from __future__ import annotations

from fastapi.testclient import TestClient

from tenace.cli import ModelProfile
from tenace.server import create_app


def _secured_client(
    *,
    seat_api_token: str | None = "brill-static-secret",
    seat_api_only: bool = True,
    admin_token: str | None = "admin-secret",
) -> TestClient:
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
        admin_token=admin_token,
        seat_api_token=seat_api_token,
        seat_api_only=seat_api_only,
    )
    return TestClient(app)


def test_seat_api_cors_preflight_options_returns_204_without_token() -> None:
    client = _secured_client()
    for path in ("/seat", "/seat/", "/seat/bid", "/seat/lead", "/seat/play", "/bid", "/lead", "/play"):
        resp = client.options(path)
        assert resp.status_code == 204, f"{path}: {resp.status_code} {resp.text}"
        assert resp.headers.get("access-control-allow-origin") == "*"
        assert resp.headers.get("access-control-allow-headers") == "Authorization"
        assert resp.headers.get("access-control-allow-methods") == "GET"


def test_seat_api_bearer_token_and_cors_on_success_and_error_responses() -> None:
    client = _secured_client(seat_api_token="brill-static-secret")

    # 1. Missing token -> 401 WITH CORS header
    r_missing = client.get("/seat")
    assert r_missing.status_code == 401
    assert r_missing.headers.get("access-control-allow-origin") == "*"

    r_missing_bid = client.get(
        "/seat/bid",
        params={"dealer": "N", "seat": "N", "vul": "None", "ctx": "", "hand": "AKQ32.KJ4.A82.73"},
    )
    assert r_missing_bid.status_code == 401
    assert r_missing_bid.headers.get("access-control-allow-origin") == "*"

    # 2. Wrong token -> 403 WITH CORS header
    r_wrong = client.get("/seat", headers={"Authorization": "Bearer wrong-token"})
    assert r_wrong.status_code == 403
    assert r_wrong.headers.get("access-control-allow-origin") == "*"

    # 3. Valid Bearer token -> 200 WITH CORS header
    auth = {"Authorization": "Bearer brill-static-secret"}
    r_ok = client.get("/seat", headers=auth)
    assert r_ok.status_code == 200
    assert r_ok.headers.get("access-control-allow-origin") == "*"
    assert r_ok.json()["playsSystems"] == ["21GF", "21GF-GIB"]

    r_bid_ok = client.get(
        "/seat/bid",
        headers=auth,
        params={
            "dealer": "N",
            "seat": "N",
            "vul": "None",
            "ctx": "",
            "hand": "AKQ32.KJ4.A82.73",
            "ourSystem": "21GF-GIB",
        },
    )
    assert r_bid_ok.status_code == 200
    assert r_bid_ok.headers.get("access-control-allow-origin") == "*"
    assert "bid" in r_bid_ok.json()

    # 4. Valid Bearer token + client error (400) -> STILL includes CORS header
    r_bad = client.get(
        "/seat/bid",
        headers=auth,
        params={
            "dealer": "N",
            "seat": "N",
            "vul": "None",
            "ctx": "",
            "hand": "AKQ32.KJ4.A82.73",
            "ourSystem": "ACOL",
        },
    )
    assert r_bad.status_code == 400
    assert r_bad.headers.get("access-control-allow-origin") == "*"


def test_seat_api_only_mode_blocks_public_ui_and_non_seat_endpoints() -> None:
    client = _secured_client(seat_api_only=True, admin_token="admin-secret")

    assert client.get("/").status_code == 403
    assert client.post("/v1/step", json={}).status_code == 403
    assert client.post("/v1/match", json={}).status_code == 403
    assert client.get("/v1/skills").status_code == 403

    # Health and admin config remain reachable (with admin PATCH still protected)
    assert client.get("/health").status_code == 200
    assert client.get("/v1/admin/config").status_code == 200
    assert (
        client.patch("/v1/admin/config", json={"strategist_thinking_level": "LOW"}).status_code
        == 403
    )
    assert (
        client.patch(
            "/v1/admin/config",
            headers={"X-Admin-Token": "admin-secret"},
            json={"strategist_thinking_level": "LOW"},
        ).status_code
        == 200
    )
