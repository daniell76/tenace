from __future__ import annotations

from fastapi.testclient import TestClient

from tenace.server import ModelProfile, create_app


def _make_mock_app(*, web_invite_code: str | None = None):
    return create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
        web_invite_code=web_invite_code,
    )


def test_mobile_pwa_routes_and_assets_served() -> None:
    client = TestClient(_make_mock_app())

    r_mob = client.get("/mobile")
    assert r_mob.status_code == 200
    assert "text/html" in r_mob.headers["content-type"]
    assert "apple-mobile-web-app-capable" in r_mob.text
    assert "manifest.webmanifest" in r_mob.text

    r_man = client.get("/manifest.webmanifest")
    assert r_man.status_code == 200
    man = r_man.json()
    assert man["display"] == "standalone"
    assert man["start_url"] == "/mobile"
    assert len(man["icons"]) >= 1

    r_sw = client.get("/sw.js")
    assert r_sw.status_code == 200
    assert "javascript" in r_sw.headers["content-type"]

    r_icon = client.get("/static/icons/tenace-icon.svg")
    assert r_icon.status_code == 200
    assert "image/svg+xml" in r_icon.headers["content-type"]

    for png_path in (
        "/static/icons/tenace-icon-180.png",
        "/static/icons/tenace-icon-512.png",
    ):
        r_png = client.get(png_path)
        assert r_png.status_code == 200
        assert "image/png" in r_png.headers["content-type"]


def test_table_par_endpoint_returns_exact_dd_par_and_imp_helper() -> None:
    client = TestClient(_make_mock_app())
    r = client.post("/v1/table/par", json={"tournament_seed": 42, "board_number": 1})
    assert r.status_code == 200
    data = r.json()
    assert data["tournament_seed"] == 42
    assert data["board_number"] == 1
    assert isinstance(data["par_ns_score"], int)
    assert isinstance(data["par_contract"], str) and len(data["par_contract"]) >= 2
    assert isinstance(data["dd_tricks"], dict)
    assert set(data["dd_tricks"].keys()) == {"NORTH", "EAST", "SOUTH", "WEST"}
    for seat_map in data["dd_tricks"].values():
        assert set(seat_map.keys()) == {"C", "D", "H", "S", "NT"}
        assert all(isinstance(v, int) and 0 <= v <= 13 for v in seat_map.values())

    # Second call hits LRU cache and returns identical payload
    r2 = client.post("/v1/table/par", json={"tournament_seed": 42, "board_number": 1})
    assert r2.status_code == 200
    assert r2.json() == data


def test_web_invite_code_gates_api_until_authenticated_cookie_set() -> None:
    client = TestClient(_make_mock_app(web_invite_code="bridge-friends-2026"))

    # Mobile shell, manifest, sw, and health remain accessible so unlock screen can render
    assert client.get("/mobile").status_code == 200
    assert client.get("/manifest.webmanifest").status_code == 200
    assert client.get("/health").status_code == 200

    # Auth status shows invite required, not yet authenticated
    r_stat = client.get("/v1/auth/status")
    assert r_stat.status_code == 200
    assert r_stat.json() == {"invite_required": True, "authenticated": False}

    # Protected endpoints return 401 before unlock
    r_blocked = client.post(
        "/v1/table/state",
        json={"tournament_seed": 42, "board_number": 1, "action_history": []},
    )
    assert r_blocked.status_code == 401

    # Wrong passcode returns 403
    r_bad = client.post("/v1/auth/invite", json={"code": "wrong-code"})
    assert r_bad.status_code == 403

    # Correct passcode sets HttpOnly cookie and unlocks protected endpoints
    r_ok = client.post("/v1/auth/invite", json={"code": "bridge-friends-2026"})
    assert r_ok.status_code == 200
    assert r_ok.json() == {"authenticated": True}
    assert "tenace_invite" in r_ok.cookies

    r_stat2 = client.get("/v1/auth/status")
    assert r_stat2.json() == {"invite_required": True, "authenticated": True}

    r_allowed = client.post(
        "/v1/table/state",
        json={"tournament_seed": 42, "board_number": 1, "action_history": []},
    )
    assert r_allowed.status_code == 200


def test_web_invite_code_unset_stays_open() -> None:
    client = TestClient(_make_mock_app(web_invite_code=None))
    assert client.get("/v1/auth/status").json() == {
        "invite_required": False,
        "authenticated": True,
    }
    r = client.post(
        "/v1/table/state",
        json={"tournament_seed": 42, "board_number": 1, "action_history": []},
    )
    assert r.status_code == 200


def test_seat_api_only_mode_still_blocks_mobile_and_invite_keeps_seat_api_working() -> None:
    # 1. seat_api_only=True (tenace-brill) keeps /mobile and /v1/table/par locked down
    brill_app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="21gf_gib",
        seat_api_only=True,
        web_invite_code=None,
    )
    brill_client = TestClient(brill_app)
    assert brill_client.get("/mobile").status_code == 403
    assert brill_client.post(
        "/v1/table/par", json={"tournament_seed": 42, "board_number": 1}
    ).status_code == 403
    assert brill_client.get("/seat").status_code == 200

    # 2. web_invite_code does not block /seat capabilities endpoint
    play_client = TestClient(_make_mock_app(web_invite_code="friends-only"))
    assert play_client.get("/seat").status_code == 200
    assert play_client.post(
        "/v1/table/par", json={"tournament_seed": 42, "board_number": 1}
    ).status_code == 401


def test_mobile_html_renders_east_west_dummy_in_compass_side_boxes() -> None:
    client = TestClient(_make_mock_app())
    r = client.get("/mobile")
    assert r.status_code == 200
    html = r.text
    assert 'id="west-dummy-col"' in html
    assert 'id="east-dummy-col"' in html
    assert 'id="side-dummy-strip"' not in html
    # Confirm west-dummy-col is inside west-seat-box and east-dummy-col is inside east-seat-box
    assert html.index('id="west-seat-box"') < html.index('id="west-dummy-col"') < html.index('id="center-stage"')
    assert html.index('id="east-seat-box"') < html.index('id="east-dummy-col"')
