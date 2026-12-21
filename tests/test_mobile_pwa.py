from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

from fastapi.testclient import TestClient

from tenace.server import ModelProfile, create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "src" / "tenace" / "web"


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


def test_table_claim_dds_accepts_guaranteed_and_rejects_overclaim() -> None:
    client = TestClient(_make_mock_app())

    # Auction: Board 1 (N dealer), N bids 1NT, E/S/W pass -> play phase begins (N declares 1NT, E leads).
    history: list[str] = ["1NT", "Pass", "Pass", "Pass"]
    st = client.post(
        "/v1/table/state",
        json={"tournament_seed": 42, "board_number": 1, "action_history": history, "viewer_seat": "NORTH"},
    ).json()
    assert st["phase"] == "play"
    assert st["contract"]["declarer"] == "NORTH"

    # Play 8 full tricks (32 cards) deterministically via first legal action so 5 tricks remain.
    for _ in range(32):
        st_all = client.post(
            "/v1/table/state",
            json={
                "tournament_seed": 42,
                "board_number": 1,
                "action_history": history,
                "viewer_seat": "NORTH",
                "reveal_all": True,
            },
        ).json()
        assert st_all["phase"] == "play"
        history.append(st_all["legal_actions"][0]["label"])

    st_end = client.post(
        "/v1/table/state",
        json={"tournament_seed": 42, "board_number": 1, "action_history": history, "viewer_seat": "NORTH"},
    ).json()
    assert st_end["phase"] == "play"
    assert len(st_end["completed_tricks"]) == 8
    assert len(st_end["current_trick"]) == 0

    # 1. Read-only claim check (claimed_tricks=None) returns exact DDS max_claimable_remaining
    r_check = client.post(
        "/v1/table/claim",
        json={
            "tournament_seed": 42,
            "board_number": 1,
            "action_history": history,
            "claimer_seat": "NORTH",
            "claimed_tricks": None,
        },
    )
    assert r_check.status_code == 200
    chk = r_check.json()
    assert chk["accepted"] is False
    assert chk["remaining_tricks"] == 5
    max_rem = chk["max_claimable_remaining"]
    assert 0 <= max_rem <= 5
    assert chk["all_remaining_guaranteed"] == (max_rem == 5)
    assert chk["terminal_result"] is None

    # 2. Overclaim (> max_rem) MUST be rejected if max_rem < 5
    if max_rem < 5:
        r_over = client.post(
            "/v1/table/claim",
            json={
                "tournament_seed": 42,
                "board_number": 1,
                "action_history": history,
                "claimer_seat": "NORTH",
                "claimed_tricks": max_rem + 1,
            },
        )
        assert r_over.status_code == 200
        over = r_over.json()
        assert over["accepted"] is False
        assert over["max_claimable_remaining"] == max_rem
        assert over["terminal_result"] is None

    # 3. Exact valid claim (== max_rem) MUST be accepted and return exact terminal result + 4 hands
    r_ok = client.post(
        "/v1/table/claim",
        json={
            "tournament_seed": 42,
            "board_number": 1,
            "action_history": history,
            "claimer_seat": "NORTH",
            "claimed_tricks": max_rem,
        },
    )
    assert r_ok.status_code == 200
    ok = r_ok.json()
    assert ok["accepted"] is True
    assert ok["claimed_remaining"] == max_rem
    tr = ok["terminal_result"]
    assert tr is not None
    assert tr["ns_tricks"] == st_end["ns_tricks"] + max_rem
    assert tr["ew_tricks"] == 13 - tr["ns_tricks"]
    assert tr["ns_score"] == -tr["ew_score"]
    assert set(ok["initial_hands"].keys()) == {"NORTH", "EAST", "SOUTH", "WEST"}
    assert set(ok["remaining_hands"].keys()) == {"NORTH", "EAST", "SOUTH", "WEST"}
    assert all(len(v) == 5 for v in ok["remaining_hands"].values())


def test_table_claim_rejects_auction_and_respects_seat_api_only_and_invite() -> None:
    # Auction phase rejected with 422
    client = TestClient(_make_mock_app())
    r_auc = client.post(
        "/v1/table/claim",
        json={
            "tournament_seed": 42,
            "board_number": 1,
            "action_history": ["1NT"],
            "claimer_seat": "NORTH",
            "claimed_tricks": 13,
        },
    )
    assert r_auc.status_code == 422

    # seat_api_only blocks /v1/table/claim with 403
    brill_client = TestClient(
        create_app(
            default_profile=ModelProfile(mode="mock"),
            default_dds_worlds=2,
            default_system="21gf_gib",
            seat_api_only=True,
        )
    )
    assert (
        brill_client.post(
            "/v1/table/claim",
            json={"tournament_seed": 42, "board_number": 1, "action_history": [], "claimer_seat": "SOUTH"},
        ).status_code
        == 403
    )

    # Invite gate blocks /v1/table/claim with 401 before login
    inv_client = TestClient(_make_mock_app(web_invite_code="friends-secret"))
    assert (
        inv_client.post(
            "/v1/table/claim",
            json={"tournament_seed": 42, "board_number": 1, "action_history": [], "claimer_seat": "SOUTH"},
        ).status_code
        == 401
    )


def test_mobile_xinrui_v2_landmarks_and_anti_trope_css() -> None:
    client = TestClient(_make_mock_app())
    html = client.get("/mobile").text

    for required_id in (
        'id="rotate-modal"',
        'id="suit-zoom-sheet"',
        'id="dummy-spread-bar"',
        'id="bid-overlay"',
        'id="bid-flat-hand"',
        'id="bid-meaning-bar"',
        'id="drawer-edge-btn"',
        'id="xinrui-drawer"',
        'id="claim-modal"',
        'id="auto-claim-pill"',
        'id="sc-sparkline"',
        'id="tap-continue-banner"',
        'id="trick-contract-badge"',
    ):
        assert required_id in html, f"Missing Xinrui v2 mobile landmark: {required_id}"

    css = (WEB_DIR / "mobile.css").read_text(encoding="utf-8")
    assert "background-clip: text" not in css.lower()
    for word in ("purple", "violet", "indigo", "#7c3aed", "#8b5cf6", "#6366f1"):
        assert word not in css.lower(), f"Forbidden color token {word} in mobile.css"
    hsl_hues = [
        int(m.group(1))
        for m in re.finditer(r"hsla?\(\s*(\d{1,3})\b", css, flags=re.IGNORECASE)
    ]
    purple_hues = [h for h in hsl_hues if 250 <= h <= 320]
    assert not purple_hues, f"Forbidden purple/violet HSL hues in mobile.css: {purple_hues}"


def test_mobile_js_syntax_and_xinrui_v2_pure_helpers() -> None:
    node_bin = shutil.which("node") or "/usr/bin/node"
    mobile_js = WEB_DIR / "mobile.js"
    syntax = subprocess.run([node_bin, "--check", str(mobile_js)], capture_output=True, text=True)
    assert syntax.returncode == 0, f"mobile.js syntax error:\n{syntax.stderr}"

    script = r"""
const assert = require("node:assert/strict");
const h = require(process.argv[1]);

// 1. Declarer compass rotation mapping (North declares -> 180 deg rotation)
assert.deepEqual(h.getCompassMapping("SOUTH"), {
  bottom: "SOUTH",
  top: "NORTH",
  left: "WEST",
  right: "EAST",
});
assert.deepEqual(h.getCompassMapping("NORTH"), {
  bottom: "NORTH",
  top: "SOUTH",
  left: "EAST",
  right: "WEST",
});

// 2. Trump-leftmost alternating suit order
const sample = ["C:K", "D:Q", "H:A", "S:J", "D:5"];
const sortedD = h.sortHandCards(sample, true, "D");
assert.deepEqual(sortedD, ["D:Q", "D:5", "S:J", "H:A", "C:K"]);
const sortedH = h.sortHandCards(sample, true, "H");
assert.deepEqual(sortedH, ["H:A", "S:J", "D:Q", "D:5", "C:K"]);
const sortedNT = h.sortHandCards(sample, false, "NT");
assert.deepEqual(sortedNT, ["S:J", "H:A", "C:K", "D:Q", "D:5"]);

// 3. Legal bid level compression (hide illegal lower rows)
assert.deepEqual(
  h.visibleBidLevels([{ label: "Pass" }, { label: "2H" }, { label: "3NT" }]),
  [2, 3, 4, 5, 6, 7]
);
assert.deepEqual(
  h.visibleBidLevels([{ label: "Pass" }, { label: "1C" }]),
  [1, 2, 3, 4, 5, 6, 7]
);

// 4. Contextual CCBA bid meaning hints
const h1nt = h.getBidMeaningHint("1NT", [], "ccba");
assert.ok(h1nt.includes("15") && h1nt.includes("17"), `Unexpected 1NT hint: ${h1nt}`);
const hXfer = h.getBidMeaningHint(
  "2D",
  [{ seat: "NORTH", label: "1NT" }, { seat: "EAST", label: "Pass" }],
  "ccba"
);
assert.ok(hXfer.toLowerCase().includes("transfer") && hXfer.includes("♥"), `Unexpected 2D transfer hint: ${hXfer}`);

// 5. Cumulative IMP sparkline SVG builder
const svg = h.buildSparklineSvg(
  [
    { boardNumber: 1, vsParImp: 4 },
    { boardNumber: 2, vsParImp: -2 },
    { boardNumber: 3, vsParImp: 5 },
  ],
  8,
  "IMP"
);
assert.ok(svg.includes("<svg") && svg.includes("<polyline") && svg.includes("<circle"));
console.log(JSON.stringify({ ok: true }));
"""
    proc = subprocess.run([node_bin, "-e", script, str(mobile_js)], capture_output=True, text=True)
    assert proc.returncode == 0, f"mobile.js unit tests failed:\n{proc.stderr}"
    assert json.loads(proc.stdout.strip()) == {"ok": True}
