# Conductor Plan: BEN / Brill Bridge Challenge Seat Robot API Adapter

## Goal
Expose a stateless, BEN-compatible **Seat Robot API** (`GET /seat`, `GET /bid`, `GET /lead`, `GET /play`, plus `/seat/bid`, `/seat/lead`, `/seat/play`) on Tenace's FastAPI service so Tenace can enter external robot tournaments such as the **Brill Bridge Challenge** (`brillbridge.com` / `snippen.dk`) directly from Cloud Run.

## Architecture
1. **`src/tenace/seat_api.py`**: Pure, fair-play translation helpers:
   - `parse_pbn_hand(hand: str) -> list[str]` (dot or underscore separated `S.H.D.C` → 13 canonical `S:A` tokens).
   - `parse_seat_letter(seat: str) -> Seat` (`N/E/S/W` or full names).
   - `parse_vuln(vul: str | None) -> tuple[bool, bool]` (`""`, `None`, `-`, `NS`/`N-S`, `EW`/`E-W`, `All`/`Both` → `(vul_ns, vul_ew)`).
   - `dealer_vul_to_board_number(dealer: Seat, vul_ns: bool, vul_ew: bool) -> int` (exact WBF 16-board bijection).
   - `parse_ctx_to_tenace_calls(ctx: str | None) -> list[str]` (handles `--` 2-char, `-`-separated, and space-separated formats).
   - `parse_played_cards(played: str | None) -> list[str]` (`SJSQSKSA` → `["S:J", "S:Q", "S:K", "S:A"]`).
   - `map_seat_system_name(name: str | None, *, default: str | None = None) -> str | None` (maps `CCBA`, `21GF`, `21GF-GIB`, `SAYC`, `PRECISION`, `ACOL`, `POLISH_CLUB`, `BEN:WBRIDGE5-SAYC`, etc. to Tenace skill IDs; raises `SeatApiBadRequest` on unknown names).
   - `tenace_call_to_seat_bid(label: str) -> str` (`Pass` → `PASS`, `Dbl` → `X`, `Rdbl` → `XX`, `3NT` → `3N`).
   - `tenace_card_to_seat_card(label: str) -> str` (`S:A` → `SA`).
2. **`src/tenace/server.py`**: Mount `GET /seat` (capabilities JSON) and `GET /bid`, `/lead`, `/play` (plus `/seat/bid`, `/seat/lead`, `/seat/play`) delegating to the existing imperfect-information `TenaceAgent` pipeline (`own_hand`, `dummy_hand`, `action_history`, `board_number`, `bidding_system`, `opponent_bidding_system`), returning HTTP `400 {"error": ...}` on invalid requests.

## Verification (TDD)
- Write `tests/test_seat_robot_api.py` first and verify RED.
- Implement `seat_api.py` + `server.py` wiring and verify GREEN (`tests/test_seat_robot_api.py` + full `pytest -q`).
- Public-repo hygiene grep, commit, push, deploy `tenace:v0.5.1` to Cloud Run, and smoke-test live `/seat`, `/seat/bid`, `/seat/lead`, `/seat/play`.
