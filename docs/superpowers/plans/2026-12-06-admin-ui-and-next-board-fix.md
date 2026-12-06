# Conductor Plan: Live `/admin` Model Panel, `Next Board` UX Fix & Bare-Bid Parser (`v0.7.2`)

## Goals
1. **Fix `Next Board` UX trap on `/mobile`:** When a user closes the post-board result modal (`✕` or backdrop tap), render a persistent on-table `#terminal-action-bar` above South's hand with **`Board Result`** (re-open summary) and **`Next Board (BX/N) →`** (or **`Final Scorecard`**), plus a contextual **`Next Board →`** button in the Scorecard modal.
2. **Build Mobile-Friendly `/admin` Interface:** Expose `GET /admin` (`src/tenace/web/admin.html`) wired to the existing `TENACE_ADMIN_TOKEN`-protected `GET`/`PATCH /v1/admin/config` endpoints so the host can hot-swap Strategist model, Thinking Level (`LOW`/`MEDIUM`/`HIGH`), Evaluator model, `DDS Worlds`, Bidding System, and `Fast Auction` live (including 1-tap presets and live token/cost telemetry from `/health`), without exposing admin controls in the friends' `/mobile` UI.
3. **Support bare leading contract bids in `extract_recommended_auction_action`:** Allow `"1S opening..."` / `"2H establishing..."` (not just `"Bid 1S..."`) so `gemini-3.8-flash` never falls back unnecessarily to Layer-2 during `fast_auction`.
4. **Update `tenace-play` default to `gemini-3.8-flash @ MEDIUM` (`~3.9s`, ~310 thinking tokens)** while keeping `tenace-brill` 100% untouched.

## TDD Verification
- `tests/test_admin_ui.py`:
  - `GET /admin` returns 200 HTML when `seat_api_only=False` (even when `web_invite_code` is set) and 403 when `seat_api_only=True`.
  - `GET /v1/admin/config` exposes `fast_auction`, and `PATCH /v1/admin/config` hot-toggles `fast_auction`, `strategist_model`, and `strategist_thinking_level` (with `403` enforcement when `admin_token` is set).
  - `extract_recommended_auction_action` parses bare leading bids (`"1S opening..."`, `"2NT showing..."`) while still rejecting `"1S or 1NT..."` hedging.
  - `/mobile` HTML includes `#terminal-action-bar`, `#term-reopen-result-btn`, and `#term-next-board-btn`.
