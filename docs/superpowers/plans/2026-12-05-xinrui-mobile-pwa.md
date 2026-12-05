# Conductor Plan: Xinrui-Style Mobile Bridge PWA & Solo Match Client (`v0.7.0`)

## Goal
Build an installable iPhone + Android Progressive Web App (`/mobile`) modeled on Xinrui's touch-first Bridge table experience so 4–5 friends can solo-play 8, 12, or 16-board IMP or MP matches against Tenace (`CCBA` default, future-ready bidding-system selector) on a dedicated `tenace-play` Cloud Run service without touching `tenace-brill`.

## Architecture & Scope

### 1. Backend Enhancements (`src/tenace/server.py`)
- **PWA Routes:**
  - `GET /mobile` → serves `src/tenace/web/mobile.html` (no-cache).
  - `GET /manifest.webmanifest` → serves `src/tenace/web/manifest.webmanifest` (`application/manifest+json`).
  - `GET /sw.js` → serves `src/tenace/web/sw.js` (`application/javascript`, `Service-Worker-Allowed: /`).
- **Fast Double-Dummy Par Scoring (`POST /v1/table/par`):**
  - Accepts `tournament_seed`, `board_number` and computes exact NS double-dummy Par score via OpenSpiel's built-in Bo Haglund C++ DDS (`score_for_contracts`) so every completed board immediately displays `vs Par IMP` and estimated `MP%` (in addition to raw `NS Score` and shareable Match Code comparison across friends!).
- **Lightweight Friend Invite Gate (`TENACE_WEB_INVITE_CODE`):**
  - Optional env var (unset by default so existing tests & local dev stay zero-friction).
  - When configured:
    - `POST /v1/auth/invite` verifies the passcode via `hmac.compare_digest` and sets a 30-day `HttpOnly; SameSite=Lax` HMAC-signed cookie (`tenace_invite`).
    - `GET /v1/auth/status` returns `{"invite_required": bool, "authenticated": bool}`.
    - Protected web/API endpoints (`/v1/table/*`, `/v1/step`, `/v1/match`, `/v1/skills*`) require the valid cookie when `TENACE_WEB_INVITE_CODE` is set (returning `401`), while `/mobile`, `/manifest.webmanifest`, `/sw.js`, `/static/*`, `/health`, `/healthz`, `/v1/auth/*`, and `/seat/*` remain accessible so the PWA loads its clean passcode unlock screen.

### 2. Xinrui-Style Mobile PWA (`src/tenace/web/`)
- **Files:** `mobile.html`, `mobile.css`, `mobile.js`, `manifest.webmanifest`, `sw.js`, `icons/tenace-icon.svg`.
- **Visual & Touch Design (following `web-app-development` skill):**
  - Championship emerald felt table with subtle radial depth, warm ivory cards with crisp 4-color suit palette (toggleable to 2-color), iOS safe-area insets (`viewport-fit=cover`), `100dvh` zero-scroll portrait layout.
  - **Match Lobby / Setup Sheet:** Choose **Boards (`8` | `12` | `16`)**, **Scoring (`IMP` | `MP`)**, **Bidding System** (`CCBA` active; future systems visible/disabled or toggleable when ready), and **Match Code** (auto-generated or paste a friend's 6-digit code to play identical boards!). Auto-saves match progress in `localStorage` so switching apps on iPhone never loses a match.
  - **Xinrui 2-Tap Interaction:**
    - **Big Cards:** Overlapping bottom fan for South (and top rack for Dummy North when South declares); **1st tap** raises & enlarges the card (`translateY(-22px)` + golden ring + floating confirmation chip); **2nd tap** plays it! Illegal cards dimmed & unclickable.
    - **Bidding Pad:** Compact 5×7 (`♣ ♦ ♥ ♠ NT`) + `Pass / X / XX` slide-up grid; **1st tap** pops up & highlights the bid chip with quick confirmation badge; **2nd tap** commits the call!
    - **Live Board HUD & Drawers:** Board `X/N`, Vul diamond, Contract, Tricks `NS:EW`, Last Trick peek, Full Auction sheet, AI Reasoning/Plan drawer (post-board or partner insight), Board Summary modal (`NS Score`, `vs Par IMP/MP%`, running total), and Final Match Scorecard with 1-tap **"Copy Summary for WeChat"**!

### 3. Testing & Deployment (Strict TDD)
- `tests/test_mobile_pwa.py`: Test `/mobile`, `/manifest.webmanifest`, `/sw.js`, `/v1/table/par`, and `TENACE_WEB_INVITE_CODE` auth gating (401 before login, 200 after valid `POST /v1/auth/invite`, 403 on bad code, open when unset).
- Run full `pytest -q`, public-repo hygiene audit, commit & push `v0.7.0`.
- Build `tenace:v0.7.0` and deploy a dedicated **`tenace-play`** Cloud Run service (`TENACE_SEAT_API_ONLY=false`, `TENACE_BIDDING_SYSTEM=ccba`, `TENACE_WEB_INVITE_CODE` from Secret Manager, `max-instances=2`, scale-to-zero), keeping `tenace-brill` untouched!
