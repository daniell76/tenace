# Conductor Plan: Xinrui-Inspired UI v2 for Mobile PWA & Desktop (`v0.7.15`)

## Goal
Bring 6 high-impact ergonomic and visual design patterns observed directly from Xinrui Bridge's Android client to **both** Tenace's `/mobile` PWA (`mobile.html`, `mobile.css`, `mobile.js`, `sw.js`) and Desktop Interactive Table (`/`, `index.html`, `styles.css`, `app.js`), backed by a double-dummy verified Claim endpoint (`POST /v1/table/claim`).

## Scope & Architecture

### 1. Backend: Verified Double-Dummy Claim Endpoint (`src/tenace/server.py`)
- Add `TableClaimRequest`, `TableClaimResponse`, and `compute_table_claim(req)` using Tenace's existing native C++ Bo Haglund DDS library (`_get_dds_lib()` + `SolveBoard` + `score_bridge_contract` in `src/tenace/layer3_rules/dds_evaluator.py`).
- Route: `POST /v1/table/claim`
  - Gated by `seat_api_only` (`403`) and `TENACE_WEB_INVITE_CODE` (`401` when unauthenticated), matching `/v1/table/par`.
  - Rejects non-play or terminal states with `400`.
  - Computes `remaining_tricks = 13 - completed_tricks` and exact `max_claimable_remaining` tricks guaranteed double-dummy for `claimer_seat`'s partnership from the exact current position (supporting both trick-start and mid-trick positions).
  - When `claimed_tricks is None`: read-only check returning `max_claimable_remaining`, `remaining_tricks`, and `all_remaining_guaranteed` (used to surface a 1-tap "Claim All N?" chip in endgame).
  - When `claimed_tricks` is provided (`0..remaining_tricks`):
    - If `claimed_tricks <= max_claimable_remaining`: `accepted=True`, returns exact `TerminalResultView` (`ns_score`, `ew_score`, `contract`, `ns_tricks`, `ew_tricks`), `initial_hands`, and `remaining_hands` for all 4 seats.
    - Otherwise: `accepted=False` with a clear defense-counterexample message (`Defense can take at least K trick(s); max valid claim is M`).
- Export a clean helper `solve_exact_remaining_tricks(world, claimer_seat)` in `src/tenace/layer3_rules/dds_evaluator.py` so `server.py` does not duplicate ctypes DDS setup.

### 2. Mobile PWA Xinrui v2 (`/mobile`: `mobile.html`, `mobile.css`, `mobile.js`, `sw.js`)
Preserve existing test invariants (`#west-dummy-col` inside `#west-seat-box` before `#center-stage`, `#east-dummy-col` inside `#east-seat-box`, no `#side-dummy-strip`, zero purple/violet hues, Vanilla CSS/JS).

1. **Declarer Rotation (`北家做庄`):**
   - Setting `declareForNorth` (default `true`): when North wins the auction, display Xinrui-style rotation modal (`North Declares — Rotating Table`, 180° compass visual, contract badge, `Continue` button), switch `viewer_seat` to `"NORTH"`, map Bottom→North (Declarer), Top→South (Dummy), Left→East, Right→West, rotate trick slots 180°, and allow human to play both North and South hands. Reset `viewer_seat` to `"SOUTH"` on next board.
2. **Suit-First Zoom Picker & 4-Column Stacked Top Dummy:**
   - **Top Dummy:** Render as up to 4 clean vertical suit columns (trump suit leftmost, alternating colors), stacked with crisp top indices and full-face bottom card. On dummy's turn (when `suitZoomPicker` is ON, default `true`), tapping a legal suit column spreads only that suit into large horizontal cards (`76×108px`) for zero-mis-tap 1-tap play (tap felt to cancel).
   - **Bottom Hand:** Graceful arched bridge fan sorted with trump suit leftmost & alternating suit colors. With `suitZoomPicker` ON, tapping a legal suit opens a large 4-column upright card grid for just that suit (`78×110px` cards; tap card to play, tap felt to dismiss; single-card legal suit plays/confirms cleanly). Toggleable back to direct 2-tap overlapping fan in Settings.
3. **Full-Height Big Bidding Overlay + Flat 13-Card Strip + CCBA Bid Hints:**
   - During South's turn to bid, present a spacious Xinrui bidding overlay that hides lower illegal levels so remaining bid buttons are large, color-coded in championship soft tints (warm ivory/gold NT, silver-slate ♠, soft rose ♥, soft sky/blue ♦, soft sage ♣ — zero purple), with large emerald `Pass`, crimson `X`, cobalt `XX` bar, contextual CCBA bid-meaning hint on 1st tap before 2nd-tap confirm, a **flat upright 13-card hand strip** pinned along the bottom with HCP & shape, and a `Peek Table` toggle.
4. **Unified Lower-Right `«` Slide-Out Drawer:**
   - Streamline top HUD to Board, Vul, Contract/Tricks, and Scorecard.
   - Add a thumb-reachable lower-right `«` edge tab that slides out a unified drawer containing: (a) Full 4-column color-coded Auction Table, (b) Frozen 4-compass Last Trick preview, and (c) 2×2 action tiles: **Claim**, **CCBA Guide** (loaded from `/v1/skills/{system}`), **Scorecard**, and **Settings**.
5. **Verified DD Claim UI (`摊牌`):**
   - Trigger from `«` drawer **Claim** tile OR automatic floating `"Claim All N Tricks?"` pill when human is declarer with `remaining_tricks <= 6` and DDS confirms `all_remaining_guaranteed`.
   - Claim sheet shows stepper/buttons for `0..remaining_tricks`, calls `POST /v1/table/claim`, shows rejection feedback if invalid, or transitions cleanly through end-of-board reveal into Board Result + DD Par.
6. **Table Visual Ergonomics & Scorecard SVG Sparkline:**
   - Contract badge anchored to declarer's edge of the trick square; animated directional turn pointer (`☞`) beside the active compass label; tactile terracotta/brass opponent card-back stacks on Left/Right edges (hidden when that side is Dummy); brief end-of-board `"Tap anywhere to continue"` remaining-cards reveal before Board Result.
   - Scorecard upgraded with 3 hero KPI tiles (`Total IMP` / `Avg MP%`, `vs Par`, `Boards X/N`), **SVG cumulative IMP/MP% sparkline chart**, color-coded contract badges (`4♦`, `NP`), and tap-any-completed-row to reopen that board's 4-hand & DD review.
- Bump `sw.js` cache name and static query versions to `v0.7.15`.

### 3. Desktop Interactive Table Xinrui v2 (`/`: `index.html`, `styles.css`, `app.js`)
Preserve every invariant in `tests/test_web_ui.py` (all `REQUIRED_ELEMENT_IDS`, exact HSL tokens, `@media (max-width: 860px)` placement, zero purple/violet hues, zero extra DOM globals assumptions, and 100% backward compatibility of exported helper assertions).

1. **Declarer Rotation (`#declare-north-toggle`):**
   - Toggle in control ribbon (default ON in human modes, disabled in spectator): when North wins the auction, set active `viewerSeat = "NORTH"`, show a crisp brass rotation notice banner on the felt, visually rotate the compass grid 180° (Bottom `#seat-south` shows North Declarer, Top `#seat-north` shows South Dummy, Left `#seat-west` shows East, Right `#seat-east` shows West, Trick cross rotated 180°), and let human declare North + Dummy South cleanly.
   - Update `isHumanDecisionTurn(tableMode, tableState)` to compare `tableState.current_player === (tableState.viewer_seat || "SOUTH")` (preserving the existing 2-arg test where `viewer_seat` is omitted!) and `computeUndoTargetLength` to recognize `entry.isHuman || entry.actorPlayer === "SOUTH"`.
2. **Trump-Leftmost Alternating Sorting & Suit-Clustered Dummy:**
   - Automatically sort hands with trump suit leftmost & alternating colors during play (`S-H-C-D` in NT/auction) and add subtle visual suit gaps in Dummy's hand.
3. **Enhanced WBF Bidding Box:**
   - Soft championship suit-tinted bid buttons (zero purple), live contextual CCBA/SAYC bid-meaning hint strip on hover/focus/select, compact graying/hiding of unavailable lower rows when auction climbs, plus optional `2-Tap Confirm` toggle (`#two-tap-toggle`, default OFF on desktop to keep 1-click speed and existing tests intact).
4. **Quick Slide-Out / Inline Action Polish:**
   - Add a compact **Last Trick** toggle + **Claim Tricks** button (`#claim-btn`) + **Session Scorecard** button (`#session-scorecard-btn`) directly in the play controls.
5. **Verified Double-Dummy Claim (`#claim-btn` + `#claim-modal`):**
   - Inline claim popover/bar allowing declarer to claim `0..remaining_tricks` via `POST /v1/table/claim`, with auto-hint when all remaining tricks are guaranteed in endgame (`remaining_tricks <= 6`).
6. **Table Visual Cues & Session Scorecard with SVG IMP Sparkline:**
   - Declarer-edge contract badge on trick arena, directional turn pointer (`☞`) on active seat header, automatic `/v1/table/par` fetch upon board completion (showing `DD Par` + `vs Par IMP` right in the terminal banner), and a **Session Scorecard** drawer/panel with cumulative SVG IMP sparkline across completed boards.

## TDD & Verification Plan
1. **Red → Green Backend Tests (`tests/test_mobile_pwa.py`):**
   - `test_table_claim_dds_accepts_guaranteed_and_rejects_overclaim`: play to mid-game/endgame on a seeded deal, verify `claimed_tricks=None` returns exact `max_claimable_remaining`, claiming `max_claimable_remaining + 1` returns `accepted=False`, claiming `max_claimable_remaining` returns `accepted=True` with exact `terminal_result`, `initial_hands`, and `remaining_hands`.
   - `test_table_claim_gated_by_seat_api_only_and_invite_code`: 403 in `seat_api_only`, 401 before invite unlock, 200 after invite unlock.
2. **Red → Green Frontend Structure & JS Unit Tests (`tests/test_mobile_pwa.py` & `tests/test_web_ui.py`):**
   - Assert new Mobile Xinrui v2 DOM landmarks (`#rotate-modal`, `#xinrui-drawer`, `#drawer-edge-btn`, `#bid-overlay`, `#claim-modal`, `#sc-sparkline`, `#suit-zoom-sheet`, `#dummy-spread-bar`), zero purple hues in `mobile.css`, and `node --check` + Node pure helper tests for `mobile.js` (compass rotation mapping, trump-leftmost sorting, CCBA bid hints, SVG sparkline generation, claim state).
   - Assert new Desktop Xinrui v2 landmarks (`#declare-north-toggle`, `#claim-btn`, `#session-scorecard-btn`) and Node unit tests for `app.js` (rotated `isHumanDecisionTurn` when `viewer_seat="NORTH"`, trump-leftmost sorting, CCBA/SAYC bid hint lookup, SVG sparkline builder, claim flow).
3. **Full Verification Before Completion:**
   - `pytest -q` (entire suite, 0 failures)
   - `node --check src/tenace/web/mobile.js && node --check src/tenace/web/app.js`
   - Public-repo hygiene check (no local paths, internal IDs, or purple CSS hues)
   - Visual check via headless browser / live local FastAPI server if available.
