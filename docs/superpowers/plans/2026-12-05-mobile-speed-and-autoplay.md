# Conductor Plan: Fast Mobile Bidding (`fast_auction`) & Singleton Auto-Play (`v0.7.1`)

## Problem & Root-Cause Evidence
Live latency profiling on `tenace-play` revealed why a bidding round took 20–45 seconds:
1. **`gemini-4-neon @ LOW`** took **15–26s** (with 107s spikes) per L1 call (`500–1600` thought tokens + `380` output tokens). Switching `tenace-play` to **`gemini-4-hydrogen @ LOW`** cuts L1 latency by 2.5–4× and cost by 6× with matching CCBA decisions (`2D` inverted minor, `S:3` lead).
2. **Verbose Auction `StrategyState` output (`~313` tokens):** During auction, L1 was serializing full `seat_constraints` and `assumptions` even though Layer-3 DDS does not run during auction.
3. **Redundant Layer-2 (`gemini-decision-exp`) call during auction (`+2.5s–5.8s` per bid):** Even when L1 just ran and output an unambiguous legal CCBA bid, Layer-2 still scored all 35–38 legal calls.
4. **Flat-bust Passes (`0–5 HCP`, `<=4` longest suit, no partner bid)** were still making full L1+L2 calls (`5–8s`) for a 100% deterministic `Pass`.
5. **UX friction in card play:** When South (or Dummy North under South's control) had only 1 legal card (`legal_actions.length === 1`), the user still had to tap twice manually.

## Design (Opt-in `fast_auction`, Zero Impact on `tenace-brill`)
1. **Backend (`src/tenace/layer1_strategist/strategist.py`, `src/tenace/agent.py`, `src/tenace/server.py`):**
   - Add `fast_auction: bool = False` to `StrategistEngine`, `TenaceAgent`, and `create_app(...)` (defaulting to env var `TENACE_FAST_AUCTION`, `false` by default).
   - When `fast_auction=True` and `facts.phase == "auction"`:
     - **0-LLM Flat-Bust Pass Fast-Path:** If `PASS_ACTION` is legal, `own_hcp <= 5`, longest suit `<= 4`, and partner has made no non-Pass call yet → return `PASS_ACTION` immediately (`forced_moves += 1`, 0 LLM calls). Never fires if partner opened/bid (preserves `2C–2D` waiting, major raises, transfers, etc.).
     - **Compact Auction L1 Prompt:** Instruct L1 to set `seat_constraints: {}` and `assumptions: []` and keep `plan_summary` to <=15 words starting with the exact call (~50–70 output tokens instead of 313).
     - **Direct L1 Unambiguous Call Execution:** If `strategy_updated_this_turn` and `extract_recommended_auction_action(...)` extracts a single unambiguous legal bid, return it directly without calling L2. Fall back cleanly to L2 if L1 hedges (`"or"`) or fails to specify a single legal bid.
2. **Mobile PWA (`src/tenace/web/mobile.js`, `src/tenace/web/mobile.html`):**
   - Add `autoPlaySingleton` preference (default `true`, persisted in `localStorage`, toggleable in Table Settings).
   - When `phase === "play"`, `current_player === "SOUTH"`, and `legal_actions.length === 1`, pause `260ms` (showing `"Auto-playing singleton…"` with clean cancellation via `activeRunToken`) and commit the sole legal card automatically (works for both South and Dummy North).
3. **TDD & Deployment:**
   - Add `tests/test_fast_auction.py` covering flat-bust Pass fast-path, partner-bid safety (no fast-path after partner opens `2C`/`1S`), unambiguous L1 L2-skip, hedged L1 L2-fallback, compact auction prompt, and `fast_auction=False` default preservation.
   - Update `tenace-play` Cloud Run service to `tenace:v0.7.1` with `TENACE_STRATEGIST_MODEL=gemini-4-hydrogen` and `TENACE_FAST_AUCTION=true`, leaving `tenace-brill` untouched.
   - Live-benchmark before/after auction latency on `tenace-play`.
