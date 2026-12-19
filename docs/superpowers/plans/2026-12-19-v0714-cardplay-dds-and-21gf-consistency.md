# v0.7.14 Plan: Cardplay DDS Authority, Symbolic Constraints, Defense Speed & 21GF-GIB Consistency

> **For agentic workers:** Follow strict TDD (write failing regression tests first for every change, verify red, implement minimal clean fix, verify green, then run full verification before deployment).

**Goal:** Eliminate the `v0.7.9` cardplay regression (`-69.7 IMP` over 4 days; 7/8 days negative in `Declare only`), cut `Defend only` latency from `20–25s/player` to `<12s/player` (under the 15s cap), and patch the 6 verified `21GF-GIB` slam/discipline leaks ahead of Thorvald's 32-team 60-board Knockout tournament.

**Root Causes Addressed (all reproduced from Brill PBNs):**
1. **Symbolic auction inference gaps (`dds_evaluator.py`):** Missing Unusual `2NT` two-suiter (`brill_20261210 IMP B5`, `-10.09 IMP`), advancer preference falsely tagged `4+` cards over partner's 2-suiter, missing Michaels cuebids, and missing `1m–2NT` (`10–12` HCP) / `1M–2NT` (Jacoby) responder bounds (`brill_20261209 Defend B1`, `-5.50 IMP`).
2. **Low mid/late-play world count & sticky Trick-1 L1 constraints (`dds_evaluator.py`):** `score_candidates` dropped back to `16` worlds on Tricks 5–13 where C++ DDS is `<1 ms/world`, while Trick-1 `gemini-3.8-flash` `seat_constraints` stayed weighted `1.25×` through Trick 12 (`brill_20261209 MP B8`, `6.7%`).
3. **LLM overriding C++ DDS & DDS tie-order blunders (`dds_evaluator.py` + `agent.py`):**
   - Established master winner discarded first on DDS tie due to suit-ID order (`brill_20261214 Defend B5 T5`, `-7.95 IMP`, reproduced deterministically in `mock` mode).
   - 3rd-hand honor crashed into visible dummy's higher tenace (`brill_20261212 IMP B3 T5`, `-10.87 IMP`, `♣T` under dummy's `♣AK8`).
   - `gemini-decision-exp` overriding small-to-medium DDS edges (`brill_20261214 IMP-Strongest B5 T6`, `-4.86 IMP`, `♦8` ruff-sluff over `♣T`; `brill_20261212 Declare B8`, `-12.38 IMP`).
   - `preserve_signals=True` held open through Trick 6 (`< 24` cards), blocking the 0-LLM fast path on Tricks 3–6 and pushing `Defend only` to `20–25s/player`.
4. **6 verified `21GF-GIB` partnership convention/restraint leaks (`SKILL.md`):** `-24.9 IMP` across 3 slam boards + 4 severe MP/IMP overbids.

---

### Task 1: Symbolic Auction Constraints (`src/tenace/layer3_rules/dds_evaluator.py`)
- **Tests (`tests/test_v0714_consistency.py`):**
  1. Unusual `2NT` (`1C–P–1H–2NT–P–3S–3NT`): verifies `WEST` gets `DIAMONDS>=5, SPADES>=5` and `EAST`'s `3S` preference does NOT force `SPADES>=4`; verifies `RuleDDSEvaluator` picks `C:5`/`C:9` over `D:K` on `brill_20261210 IMP B5` Trick 2.
  2. Standard Unusual `2NT` (`1S–2NT` → `C>=5, D>=5`; `1C–2NT` → `D>=5, H>=5`) and Michaels cuebids (`1C–2C` → `H>=5, S>=5`; `1H–2H` → `S>=5`; `1S–2S` → `H>=5`) with advancer preference exempt from `>=4` suit tag.
  3. Responder's `1m–2NT` (`1C–P–2NT–P–3NT`) infers `10 <= HCP <= 12`, and `1M–2NT` (non-Acol) infers `min_hcp >= 12, min_len[M] >= 4`.
- **Implementation:** Update `infer_symbolic_auction_constraints()` in `src/tenace/layer3_rules/dds_evaluator.py`.

### Task 2: Adaptive Mid/Late-Play World Scaling & Endgame L1 Constraint Decay (`src/tenace/layer3_rules/dds_evaluator.py`)
- **Tests (`tests/test_v0714_consistency.py`):**
  1. Verify `score_candidates()` scales world count upward as play progresses when `num_worlds >= 8` (Tricks 1–4 `>=24`, Tricks 5–7 `>=32`, Tricks 8–13 `>=40`).
  2. Verify `sample_consistent_worlds()` preserves Trick 1–5 L1 suit constraints (`play_count < 20`, e.g., Trick-3 singleton ruff switch), tapers them at Tricks 6–7 (`20 <= play_count < 28`), and drops stale L1 constraints at Tricks 8+ (`play_count >= 28`) so symbolic constraints + observed voids govern endgames.
- **Implementation:** Update `sample_consistent_worlds()` and `score_candidates()` in `src/tenace/layer3_rules/dds_evaluator.py`.

### Task 3: Play-Phase Dominance Guards, Deterministic Tie-Breakers & Defense Speed (`src/tenace/layer3_rules/dds_evaluator.py`, `src/tenace/agent.py`)
- **Tests (`tests/test_v0714_consistency.py`):**
  1. **Master-winner discard guard (`brill_20261214 Defend B5 T5`):** Holding established master clubs `C:5, C:3` plus `D:8, D:7, D:4` off-suit when all tie in DDS EV, Tenace MUST discard a diamond (`D:4`/`D:7`/`D:8`), NEVER `C:5` or `C:3` — verified via full `/seat/play` endpoint!
  2. **Over-dummy honor conservation (`brill_20261212 IMP B3 T5`):** Holding `C:T, C:7, C:3` in 3rd seat with visible dummy `C:AK8` behind us, even if Layer-2 scores `C:T=1.0`, Tenace MUST play a low club (`C:3`/`C:7`), NEVER `C:T`.
  3. **Post-dummy DDS authority (`brill_20261214 IMP-Strongest B5 T6`):** When `C:T` beats `D:8` by `>=4.0` DDS EV post-dummy, even with an opposing Layer-2 score, `select_guarded_action` picks `C:T`.
  4. **Fast 0-LLM deterministic resolution & defense speed:** On Tricks 3+ (`len(played_cards) >= 8`), defending spot cards collapse (`preserve_signals` active on Tricks 1–2 only, preserving Trick-1 GIB attitude signal test), single-suit DDS ties and non-master spot discards resolve with `evaluator_calls == 0`, and post-dummy unique-DDS fast path activates from Trick 2 (`len(played_cards) >= 4`) with tighter `max_ev_drop=25.0` / `max_make_prob_drop=0.12`.
- **Implementation:**
  - Add `filter_play_dominance_candidates()` and `select_deterministic_play_tiebreak()` in `src/tenace/layer3_rules/dds_evaluator.py`.
  - Wire into `TenaceAgent.step()` in `src/tenace/agent.py`, tighten post-dummy `max_ev_drop` / `max_make_prob_drop` / `play_ev_weight=0.92, play_ev_scale=20.0`, tighten opening-lead `play_preferred_ev_margin=20.0, play_preferred_mp_margin=0.05, play_ev_weight=0.78`, and narrow `is_defending_signal_spot` to `< 8` played cards.

### Task 4: Patch 6 Verified `21GF-GIB` Bidding Rules (`src/tenace/skills/bidding/21gf_gib/SKILL.md`)
- **Tests (`tests/test_v0714_consistency.py`):** Verify `load_bidding_skill("21gf_gib")` (`version >= 1.2`) contains all 6 rules (Jacoby `2NT` `3M=18+` vs `3NT=15-17`, respect partner's `5M` sign-off, RKCB 4/5 KC + Q slam bid, no 5-card 3M rebid over weak `3C`, flat 13 `4-3-3-3` pass of `2NT` invite, pass balancing `2M` without extras).
- **Implementation:** Update `src/tenace/skills/bidding/21gf_gib/SKILL.md`.

### Task 5: Verification, Commit, Push & Deploy `v0.7.14` to `tenace-brill`
- Run full `pytest -q` (all existing + new `v0.7.14` tests green), secret/hygiene scan, commit & push to `origin/main`.
- Build Docker image `tenace:v0.7.14` via Cloud Build and deploy to the live Seat API Cloud Run service (`us-central1`) keeping `TENACE_PLAY_STRATEGIST_MODEL=gemini-3.8-flash` (so both `Declare only` and `Defend only` pass `<15s/player` while C++ DDS + guards govern cardplay).
- Run live smoke tests against `tenace-brill` `/seat/play` on `Defend B5 T5` and `IMP B3 T5` to confirm live fixes & latency!
