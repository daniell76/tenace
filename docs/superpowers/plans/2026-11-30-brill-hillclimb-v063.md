# Conductor Plan: Brill Hill-Climb v0.6.3 (Matchpoints Scoring + 21GF-GIB Discipline)

## Goal
Improve Tenace's Brill Daily Matchpoints (`MP`) and IMP performance based on root-cause analysis of the 2026-11-29 4-event PBNs while preserving `mismatch <= 1` GIB-BBO compatibility and 100% rotated-table determinism.

## Root Causes Identified (2026-11-29 Brill PBNs)
1. **Ignored `matchtype`/`scoring` parameter:** `server.py` discarded `matchtype` and `scoring` on `/seat/{bid,lead,play}`, `strategist.py` hardcoded `Scoring: Duplicate IMPs`, and `RuleDDSEvaluator` always used raw duplicate score EV + IMP `max_make_prob_drop` gating even in Matchpoints (`MP`) events.
2. **2026-11-29 Daily MP Strongest B8 (`6S by N = 10` vs field `4H=11` / `4S=10-11`):** After `1S-P-2D-P-2H-P`, South (`KQ7.5432.A854.A4`) bid `2S` instead of raising the 4-4 heart fit (`4H`), then bid `6S` after `4NT-5D` missing both `HA` and `SQ` in an 8-card fit.
3. **2026-11-29 Daily MP Strongest B6 (`2NT by S = 5` vs field `1NT=6-7`):** After `1C-P-1H-1S-P`, South (`Q5.Q732.Q9863.AK`, no heart stopper) jumped to `2NT` instead of `1NT`/`Pass`.

## Implementation Tasks (Strict TDD)

### Task 1: Parse & Propagate `scoring_mode` (`IMP` | `MP`) across Seat API + Layers 1-3
- **Files:**
  - `src/tenace/seat_api.py`: Add `parse_scoring_mode(matchtype, scoring) -> Literal["IMP", "MP"]`.
  - `src/tenace/layer3_rules/tracker.py`: Add `scoring_mode: Literal["IMP", "MP"] = "IMP"` to `BoardFactSnapshot` and `RuleFactTracker.extract_facts(..., scoring_mode=...)`.
  - `src/tenace/layer1_strategist/strategist.py`: Update `format_vulnerability(facts)` to output Matchpoints tactical guidance when `facts.scoring_mode == "MP"`, preserving exact IMP text when `"IMP"`.
  - `src/tenace/layer3_rules/dds_evaluator.py`: In `score_candidates(..., scoring_mode=...)`, compute pairwise Matchpoint EV (scaled `0..400`) when `scoring_mode == "MP"`, and bypass the IMP-only `max_make_prob_drop` cliff in `select_guarded_action` / `unique_viable_play_action` when `scoring_mode == "MP"`.
  - `src/tenace/agent.py`: Add `scoring_mode: Literal["IMP", "MP"] = "IMP"` to `TenaceAgent.__init__`, pass to `tracker.extract_facts`, `dds_evaluator.score_candidates`, `unique_viable_play_action`, and `select_guarded_action`.
  - `src/tenace/server.py`: Add `scoring_mode: Literal["IMP", "MP"] = "IMP"` to `StepRequest`, parse `matchtype`/`scoring` in `/seat/{bid,lead,play}` and `/{bid,lead,play}`, include `scoring_mode` in rotation-invariant cache keys, and pass to `TenaceAgent`.
- **Tests (`tests/test_matchpoints_and_hillclimb.py`):**
  - `parse_scoring_mode` unit tests (`MP`, `mp`, `matchpoints`, `IMP`, `None`, precedence).
  - `format_vulnerability` renders `Matchpoints (MP` when `scoring_mode="MP"` and `Duplicate IMPs` when `"IMP"`.
  - `RuleDDSEvaluator` in `MP` mode prefers a 60% overtrick line (`60% +650, 40% -100`) over a 100% safety play (`100% +620`), while `IMP` mode prefers the 100% safety play.
  - Seat API `/seat/bid?matchtype=MP` propagates `scoring_mode="MP"` into `StepRequest` and uses a distinct cache key from `matchtype=IMP`.

### Task 2: Refine `21gf_gib` Bidding Discipline (`SKILL.md`)
- **Files:**
  - `src/tenace/skills/bidding/21gf_gib/SKILL.md`: Add concise calibration notes for:
    1. Confirming 4-4 major fits after `1S-2m-2H` (raise hearts with 4-card support, e.g. `4H` fast arrival on a flat 12-14 GF, rather than giving 3-card spade preference).
    2. RKCB `0314` slam stop discipline: sign off at the 5-level if missing 2 keycards OR missing 1 keycard + trump Queen in an 8-card fit.
    3. `2NT` jump-rebid/advancer stopper discipline: do not jump to `2NT` over an opponent's bid suit without a solid stopper (`A`, `Kx`, `QJx`/`QTx`) and sound `13-15` values.
- **Tests:**
  - Verify `21gf_gib` skill content & live/mocked replay of B6 and B8 spots + full `pytest -q` regression suite (including `test_gib_zero_mismatch_and_determinism.py`).

### Task 3: Verification, Push & Deploy `v0.6.3`
- Run full `pytest -q`, public-repo hygiene check, replay the 2 PBN bidding spots against live Vertex (`gemini-4-neon@LOW`) to confirm fix, commit & push to `origin/main`, deploy `tenace:v0.6.3` to `tenace-brill`, and live-verify `/seat/bid?matchtype=MP` + rotated determinism.
