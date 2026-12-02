# Conductor Plan: Output-Token Optimization & 88-Board Bidding Fixes (v0.6.8)

## Goal
1. Cut `gemini-4-neon@LOW` daily spend from `$4.21/day` (`$0.13/bd`) toward `~$2.00–$2.80/day` by:
   - Replacing the verbose 1,945-char raw Pydantic JSON schema for `StrategyState` in `_format_schema_instruction` with a compact ~350-char decision-style JSON template + strict terseness rules (`plan_summary <= 20 words`, `<= 2 assumptions`, omit own/dummy & unconstrained fields in `seat_constraints`).
   - Deduplicating repeated conventions between `Summary Rules` and `Reference Guide` in `src/tenace/skills/bidding/21gf_gib/SKILL.md` (~3,000 fewer redundant chars per call) with zero loss of convention coverage.
2. Add the 3 universal bidding fixes from our 88-board Brill PBN audit (`2M-2NT-3NT` pass with singleton top honor, flat `3-3-5-2` `1NT` rebid & `2NT` invite pass on flat `12-13`, direct takeout `X` vs weak `2D/2H/2S` with `13+` HCP).

## Tasks (Strict TDD)
1. Add tests in `tests/test_cost_optimization_and_usage.py` verifying:
   - `_format_schema_instruction(StrategyState)` is compact (`< 700` chars) and includes terseness directives (`<=20 words`, `<=2 assumptions`).
   - `21gf_gib` skill is deduplicated (`len(summary_rules) + len(detailed_rules) < 5500` chars) while preserving all existing GIB-BBO agreements AND adding the 3 new audit rules.
2. Implement compact template in `src/tenace/models/clients.py` and deduplicated + upgraded `src/tenace/skills/bidding/21gf_gib/SKILL.md`.
3. Verify live token & USD reduction on `gemini-4-neon@LOW`, run full `pytest -q`, hygiene audit, commit & push `v0.6.8`, and deploy to `tenace-brill`.
