# Conductor Plan: Brill Hill-Climb v0.6.4 (Slam Captaincy + Calibrated MP Safety Floor)

## Goal
Ship the two validated takeaways from the 12-board Strongest-Hand hill-climb (`seed=4100`, Iter 0 → Iter 1: `+12.5%` H2H MP, `+12 IMP`):
1. **Slam Captaincy & Anti-Leakage (`21gf_gib/SKILL.md`):** Validated on `b04` (`+17 IMP` flip: `4H` → `4NT` direct RKCB).
2. **Calibrated MP Safety Floor (`RuleDDSEvaluator`):** Replace the completely disabled `make_prob` gate in `MP` mode with `mp_max_make_prob_drop: float = 0.25` (vs IMP's `max_make_prob_drop = 0.15`) so Matchpoints chases high-percentage overtricks (`<= 0.25` make_prob drop) while blocking cold-game blunders (`b10: -100` where a cold `3NT` was risked for a low-percentage overtrick).

## Tasks (Strict TDD)
1. Update `tests/test_matchpoints_and_hillclimb.py`:
   - Test `MP` mode accepts a `0.80` vs `1.00` (`drop=0.20 <= 0.25`) higher-MP-EV overtrick line while `IMP` mode (`drop=0.20 > 0.15`) picks the `1.00` safety play.
   - Test `MP` mode rejects a `0.60` vs `1.00` (`drop=0.40 > 0.25`) cold-game-risking line in both `select_guarded_action` and `unique_viable_play_action`.
   - Test `21gf_gib` skill includes the Slam Captaincy & Anti-Leakage calibration note.
2. Implement `mp_max_make_prob_drop: float = 0.25` in `src/tenace/layer3_rules/dds_evaluator.py` and add the Slam Captaincy rule to `src/tenace/skills/bidding/21gf_gib/SKILL.md`.
3. Run full `pytest -q`, public-repo hygiene audit, commit & push `v0.6.4`, build & deploy `tenace:v0.6.4` to `tenace-brill`, and live-verify.
