# Conductor Plan: Zero-Mismatch `21gf_gib` & Full Replay Determinism (`v0.6.1`)

## Goal
Close the final 2 bidding differences (`mismatch 4 -> 0`), 3 opening-lead/signal differences, and determinism finding from Thorvald's 2026-11-30 `Brill.RobotProbe` report:
1. **Bidding (`src/tenace/skills/bidding/21gf_gib/SKILL.md`):**
   - Responses to `1C`: strictly bid 4-card suits **up the line** (`1D` before 4-card major; never skip diamonds Walsh-style).
   - `1NT-(2C)`: keep **Jacoby transfers ON** (`2D` = transfer to hearts with 5+ hearts, `2H` = transfer to spades, `X` = Stayman).
   - Opening leads & third-hand signals: lead **King from `AK`** vs NT, lead **low from a small doubleton (`xx`)** vs both suit & NT, and give **attitude** (not count) as third hand vs NT.
2. **Candidate Preservation on Opening Lead (`src/tenace/layer3_rules/tracker.py` & `dds_evaluator.py`):**
   - Enable `preserve_signals=True` on opening lead (`play_count == 0`, not only `0 < play_count < 16`).
   - When `preserve_signals=True` and a touching honor group starts with `A, K` (`rank 12, 11`), expose both `A` and `K` so Layer 1/2 can legally select **King from `AK`** under `21gf_gib` (and expose both `[hi, lo]` for touching small doubletons like `87`).
3. **Determinism (`src/tenace/models/clients.py` & `src/tenace/server.py`):**
   - Lower `VertexGeminiClient` default `temperature` from `0.2` -> `0.0` and pass a fixed `seed: int | None = 42` in `GenerateContentConfig`.
   - Add a bounded fair-play exact-request response cache (`max_seat_responses = 512`) in `server.py` for `/seat/bid`, `/seat/lead`, `/seat/play` so identical replay requests are 100% deterministic.

## TDD Plan
1. Write `tests/test_gib_zero_mismatch_and_determinism.py` verifying all 3 areas.
2. Run `pytest tests/test_gib_zero_mismatch_and_determinism.py` -> confirm RED.
3. Implement changes in `tracker.py`, `dds_evaluator.py`, `21gf_gib/SKILL.md`, `clients.py`, and `server.py`.
4. Run full `pytest -q`, hygiene audit, commit & push `v0.6.1`, deploy `tenace-brill:v0.6.1`, and live-verify the exact probe hands + determinism on `https://tenace-brill-hesurjcphq-uc.a.run.app`.
