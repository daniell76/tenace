# Conductor Plan: Dedicated `21gf_gib` Skill & Fair-Play Seat Strategy Cache (`v0.6.0`)

## Goal
Address every finding from Thorvald's `Brill.RobotProbe` (`daily-Tenace.html`) and Cloud Run `504` timeout logs:
1. **Dedicated `21gf_gib` built-in skill (`src/tenace/skills/builtin/21gf_gib/SKILL.md`):**
   - Route `ourSystem=21GF-GIB` (and `GIB-BBO`) -> `"21gf_gib"` while keeping `ourSystem=21GF` -> `"ccba"` (our hill-climbed 2/1 GF card for the monthly teams round robin).
   - Encode all 20 GIB-BBO agreements identified by `Brill.RobotProbe`:
     - `1NT` 5422 w/ 5-card minor in range (15-17).
     - `1NT-2S` Minor Suit Stayman; `1NT-2NT` transfer to clubs; `1NT-3C` transfer to diamonds; `1NT-3D` splinter (4-4 majors, 0-1D, GF); `1NT-3H/3S` splinters (0-1 bid major, 4 other major, minors, GF).
     - Extended super-accept of major transfers over `1NT` (new suit naming a doubleton with max + 4 trumps).
     - Lebensohl (`2NT` relay to `3C`) after `1NT-(2x)` overcalls AND after takeout double of a weak two-bid `(2M)-X-(P)`.
     - New Minor Forcing after `1m-1M-1NT` (not `2C` Checkback).
     - `1M-1NT` strictly forcing 1 round + Impossible `2S` (`1H-1NT-2m-2S` = strong raise of opener's minor, 11-12, 4+ minor, <=2H).
     - Strength Lawrence 2/1 structure (opener's 3-level new suit or reverse after 2/1 promises 16+; minimum rebids major or 2NT).
     - Soloway Strong Jump Shifts (`1m-2M` and competitive `1X-(1Y)-2Z` / `1X-(Y)-3Z`), plus Invitational 3-level jump shifts (`1M-3m` = 9-11, good 6-card suit).
     - Mixed Raise jump cuebid after partner's overcall (`(1H)-1S-(P)-3H` = 4+ trumps, 7-9 pts).
     - Cappelletti defense to opponent's `1NT` (`X`=penalty, `2C`=1-suiter, `2D`=both majors, `2H/2S`=major+minor).
     - RKCB **0314** (`5C`=0/3, `5D`=1/4) + **ROPI** (`4NT-(X)`: `XX`=0/3, `Pass`=1/4).
     - GIB NT opening leads: King from `AK`, low from doubleton or three small (`xxx`).
2. **Fair-Play Per-Board Strategy Cache for Stateless `/seat/play` (`src/tenace/server.py`):**
   - Bounded LRU (`_MAX_SEAT_STRATEGIES = 256`) keyed by `(board_number, tuple(calls), seat, tuple(own_hand), our_sys, their_sys, active_profile_key)`.
   - Zero cross-seat or hidden-card leakage (key uses only public auction + acting seat's own hand).
   - Trick 1 computes & caches `StrategyState`; Tricks 2-13 pass `prior_strategy=cached` to `step_endpoint`, eliminating redundant Layer-1 calls and cutting full-board time from 10-20 min down to ~45-90s.
3. **Cloud Run `tenace-brill` Production Rollout (`v0.6.0`):**
   - Persist `TENACE_STRATEGIST_THINKING_LEVEL=LOW` and raise `--timeout=240`.
   - Live-verify GIB-BBO conventions and Trick-1 vs Trick-2 cache speedup on `https://tenace-brill-hesurjcphq-uc.a.run.app`.

## TDD Plan
1. Write `tests/test_21gf_gib_and_seat_cache.py` covering `21gf_gib` skill loading, `21GF-GIB` vs `21GF` routing, and `/seat/play` strategy cache hit reducing `strategist_calls` from 1 -> 0 on Trick 2.
2. Run `pytest tests/test_21gf_gib_and_seat_cache.py` -> confirm RED.
3. Implement `src/tenace/skills/builtin/21gf_gib/SKILL.md`, `src/tenace/seat_api.py`, and `src/tenace/server.py`.
4. Run full `pytest -q`, hygiene audit, commit & push `v0.6.0`, deploy & live-verify `tenace-brill`.
