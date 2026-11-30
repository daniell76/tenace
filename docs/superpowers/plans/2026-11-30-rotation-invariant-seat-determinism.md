# Conductor Plan: 100% Seat-Rotation-Invariant Determinism (`v0.6.2`)

## Goal
Satisfy Thorvald's teams-match rotated-board determinism requirement (`4/4` rotated auctions and `3/3` rotated plays identical):
1. **Rotation-invariant cache keys in `src/tenace/server.py`:**
   - Replace `(board_num, seat_enum.name)` in BOTH `seat_response_cache` and `seat_strategy_cache` with seat-invariant relative keys:
     - `rel_seat = (int(seat_enum) - int(dealer_enum)) % 4` (`0=dealer, 1=LHO, 2=partner, 3=RHO`)
     - `our_vul = vul_ns if seat_enum in (Seat.NORTH, Seat.SOUTH) else vul_ew`
     - `their_vul = vul_ew if seat_enum in (Seat.NORTH, Seat.SOUTH) else vul_ns`
   - Keep `tuple(calls)`, `tuple(own_tokens)`, `tuple(dummy_tokens)`, `tuple(played_tokens)`, `our_sys`, `their_sys`, `prof_key` intact.
   - Result: Rotating all 4 hands + dealer + vulnerability by 90/180/270 degrees produces the **exact same cache key** (zero cross-seat leakage — only identical relative position + identical cards + identical public history share a key!).
2. **Rotation-invariant deterministic `StepRequest.seed`:**
   - Compute `det_seed = zlib.crc32(...) & 0x7FFFFFFF` from `(rel_seat, our_vul, their_vul, tuple(calls), tuple(own_tokens))` instead of a board-number-dependent seed, so even uncached rotated boards sample the exact same DDS world RNG sequence!

## TDD Plan
1. Add `test_seat_api_rotated_table_determinism` to `tests/test_gib_zero_mismatch_and_determinism.py` verifying:
   - Rotating `(dealer=N, seat=S, vul=NS)` -> `(dealer=E, seat=W, vul=EW)` returns the exact same bid/card with `cache_hit == 1` (`0` extra L1 calls).
   - Flipping side-relative vulnerability (`vul=NS` -> `vul=EW` without rotating seat) is a cache MISS (distinct strategic position!).
2. Confirm RED -> Implement in `src/tenace/server.py` -> Confirm GREEN + full `pytest -q` + hygiene audit -> Commit & push `v0.6.2` -> Deploy & live-verify `tenace-brill:v0.6.2`.
