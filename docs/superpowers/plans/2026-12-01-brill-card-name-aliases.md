# Conductor Plan: Brill Seat API Card-Name Aliases (v0.6.6)

## Goal
Support the new Brill Seat Robot API convention-card naming scheme announced on 2026-12-01 (`GIB-BBO`, `Brill`, `WBridge5-21GF`, `BEN-21GF`, etc.) in `src/tenace/seat_api.py`, while keeping backward compatibility with legacy names (`21GF-GIB`, `BRILL:OWN`, `WBRIDGE5:OWN`) and preventing HTTP 400 board forfeits if Brill introduces new opponent card names in `theirSystem`.

## Tasks (Strict TDD)
1. Add unit & endpoint tests in `tests/test_seat_robot_api.py` covering:
   - `ourSystem=GIB-BBO` -> `21gf_gib` (already aliased, verify end-to-end)
   - `theirSystem` mapping for `Brill`, `BRILL:OWN`, `WBridge5-21GF`, `BEN-21GF`, `WBridge5-SAYC`, `WBRIDGE5:OWN`, `Jack-Acol`, `Shark-Precision`, `PolishClub`, and graceful fallback (`None`) for an unrecognized future opponent card name (e.g., `theirSystem=Meadowlark`) instead of HTTP 400.
   - `ourSystem=UNKNOWN_SYSTEM_XYZ` still strictly returns HTTP 400.
2. Update `src/tenace/seat_api.py` (`SEAT_API_READS_SYSTEMS`, `_SYSTEM_ALIASES`, `map_seat_system_name`).
3. Run full `pytest -q`, public-repo hygiene check, commit & push `v0.6.6` to `origin/main`.
