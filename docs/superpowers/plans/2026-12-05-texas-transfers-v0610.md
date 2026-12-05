# Conductor Plan: Add Texas Transfers, 2NT Transfers/Gerber & Slam Devaluation to `21gf_gib` (v0.6.10)

## Root Cause
On 2026-12-04 Daily IMP Strongest B3 (`1NT - P - 4H - P - ?`), North bid `4H` (Texas Transfer to Spades holding `AQJ765.-.AT9543.Q`), and Tenace passed `4H` (going down 5 in a 4-0 fit for `-15 IMP` vs `24/30` bots reaching `6S=+980`) because `21gf_gib/SKILL.md` omitted `4D`/`4H` Texas Transfers. Also on B1 (`-10 IMP`), bare singleton `SQ` in partner's suit was overvalued into a `5H-1` slam try.

## Tasks (Strict TDD)
1. Add assertion in `tests/test_matchpoints_and_hillclimb.py` requiring `21gf_gib` to document Texas Transfers (`1NT/2NT–4D -> 4H`, `4H -> 4S` forcing), `2NT` transfers/Gerber, and singleton-honor slam devaluation.
2. Update `src/tenace/skills/bidding/21gf_gib/SKILL.md` concisely (staying under the deduplicated token budget `< 5500` chars).
3. Run full `pytest -q`, hygiene audit, commit & push `v0.6.10`, deploy to `tenace-brill`, and live-verify `1NT - P - 4H - P - ?` returns `4S`.
