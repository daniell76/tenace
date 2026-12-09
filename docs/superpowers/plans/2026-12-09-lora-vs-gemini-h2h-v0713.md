# Conductor Plan: Vertex Gemini Opponent Support for LoRA Duplicate H2H (`v0.7.13`)

## Goal
Allow `src/tenace/finetune/eval_duplicate.py` to pit a fine-tuned PEFT LoRA bidder (Team A) directly against our production Vertex Gemini bidder (Team B, e.g. `gemini-4-neon @ LOW` with `gemini-3.8-flash @ LOW` fallback + evaluator and `fast_auction=True`) on identical WBF duplicate boards (`use_double_dummy_result=True`).

## Changes
1. Add `_TimedStructuredClient` wrapper in `src/tenace/finetune/eval_duplicate.py` to track exact call counts and latency seconds for any `StructuredModelClient`.
2. Extend `build_benchmark_result(...)` with optional `opponent_model` and `opponent_usage` fields (preserving backwards compatibility with existing callers/tests).
3. Add CLI options to `src/tenace/finetune/eval_duplicate.py`:
   - `--opponent-gemini-model` (mutually exclusive with `--opponent-adapter-uri`)
   - `--opponent-thinking-level` (default `LOW`)
   - `--opponent-fallback-model` (default `gemini-3.8-flash`)
   - `--opponent-evaluator-model` (default `gemini-3.8-flash`)
   - `--opponent-gcp-project` (optional; falls back to env / ADC)
   - `--opponent-gcp-location` (default `global`)
   - `--opponent-timeout-s` (default `25.0`)
4. Write TDD unit tests in `tests/test_v0713_gemini_opponent.py`, verify tests + hygiene, commit & push `v0.7.13`, rebuild `tenace-lora-trainer:v0.7.13`, and submit **Run 4 vs `gemini-4-neon @ LOW` (32 boards, `seed=7001`, `1× A100`)** asynchronously.
