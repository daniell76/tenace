# Conductor Plan: Cost Optimization (Vertex Implicit Caching) & Live Spend Tracking (v0.6.5)

## Goal
1. Cut `gemini-4-neon` input token cost by moving the static JSON schema instruction (`_format_schema_instruction(schema)`) from the end of `user_prompt` into `system_instruction` in `VertexGeminiClient.generate_structured`, creating a 100% byte-identical static prefix (~2,800–3,200 tokens) eligible for Vertex AI's automatic 95% implicit caching discount (`$3.00 -> $0.15 / 1M` tokens).
2. Add thread-safe live token & estimated-USD tracking (`ModelUsageTracker` + `TENACE_COST` structured logs + `/health` usage summary) so we can watch real daily spending on `tenace-brill`.

## Implementation Tasks (Strict TDD)
1. **Tests (`tests/test_cost_optimization_and_usage.py`):**
   - Verify `VertexGeminiClient.generate_structured` places the JSON schema inside `config.system_instruction` (NOT duplicated in `contents`), keeping `system_instruction` byte-identical across different board `user_prompt`s.
   - Verify `VertexGeminiClient` reads `resp.usage_metadata` (`prompt_token_count`, `cached_content_token_count`, `candidates_token_count`, `thoughts_token_count`) and records exact uncached vs. cached input cost (`$3.00/1M` uncached, `$0.15/1M` cached, `$15.00/1M` output+thoughts for `gemini-4-neon`).
   - Verify `/health` exposes `usage_since_start` with zero secret leakage.
2. **Implementation:**
   - `src/tenace/models/clients.py`: Add `ModelUsageTracker` (thread-safe cumulative counters + `estimate_usd(model, ...)` + `TENACE_COST` structured log), move `_format_schema_instruction(schema)` into `system_instruction` in `VertexGeminiClient.generate_structured`, and attach usage recording to both `VertexGeminiClient` and `GeminiDecisionsClient`.
   - `src/tenace/server.py`: Expose `usage_since_start` snapshot from the global `USAGE_TRACKER` in `/health`.
3. **Verification:**
   - Verify new TDD tests pass, full `pytest -q` passes, public-repo hygiene passes, AND run a 2-call live smoke test against `gemini-4-neon@LOW` on Vertex AI to verify token usage & caching behavior!
   - Commit & push `v0.6.5` (ready to deploy to `tenace-brill` as soon as user re-auths Argolis).
