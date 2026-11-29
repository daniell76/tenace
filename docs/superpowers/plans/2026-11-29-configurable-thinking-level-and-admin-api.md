# Conductor Plan: Configurable Thinking Level & Admin Config API (`v0.5.2`)

## Goal
Expose `thinking_level` (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, or `None`/model default) as a first-class configurable parameter across every Tenace surface:
1. **`ModelProfile` & CLI (`src/tenace/cli.py`):**
   - Add `strategist_thinking_level` and `evaluator_thinking_level` (`Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"] | None = None`) with case-insensitive normalization (`"medium"` -> `"MEDIUM"`, `""`/`"default"`/`"none"` -> `None`).
   - Include `@<LEVEL>` in `ModelProfile.short_label()` when set.
   - Pass `thinking_level=profile.strategist_thinking_level` to Layer-1 `VertexGeminiClient` and `thinking_level=profile.evaluator_thinking_level or "LOW"` to Layer-2 `VertexGeminiClient` (when `evaluator_backend == "gemini"`).
   - Add CLI flags `--strategist-thinking-level`, `--evaluator-thinking-level`, `--opponent-strategist-thinking-level`, `--opponent-evaluator-thinking-level`, backed by env vars `TENACE_STRATEGIST_THINKING_LEVEL` and `TENACE_EVALUATOR_THINKING_LEVEL`.
2. **Server & Admin Config API (`src/tenace/server.py`):**
   - Read `TENACE_STRATEGIST_THINKING_LEVEL` and `TENACE_EVALUATOR_THINKING_LEVEL` in `default_profile_from_env()`.
   - Include both fields in `_profile_cache_key()`.
   - Hold live runtime defaults (`profile`, `dds_worlds`, `default_system`) behind a lock in `create_app()` so `GET /health`, `/v1/step`, `/v1/match`, `/v1/skills`, and `/seat/*` always read current defaults.
   - Add `GET /v1/admin/config` and `PATCH /v1/admin/config` (`AdminConfigResponse` / `AdminConfigUpdateRequest`) allowing hot runtime updates of `strategist_model`, `strategist_location`, `strategist_thinking_level`, `evaluator_backend`, `evaluator_model`, `evaluator_location`, `evaluator_thinking_level`, `dds_worlds`, and `default_system` (validating via `ModelProfile` and `SkillRegistry`).
   - Protect `PATCH /v1/admin/config` with optional `TENACE_ADMIN_TOKEN` (via `X-Admin-Token` or `Authorization: Bearer <token>` using constant-time `hmac.compare_digest`), returning `403` when configured and missing/mismatched.
   - Expose optional `thinkingLevel` query parameter on `/bid`, `/lead`, `/play` (and `/seat/bid`, `/seat/lead`, `/seat/play`) for per-request strategist thinking override.
3. **Terraform IaC (`terraform/`):**
   - Add `strategist_thinking_level` and `evaluator_thinking_level` variables (default `null`) to `terraform/modules/tenace_cloudrun` and `terraform/environments/dev` (and `prod` if present), wiring `TENACE_STRATEGIST_THINKING_LEVEL` and `TENACE_EVALUATOR_THINKING_LEVEL` into `local.optional_runtime_env`.

## TDD Plan
1. Write `tests/test_thinking_level_and_admin_api.py` covering:
   - `ModelProfile` normalization, validation (rejecting invalid levels), `short_label()`, CLI flag & env parsing, `build_clients_for_profile` forwarding `thinking_level` to `VertexGeminiClient`.
   - `default_profile_from_env()` & `_profile_cache_key()` separation by thinking level.
   - `GET /v1/admin/config` and `PATCH /v1/admin/config` updating `strategist_model`, `strategist_thinking_level` (including clearing back to `None`), `evaluator_thinking_level`, `dds_worlds`, `default_system`, reflecting immediately in `GET /health` and `/v1/step`.
   - `TENACE_ADMIN_TOKEN` enforcement (`403` without/wrong token, `200` with `X-Admin-Token` or `Bearer` token).
   - Seat Robot API `thinkingLevel` query parameter validation (`400` on invalid value, `200` on valid value).
2. Run `pytest tests/test_thinking_level_and_admin_api.py` -> confirm RED.
3. Implement changes in `src/tenace/cli.py`, `src/tenace/server.py`, and Terraform modules.
4. Run full verification (`pytest -q`, public-repo hygiene audit, clean `git status`), commit & push `v0.5.2`, and deploy `gemini-4-neon` (`MEDIUM`) to `tenace-brill` & `tenace-api-dev`.
