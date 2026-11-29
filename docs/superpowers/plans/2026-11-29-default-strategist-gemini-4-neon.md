# Conductor Plan: Standardize Default Layer-1 Strategist on `gemini-4-neon`

## Goal
Switch all default Layer-1 Strategist references across Python (`src/tenace/cli.py`, `src/tenace/models/clients.py`), Web UI (`src/tenace/web/app.js`, `src/tenace/web/index.html`), Terraform modules & environments (`terraform/`), documentation (`README.md`, `terraform/README.md`), and tests (`tests/`) from `gemini-4-argon` to `gemini-4-neon` (leaving `thinking_level` configurable via CLI, env, Terraform, Seat API, and `/v1/admin/config`).

## Verification Plan
1. Update test assertions and code/Terraform/Web UI/README defaults to `gemini-4-neon`.
2. Run `node --check src/tenace/web/app.js`, `terraform test`, and full `pytest -q` (`194 passed`).
3. Confirm `0` `gemini-4-argon` references remain in `src/`, `terraform/`, `README.md`, and `tests/`.
4. Run public-repo hygiene audit, commit, and push to `origin/main`.
