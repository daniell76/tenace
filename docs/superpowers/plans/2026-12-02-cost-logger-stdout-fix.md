# Conductor Plan: Enable INFO stdout handler on `tenace.cost` logger (v0.6.7)

## Root Cause
Under Uvicorn on Cloud Run, only `uvicorn*` loggers are configured at `INFO`; Python's root logger defaults to `WARNING` with no stdout handler, so `_COST_LOGGER.info("TENACE_COST ...")` lines were silently dropped in Cloud Logging.

## Fix (Strict TDD)
1. Add assertion in `tests/test_cost_optimization_and_usage.py` verifying `logging.getLogger("tenace.cost").isEnabledFor(logging.INFO)` and that it emits `TENACE_COST` via a `StreamHandler` even when the root logger is at `WARNING`.
2. Configure `_COST_LOGGER` in `src/tenace/models/clients.py` with `setLevel(logging.INFO)` and a `StreamHandler(sys.stdout)` (guarded by `if not _COST_LOGGER.handlers:`, with `propagate = False` to avoid duplicate lines).
3. Run `pytest`, hygiene audit, commit & push `v0.6.7`, deploy to `tenace-brill`, and verify a live `TENACE_COST` line appears in Cloud Logging.
