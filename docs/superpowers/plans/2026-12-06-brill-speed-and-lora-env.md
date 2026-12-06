# Conductor Plan: Track 1 `tenace-brill` Latency Hardening & Track 2 Open-Weight LoRA Experiment Pipeline (`v0.7.4`)

## Track 1: `tenace-brill` Under-15s Latency & Stall Guard
Root-cause audit of `2026-12-05` tournament logs (`3,000` entries) and `2026-12-06` A/B benchmark showed:
- `gemini-4-neon @ LOW` is still much stronger than `gemini-3.8-flash` on advanced conventions (e.g. `1D-1H-2D-4S` splinter sign-off: `neon` bid `5D`, `3.8-flash` passed!), so `tenace-brill` should keep `gemini-4-neon @ LOW` as primary L1.
- 97.5% of wall-clock latency came from: (a) 31 unnecessary mid-game Trick 3–7 L1 replans (`1,265s`) amplified by stateless `seat_strategy_cache` not persisting `_play_strategist_calls`, (b) missing `fast_auction` on `tenace-brill`, and (c) occasional `25–240s` Vertex `gemini-4-neon` stalls with no per-call timeout or fallback.

### Changes (Track 1)
1. **Per-Call Timeout & Fast Fallback (`src/tenace/models/clients.py`, `src/tenace/server.py`):**
   - Add optional `request_timeout_s: float | None = None` and `fallback_client: StructuredModelClient | None = None` to `VertexGeminiClient` (using `HttpOptions(timeout=int(timeout_s * 1000), retry_options=HttpRetryOptions(attempts=1))`).
   - On timeout or transient upstream failure when `fallback_client` is configured, log `TENACE_L1_FALLBACK` and execute `fallback_client.generate_structured(...)` so single-call stalls never exceed `~16s`.
   - Wire env vars `TENACE_L1_TIMEOUT_SECONDS`, `TENACE_FALLBACK_STRATEGIST_MODEL`, `TENACE_FALLBACK_STRATEGIST_THINKING_LEVEL` cleanly in `server.py`.
2. **Stateless Replan Persistence & Configurable Cap (`src/tenace/server.py`):**
   - Store `(StrategyState, play_strategist_calls)` in `seat_strategy_cache` and restore `agent._play_strategist_calls` on `/seat/play` calls so `max_play_replans` is strictly enforced across stateless HTTP calls.
   - Add `max_play_replans: int | None = None` to `create_app(...)` (defaulting to `TENACE_MAX_PLAY_REPLANS`, default `3`).
3. **Rollout to `tenace-brill`:** Deploy `tenace:v0.7.4` with `TENACE_FAST_AUCTION=true`, `TENACE_MAX_PLAY_REPLANS=1`, `TENACE_L1_TIMEOUT_SECONDS=14`, `TENACE_FALLBACK_STRATEGIST_MODEL=gemini-3.8-flash`, `TENACE_FALLBACK_STRATEGIST_THINKING_LEVEL=LOW`.

## Track 2: Open-Weight Multi-LoRA Fine-Tuning Experiment Pipeline
- Provisioned dedicated GCP ML environment (GCS bucket, Artifact Registry `tenace-ml`, least-privilege service account, `8× L4` + `1× A100` quota verified).
- Add sanitized, reusable `src/tenace/finetune/` package:
  - `dataset.py`: compact ~100-token prompt formatter, PBN auction extractor (`extract_pbn_bidding_examples`), and chat JSONL writer (`write_chat_jsonl`) for per-system LoRA training (`21gf_gib`, `ccba`, `sayc`, `precision`).
  - `train_lora.py` + `Dockerfile.train`: PEFT/TRL QLoRA training entrypoint for Vertex AI Custom Training (1× L4 / A100).
  - `scripts/finetune/launch_vertex_lora.sh` + `scripts/finetune/deploy_vllm_lora_cloudrun.sh`: parameterized job & Cloud Run L4 multi-LoRA serving templates.
- Extract initial `21gf_gib` seed dataset from recent tournament PBNs and upload train/val JSONL splits to GCS.
