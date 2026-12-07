# Conductor Plan: All-4-Track Execution (`v0.7.9`)

## Track 1b: Phase-Split Play Strategist on `tenace-brill` (`<15s/player/board`)
- Add optional `play_strategist_client: StructuredModelClient | None = None` to `TenaceAgent` (`src/tenace/agent.py`) so `phase == "play"` calls use a fast play strategist (`gemini-3.8-flash @ LOW`, ~2.5s) while `phase == "auction"` keeps `gemini-4-neon @ LOW` (preserving `+20.4 IMP` convention strength).
- Wire `TENACE_PLAY_STRATEGIST_MODEL` and `TENACE_PLAY_STRATEGIST_THINKING_LEVEL` in `src/tenace/server.py`, build `tenace:v0.7.9`, deploy to `tenace-brill`, and live-verify both auction (`gemini-4-neon`) and play (`gemini-3.8-flash`).

## Track 2 (Options 1 & 3): Clean `21GF-GIB` v3 Dataset + Run 3a (E4B 80k) & Run 3b (26B-A4B MoE)
- Add `cc_filter: str | None = None` (`--cc-filter`) to `src/tenace/finetune/dataset.py` to inspect PBN `% CC1` (N/S) and `% CC2` (E/W) convention card headers and strictly keep ONLY seats matching `21GF-GIB` (eliminating `Precision`, `Basic-Bridge`, and Puppet-Stayman `SPECIALS2` contamination).
- Tighten `resolve_lora_target_modules` in `src/tenace/finetune/train_lora.py` to match `language_model.*(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))` so 3D fused `experts.down_proj` tensors on `gemma-4-26B-A4B-it` MoE are never targeted by PEFT.
- Build `21gf_gib_v3` (`80,000` clean balanced `v2`-symbolic training turns + `2,308` held-out unseen Brill tournament val turns), upload to GCS, and submit BOTH **Run 3a (`gemma-4-E4B-it`, 80k)** and **Run 3b (`gemma-4-26B-A4B-it` MoE, 40k)** in parallel on `1× A100` each (`us-central1`).

## Track 3 (Option 2): Live Duplicate Bridge IMP Benchmark of Run 2 Adapter (`v2-20261207-124744`)
- Add `src/tenace/finetune/eval_duplicate.py` + `LoRAAuctionStrategist` (wraps our `gemma-4-E4B-it` + PEFT `21gf_gib` adapter directly into `TenaceAgent(..., fast_auction=True)` using real C++ DDS!).
- Also add `src/tenace/finetune/serve_lora.py` (native FastAPI multi-LoRA server compatible with `Gemma4ForConditionalGeneration` + PEFT, avoiding vLLM's current lack of multimodal Gemma 4 LoRA support).
- Run a real **16-board Duplicate Bridge IMP match** on `1× A100` in Vertex AI comparing **`Tenace-Gemma4-LoRA-Run2`** vs **`Tenace-Baseline`** (and measuring exact ms/bid, illegal bid rate, and IMP/board on 16 unseen duplicate boards!).
