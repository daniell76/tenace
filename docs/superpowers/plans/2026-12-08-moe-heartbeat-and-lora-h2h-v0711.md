# Conductor Plan: LoRA Pass Fast-Path Fix, Adapter H2H & GCS Heartbeats (`v0.7.11`)

## 1. Pass Directive Parsing (`src/tenace/agent.py`, `src/tenace/finetune/eval_duplicate.py`)
- Update `_LEADING_PASS_RE` in `src/tenace/agent.py` to match optional leading `bid ` (`r"^(?:bid\s+)?pass\b"`), consistent with `_LEADING_DBL_RE` and `_LEADING_RDBL_RE`.
- Update `LoRAAuctionStrategist.generate_structured` in `src/tenace/finetune/eval_duplicate.py` to format `"Pass; LoRA <system_id> auction call."` when `call == "Pass"`.

## 2. Single-Model Multi-Adapter Head-to-Head (`src/tenace/finetune/eval_duplicate.py`)
- Add `--opponent-adapter-uri` CLI option. When supplied, load the base checkpoint once, attach Team A (`team_a`) and Team B (`team_b`) PEFT adapters to the same `PeftModel`, and switch via `model.set_adapter(...)` inside each predictor callable.
- Record `opponent_adapter_uri` in `build_benchmark_result(...)`.

## 3. GCS Progress Heartbeats & Mid-Run Checkpoints (`src/tenace/finetune/train_lora.py`)
- Add pure helper `format_progress_payload(...)` producing JSON-serializable stage, step, max_steps, epoch, loss, throughput (`steps_per_sec`, `examples_per_sec`), `eta_min`, optional `device_map_counts`, `error`, and UTC timestamp.
- Add `_upload_json_to_gcs` helper (best-effort during heartbeats so a transient network blip cannot kill training) plus CLI flags `--progress-every-steps` (default `25`) and `--gcs-checkpoint-steps` (default `0`).
- Emit `progress.json` to `<gcs_output_uri>/progress.json` on lifecycle stages (`downloading`, `loading`, `loaded`, `training_start`, periodic step logs, periodic checkpoint uploads to `<gcs_output_uri>/checkpoints/step_<N>`, `evaluating`, `completed`, and `failed` with traceback).
- Relaunch Run 3b MoE on `2x A100` (`a2-highgpu-2g`) with `--no-4bit`, `--baseline-eval-samples=0`, `--batch-size=16`, `--grad-accum=1`, `--max-seq-len=256`, `--progress-every-steps=25`, and `--gcs-checkpoint-steps=625`.
