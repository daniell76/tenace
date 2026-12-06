# Conductor Plan: Gemma 4 E4B `21gf_gib` QLoRA Experiment Run 1 (`v0.7.5`)

## Goal
Run our first end-to-end open-weight LoRA fine-tuning experiment on `google/gemma-4-E4B-it` (pulled directly from `gs://vertex-model-garden-public-us/gemma4/gemma-4-E4B-it` in `us-central1`) on `1× NVIDIA L4` in the ML experiment project, measuring zero-shot baseline vs fine-tuned exact-match & constructive-bid accuracy on `690` held-out unseen-deal turns (`val.jsonl`).

## Key Engineering Requirements (Verified Against Gemma 4 E4B Checkpoint)
1. **Architecture & Ecosystem:** `gemma-4-E4B-it` uses `Gemma4ForConditionalGeneration` (`transformers >= 5.5.0`, `Python >= 3.11`). Support automatic loading via `AutoModelForCausalLM` with clean fallback to `AutoModelForMultimodalLM` / `AutoModelForImageTextToText`.
2. **Text-Only LoRA Targeting:** On multimodal checkpoints containing `language_model` + vision/audio towers, target ONLY `language_model` attention/MLP linear projections so zero VRAM/gradients are wasted on vision/audio encoders.
3. **Template-Exact Completion-Only Loss:** Gemma 4's `chat_template.jinja` omits Jinja `{% generation %}` tags, so `assistant_only_loss=True` would fail in TRL. Convert `messages` pairs into exact `(prompt, completion)` splits via `tokenizer.apply_chat_template` and train with `SFTConfig(completion_only_loss=True)`.
4. **Fast Intra-Region GCS Model Loading & Secret Hygiene:** Support local download of `gs://` directory prefixes (or `/gcs/` FUSE) and optional Secret Manager token lookup (`--hf-token-secret`) so raw tokens never appear in job CLI args.
5. **Automated Evaluation:** Evaluate both zero-shot baseline (subset) and post-LoRA exact-match accuracy, non-Pass constructive-bid accuracy, and legal-syntax rate on `val.jsonl`, saving adapter + metrics + `eval_predictions.jsonl` to GCS.
