# Conductor Plan: Pass Logit-Bias Calibration & Natural-Pass Run 4 (`v0.7.12`)

## 1. Natural-Pass `21gf_gib_v4` Dataset
- Reuse `tenace.finetune.dataset` with `--cc-filter 21GF-GIB --prompt-version v2 --exclude-player Tenace --dedup-mode consensus --max-pass-ratio 0.68 --max-train-examples 160000`, keeping the exact same unseen Brill validation split (`brill_20261206` + `brill_20261207` emails covering `2026-12-05` + `2026-12-06` tournaments, `2,308` turns, deal keys strictly excluded from train).
- Adds `51.2k` constructive non-Pass turns alongside `108.8k` Pass turns (`68.0%` Pass vs `70.4%` in real Brill deals) to remove the ~6:1 overbid bias observed in `v3` (`38%` Pass).

## 2. Exact First-Step `Pass` Logit-Bias Sweep & Inference Bias (`src/tenace/finetune/eval_duplicate.py`)
- Add pure helpers:
  - `resolve_pass_token_ids(tokenizer)` returning deduplicated step-0 token IDs for `"Pass"` and `" Pass"`.
  - `sweep_pass_logit_biases(records, biases)` performing exact step-0 greedy bias re-scoring for non-negative biases given `(target, base_prediction, best_pass_logit, best_other_logit)` and reporting `exact_match`, `non_pass_exact_match`, `pass_exact_match`, `miss_tgt_pass`, and `miss_pred_pass`.
  - `select_best_pass_bias(sweep_rows)` picking the row maximizing `exact_match` (tie-breaking on smallest `abs(miss_tgt_pass - miss_pred_pass)`, then smallest `abs(bias)`).
  - `apply_step0_token_bias(scores, *, token_ids, bias)` returning biased logits without mutating input.
- Add CLI flags `--pass-logit-bias`, `--opponent-pass-logit-bias`, `--sweep-val-jsonl`, `--sweep-biases`, `--sweep-batch-size`, and `--auto-select-bias`.
- Save `pass_bias_sweep.json` (and optionally run the 32-board duplicate IMP H2H using the selected bias in the same job).

## 3. Vertex AI Launches (Async)
- **Calibration sweep + 32-board H2H (`1× A100`):** Sweep `0.0..4.0` (step `0.25`) on Run 3a over the `2,308` Brill val turns, auto-select optimal `Pass` bias, and immediately play 32 duplicate boards vs Run 2 (`seed=7001`, `--dds-worlds=2`).
- **Run 4 (`gemma-4-E4B-it`, `1× A100`):** Train QLoRA `r=32, alpha=64` for `1.0` epoch on the `160,000`-turn natural-Pass `21gf_gib_v4` dataset (`batch=16, grad_accum=1, max_seq_len=256, baseline_eval_samples=0, progress_every_steps=50, gcs_checkpoint_steps=2000`).
