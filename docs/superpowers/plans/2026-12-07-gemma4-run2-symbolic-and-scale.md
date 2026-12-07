# Conductor Plan: Gemma 4 E4B `21gf_gib` QLoRA Run 2 — Symbolic Hand Features, Class Balance & 10× Scale (`v0.7.8`)

## Diagnosis From Run 1 (`2026-12-07`, `68.6%` overall / `15.6%` non-Pass)
Run 1 error analysis on `690` held-out unseen-deal turns revealed two dominant failure modes:
1. **Opaque PBN dot-strings (`54` wrong-suit errors vs. `1` wrong-level error):** Raw `HAND:A2..AKQT5.AK9876` obscures suit counts, voids (`..`), and HCP from the 4B BPE tokenizer.
2. **Severe Pass dominance & small training set (`248` deals, `71%` Pass):** `84/218` (`38.5%`) constructive bids were predicted as `Pass`, with only `1,893` constructive training turns spread across `37` calls.

## Run 2 Upgrades (`src/tenace/finetune/dataset.py`)
1. **Deterministic Symbolic Prompt (`prompt_version="v2"` — preserving `"v1"` backward compatibility):**
   - Compute exact `HCP`, `SHAPE` (`s-h-d-c`), labeled suits with lengths (`S(2):A2 H(0):- D(5):AKQT5 C(6):AK9876`), `LAST:<highest_non_pass_call>` (or `NONE`), and `PRT:<last_partner_call>` (or `NONE`) in `<0.1 ms` Python.
2. **Training Class Rebalancing (`rebalance_examples`):**
   - Cap `Pass` turns to `max_pass_ratio=0.38` **only on the training split** while keeping the validation split 100% un-rebalanced on real tournament deals (`brill_20261130` → `brill_20261207`, zero deal leakage) for honest apples-to-apples comparison.
3. **10× Dataset Scale (~50,000–60,000 balanced `21gf_gib` training turns):**
   - Combine 8 days of Brill field PBNs (train deals only) with open-source `21GF-GIB` / `BasicGIB 2/1` PBNs (`GIB`, `GIB-filtered`, and `bba-filtered` `21GF-GIB` scenario deals), strictly holding out unseen Brill tournament deals as `val.jsonl`.
4. **Vertex AI Training (`1× A100`, `us-central1`):**
   - Train `gemma-4-E4B-it` QLoRA (`r=32, lora_alpha=64`, `epochs=2`, `batch_size=8, grad_accum=2`, `lr=2e-4`) in background on the ML experiment project, automatically evaluating zero-shot vs post-LoRA exact-match & non-Pass accuracy on the held-out Brill validation set.
