#!/usr/bin/env bash
# Deploy a vLLM multi-LoRA GPU inference service on Cloud Run (1x NVIDIA L4).
# Each bidding system (21gf_gib, ccba, sayc, precision) is hot-loaded as a LoRA adapter
# on top of a single shared open-weight base model.
#
# Required env vars:
#   GCP_PROJECT       Target GCP project ID
#   GCS_BUCKET        GCS bucket holding trained adapters under adapters/<system>/<run>
#   ADAPTER_21GF_PATH Relative path inside GCS_BUCKET (e.g. adapters/21gf_gib/20261206-150000)
#   SERVICE_ACCOUNT   Runtime service account email with GCS read access
#
# Optional env vars:
#   GCP_REGION        Default: us-central1
#   SERVICE_NAME      Default: tenace-lora-serve
#   BASE_MODEL        Default: google/gemma-3-4b-it
#   VLLM_IMAGE        Default: vllm/vllm-openai:latest
#   HF_TOKEN_SECRET   Optional Secret Manager secret name for HF_TOKEN

set -euo pipefail

: "${GCP_PROJECT:?Set GCP_PROJECT}"
: "${GCS_BUCKET:?Set GCS_BUCKET}"
: "${ADAPTER_21GF_PATH:?Set ADAPTER_21GF_PATH}"
: "${SERVICE_ACCOUNT:?Set SERVICE_ACCOUNT}"

GCP_REGION="${GCP_REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-tenace-lora-serve}"
BASE_MODEL="${BASE_MODEL:-google/gemma-3-4b-it}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"

LORA_MODULES="21gf_gib=/mnt/models/${ADAPTER_21GF_PATH}"
if [[ -n "${ADAPTER_CCBA_PATH:-}" ]]; then
  LORA_MODULES="${LORA_MODULES},ccba=/mnt/models/${ADAPTER_CCBA_PATH}"
fi

EXTRA_FLAGS=()
if [[ -n "${HF_TOKEN_SECRET:-}" ]]; then
  EXTRA_FLAGS+=(--set-secrets="HF_TOKEN=${HF_TOKEN_SECRET}:latest")
fi

echo "==> Deploying multi-LoRA vLLM service ${SERVICE_NAME} on Cloud Run L4..."
gcloud run deploy "${SERVICE_NAME}" \
  --project="${GCP_PROJECT}" \
  --region="${GCP_REGION}" \
  --image="${VLLM_IMAGE}" \
  --service-account="${SERVICE_ACCOUNT}" \
  --port=8000 \
  --cpu=4 \
  --memory=16Gi \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --no-cpu-throttling \
  --max-instances=2 \
  --min-instances=0 \
  --timeout=120 \
  --add-volume="name=models,type=cloud-storage,bucket=${GCS_BUCKET},readonly=true" \
  --add-volume-mount="volume=models,mount-path=/mnt/models" \
  --args="--model,${BASE_MODEL},--port,8000,--max-model-len,1024,--enable-lora,--max-lora-rank,32,--lora-modules,${LORA_MODULES}" \
  "${EXTRA_FLAGS[@]}"
