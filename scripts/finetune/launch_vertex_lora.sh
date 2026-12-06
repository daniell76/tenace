#!/usr/bin/env bash
# Build the Tenace LoRA trainer image and submit a Vertex AI Custom Training GPU job.
#
# Required env vars:
#   GCP_PROJECT       Target GCP project ID
#   GCS_BUCKET        GCS bucket name (without gs://)
#   AR_REPO           Artifact Registry repo path (e.g. us-central1-docker.pkg.dev/<proj>/tenace-ml)
#   SERVICE_ACCOUNT   Training service account email
#
# Optional env vars:
#   GCP_REGION        Default: us-central1
#   SYSTEM_ID         Default: 21gf_gib
#   BASE_MODEL        Default: google/gemma-3-4b-it
#   MACHINE_TYPE      Default: g2-standard-8
#   ACCELERATOR_TYPE  Default: NVIDIA_L4
#   EPOCHS            Default: 3
#   HF_TOKEN          HuggingFace token for gated open-weight models (e.g. Gemma)

set -euo pipefail

: "${GCP_PROJECT:?Set GCP_PROJECT}"
: "${GCS_BUCKET:?Set GCS_BUCKET}"
: "${AR_REPO:?Set AR_REPO}"
: "${SERVICE_ACCOUNT:?Set SERVICE_ACCOUNT}"

GCP_REGION="${GCP_REGION:-us-central1}"
SYSTEM_ID="${SYSTEM_ID:-21gf_gib}"
BASE_MODEL="${BASE_MODEL:-google/gemma-3-4b-it}"
MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-8}"
ACCELERATOR_TYPE="${ACCELERATOR_TYPE:-NVIDIA_L4}"
EPOCHS="${EPOCHS:-3}"
RUN_TAG="$(date -u +%Y%m%d-%H%M%S)"
IMAGE_URI="${AR_REPO}/tenace-lora-trainer:latest"

echo "==> Building trainer image: ${IMAGE_URI}"
gcloud builds submit \
  --project="${GCP_PROJECT}" \
  --region="${GCP_REGION}" \
  --config="src/tenace/finetune/cloudbuild.train.yaml" \
  --substitutions="_IMAGE_URI=${IMAGE_URI}" \
  .

JOB_NAME="tenace-lora-${SYSTEM_ID}-${RUN_TAG}"
GCS_OUT="gs://${GCS_BUCKET}/adapters/${SYSTEM_ID}/${RUN_TAG}"

ARGS=(
  "--base-model=${BASE_MODEL}"
  "--system-id=${SYSTEM_ID}"
  "--train-jsonl=gs://${GCS_BUCKET}/datasets/${SYSTEM_ID}/train.jsonl"
  "--val-jsonl=gs://${GCS_BUCKET}/datasets/${SYSTEM_ID}/val.jsonl"
  "--epochs=${EPOCHS}"
  "--gcs-output-uri=${GCS_OUT}"
)

ENV_LIST=""
if [[ -n "${HF_TOKEN:-}" ]]; then
  ENV_LIST="HF_TOKEN=${HF_TOKEN}"
fi

WORKER_SPEC="machine-type=${MACHINE_TYPE},accelerator-type=${ACCELERATOR_TYPE},accelerator-count=1,replica-count=1,container-image-uri=${IMAGE_URI}"
if [[ -n "${ENV_LIST}" ]]; then
  WORKER_SPEC="${WORKER_SPEC},env=${ENV_LIST}"
fi

echo "==> Submitting Vertex AI Custom Job: ${JOB_NAME} -> ${GCS_OUT}"
gcloud ai custom-jobs create \
  --project="${GCP_PROJECT}" \
  --region="${GCP_REGION}" \
  --display-name="${JOB_NAME}" \
  --service-account="${SERVICE_ACCOUNT}" \
  --worker-pool-spec="${WORKER_SPEC}" \
  --args="$(IFS=,; echo "${ARGS[*]}")"
