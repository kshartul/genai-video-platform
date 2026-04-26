#!/usr/bin/env bash
# scripts/bootstrap_gcp.sh
#
# One-time GCP project bootstrap for Linux / macOS / WSL
# Run ONCE as project owner before pushing to GitHub / running Terraform.
#
# Covers Phase 1 of the deployment guide:
#   1. Authenticate with GCP
#   2. Create project and link billing
#   3. Enable required APIs
#   4. Create Terraform state bucket
#   5. Create Artifact Registry repository
#
# Prerequisites (install before running):
#   - Google Cloud SDK  : https://cloud.google.com/sdk/docs/install
#   - Terraform >= 1.7  : https://developer.hashicorp.com/terraform/downloads
#   - Git               : https://git-scm.com/downloads
#
# Usage:
#   export PROJECT_ID=genai-video-prod
#   export BILLING_ACCOUNT=XXXXXX-XXXXXX-XXXXXX   # gcloud billing accounts list
#   bash scripts/bootstrap_gcp.sh

set -euo pipefail

# ── Validate required env vars ────────────────────────────────────────────────
: "${PROJECT_ID:?ERROR: PROJECT_ID is not set. Run: export PROJECT_ID=your-project-id}"
: "${BILLING_ACCOUNT:?ERROR: BILLING_ACCOUNT is not set. Run: gcloud billing accounts list}"

REGION="us-central1"
ZONE="us-central1-a"
TF_BUCKET="${PROJECT_ID}-tf-state"
AR_REPO="genai-video"

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  GenAI Video Platform — GCP Bootstrap (Linux/macOS)"
echo "  Project : ${PROJECT_ID}"
echo "  Billing : ${BILLING_ACCOUNT}"
echo "  Region  : ${REGION}"
echo "═══════════════════════════════════════════════════════"
echo ""

# ── Step 0: Authenticate ──────────────────────────────────────────────────────
echo "▶  [0/5] Authenticating with GCP..."
gcloud auth login --quiet
gcloud auth application-default login --quiet
echo "   Authentication complete."

# ── Step 1: Create project and link billing ───────────────────────────────────
echo ""
echo "▶  [1/5] Creating project '${PROJECT_ID}'..."

if gcloud projects describe "${PROJECT_ID}" &>/dev/null; then
  echo "   Project '${PROJECT_ID}' already exists — skipping creation."
else
  gcloud projects create "${PROJECT_ID}" --name='GenAI Video Platform'
  echo "   Project created."
fi

gcloud config set project "${PROJECT_ID}"
gcloud billing projects link "${PROJECT_ID}" --billing-account="${BILLING_ACCOUNT}"
gcloud config set compute/region "${REGION}"
gcloud config set compute/zone "${ZONE}"
echo "   Billing linked. Default region/zone set."

# ── Step 2: Enable required APIs ─────────────────────────────────────────────
echo ""
echo "▶  [2/5] Enabling required GCP APIs (this may take 2-3 min)..."

gcloud services enable \
  container.googleapis.com \
  compute.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  sqladmin.googleapis.com \
  redis.googleapis.com \
  storage.googleapis.com \
  secretmanager.googleapis.com \
  cloudresourcemanager.googleapis.com \
  iam.googleapis.com \
  servicenetworking.googleapis.com \
  monitoring.googleapis.com \
  logging.googleapis.com \
  cloudtrace.googleapis.com \
  iamcredentials.googleapis.com \
  certificatemanager.googleapis.com

echo "   All APIs enabled."

# ── Step 3: Create Terraform state bucket ────────────────────────────────────
echo ""
echo "▶  [3/5] Creating Terraform state bucket 'gs://${TF_BUCKET}'..."

if gsutil ls "gs://${TF_BUCKET}" &>/dev/null; then
  echo "   Bucket already exists — skipping creation."
else
  gsutil mb -l "${REGION}" "gs://${TF_BUCKET}"
  echo "   Bucket created."
fi

gsutil versioning set on "gs://${TF_BUCKET}"
echo "   Versioning enabled on state bucket."

# ── Step 4: Create Artifact Registry repository ───────────────────────────────
echo ""
echo "▶  [4/5] Creating Artifact Registry repository '${AR_REPO}'..."

if gcloud artifacts repositories describe "${AR_REPO}" \
    --location="${REGION}" &>/dev/null 2>&1; then
  echo "   Repository already exists — skipping creation."
else
  gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="GenAI Video Platform container images"
  echo "   Artifact Registry repository created."
fi

gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
echo "   Docker credential helper configured for ${REGION}-docker.pkg.dev."

# ── Step 5: Verify bootstrap ─────────────────────────────────────────────────
echo ""
echo "▶  [5/5] Verifying bootstrap..."

CRITICAL_APIS=(
  "container.googleapis.com"
  "artifactregistry.googleapis.com"
  "secretmanager.googleapis.com"
  "servicenetworking.googleapis.com"
)
ENABLED_COUNT=0
for API in "${CRITICAL_APIS[@]}"; do
  if gcloud services list --enabled --filter="config.name:${API}" \
      --format="value(config.name)" | grep -q "${API}"; then
    ENABLED_COUNT=$((ENABLED_COUNT + 1))
  fi
done

if [ "${ENABLED_COUNT}" -eq 4 ]; then
  echo "   ✔  All 4 critical APIs confirmed enabled."
else
  echo "   ⚠  Only ${ENABLED_COUNT}/4 critical APIs confirmed — run: gcloud services list --enabled"
fi

BUCKET_VERSIONING=$(gsutil versioning get "gs://${TF_BUCKET}" 2>/dev/null || echo "error")
if echo "${BUCKET_VERSIONING}" | grep -q "Enabled"; then
  echo "   ✔  Terraform state bucket versioning confirmed."
else
  echo "   ⚠  Could not confirm bucket versioning."
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════"
echo "  Bootstrap complete. Next steps:"
echo ""
echo "  1. Edit infrastructure/terraform/main.tf line 65:"
echo "     Set github_repo = \"your-org/your-repo\""
echo ""
echo "  2. Add GitHub repository secrets (Settings > Secrets):"
echo "     GCP_PROJECT_ID      = ${PROJECT_ID}"
echo "     TF_STATE_BUCKET     = ${TF_BUCKET}"
echo "     WIF_PROVIDER        = (after first terraform apply)"
echo "     WIF_SERVICE_ACCOUNT = (after first terraform apply)"
echo "     JWT_SECRET_KEY      = \$(openssl rand -hex 32)"
echo "     WANDB_API_KEY       = (from wandb.ai)"
echo "     GRAFANA_ADMIN_PASSWORD = (strong password)"
echo "     PROD_API_KEY        = (post-deploy eval key)"
echo ""
echo "  3. Bootstrap WIF (first Terraform run — one time only):"
echo "     cd infrastructure/terraform"
echo "     terraform init \\"
echo "       -backend-config=\"bucket=${TF_BUCKET}\" \\"
echo "       -backend-config=\"prefix=terraform/state\""
echo "     terraform apply \\"
echo "       -var=\"project_id=${PROJECT_ID}\" \\"
echo "       -var=\"github_repo=your-org/your-repo\""
echo ""
echo "  4. After terraform apply, copy WIF outputs to GitHub secrets:"
echo "     terraform output wif_provider_name  -> WIF_PROVIDER"
echo "     terraform output sa_terraform_email -> WIF_SERVICE_ACCOUNT"
echo ""
echo "  5. Push to main — GitHub Actions takes over from here."
echo "═══════════════════════════════════════════════════════"
echo ""
