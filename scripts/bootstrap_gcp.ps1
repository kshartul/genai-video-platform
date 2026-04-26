# scripts/bootstrap_gcp.ps1
#
# One-time GCP project bootstrap for Windows PowerShell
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
#   - Google Cloud SDK  : https://cloud.google.com/sdk/docs/install#windows
#   - Terraform >= 1.7  : https://developer.hashicorp.com/terraform/downloads
#   - Git               : https://git-scm.com/download/win
#
# Usage:
#   $env:PROJECT_ID      = "genai-video-prod"
#   $env:BILLING_ACCOUNT = "XXXXXX-XXXXXX-XXXXXX"   # gcloud billing accounts list
#   .\scripts\bootstrap_gcp.ps1

Set-StrictMode -Version Latest
# Keep ErrorActionPreference at Continue — Stop causes PS 5.1 to throw on any
# stderr line from native executables (gcloud/gsutil write info to stderr).
$ErrorActionPreference = "Continue"

# ── Validate required environment variables ───────────────────────────────────
if ([string]::IsNullOrWhiteSpace($env:PROJECT_ID)) {
    Write-Host "ERROR: PROJECT_ID is not set." -ForegroundColor Red
    Write-Host "  Run: `$env:PROJECT_ID = 'your-project-id'" -ForegroundColor Red
    exit 1
}
if ([string]::IsNullOrWhiteSpace($env:BILLING_ACCOUNT)) {
    Write-Host "ERROR: BILLING_ACCOUNT is not set." -ForegroundColor Red
    Write-Host "  Run: gcloud billing accounts list" -ForegroundColor Red
    Write-Host "  Then: `$env:BILLING_ACCOUNT = 'XXXXXX-XXXXXX-XXXXXX'" -ForegroundColor Red
    exit 1
}

$REGION    = "us-central1"
$ZONE      = "us-central1-a"
$TF_BUCKET = "$($env:PROJECT_ID)-tf-state"
$AR_REPO   = "genai-video"

Write-Host ""
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "  GenAI Video Platform -- GCP Bootstrap (Windows)" -ForegroundColor Cyan
Write-Host "  Project : $($env:PROJECT_ID)" -ForegroundColor Cyan
Write-Host "  Billing : $($env:BILLING_ACCOUNT)" -ForegroundColor Cyan
Write-Host "  Region  : $REGION" -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host ""

# ── Helper: run gcloud, print stderr as plain text, exit on failure ───────────
# No param() block so $args is the automatic array of all positional arguments.
# $ErrorActionPreference is temporarily set to Continue inside so that PS 5.1
# does not throw on stderr ErrorRecord objects produced by 2>&1.
# $LASTEXITCODE is captured immediately after the pipeline before anything resets it.
function Invoke-Gcloud {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & gcloud @args 2>&1 | ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) {
            Write-Host $_.Exception.Message
        } else {
            Write-Host $_
        }
    }
    $ec = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($ec -ne 0) {
        Write-Host "ERROR: gcloud $($args -join ' ') failed (exit $ec)" -ForegroundColor Red
        exit $ec
    }
}

# ── Helper: same wrapper for gsutil ──────────────────────────────────────────
function Invoke-Gsutil {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & gsutil @args 2>&1 | ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) {
            Write-Host $_.Exception.Message
        } else {
            Write-Host $_
        }
    }
    $ec = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($ec -ne 0) {
        Write-Host "ERROR: gsutil $($args -join ' ') failed (exit $ec)" -ForegroundColor Red
        exit $ec
    }
}

# ── Helper: test existence without aborting on non-zero exit ─────────────────
function Test-Gcloud {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & gcloud @args 2>&1 | Out-Null
    $ec = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return ($ec -eq 0)
}

function Test-Gsutil {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & gsutil @args 2>&1 | Out-Null
    $ec = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return ($ec -eq 0)
}

# ── Step 0: Authenticate ──────────────────────────────────────────────────────
Write-Host "[0/5] Authenticating with GCP..." -ForegroundColor Yellow
Write-Host "      Opening browser for login. If the browser does not open," -ForegroundColor Gray
Write-Host "      copy the URL printed below and paste it into your browser." -ForegroundColor Gray
Write-Host "      Then paste the verification code back here." -ForegroundColor Gray
Write-Host ""

# --no-launch-browser avoids the localhost:8085 redirect issue on Windows.
# gcloud prints a URL; you approve in browser and paste the code back.
Invoke-Gcloud auth login --no-launch-browser
Invoke-Gcloud auth application-default login --no-launch-browser
Write-Host ""
Write-Host "      Authentication complete." -ForegroundColor Green

# ── Step 1: Create project and link billing ───────────────────────────────────
Write-Host ""
Write-Host "[1/5] Creating project '$($env:PROJECT_ID)'..." -ForegroundColor Yellow

if (Test-Gcloud projects describe $env:PROJECT_ID) {
    Write-Host "      Project already exists -- skipping creation." -ForegroundColor DarkYellow
} else {
    Invoke-Gcloud projects create $env:PROJECT_ID "--name=GenAI Video Platform"
    Write-Host "      Project created." -ForegroundColor Green
}

Invoke-Gcloud config set project $env:PROJECT_ID
Invoke-Gcloud billing projects link $env:PROJECT_ID "--billing-account=$($env:BILLING_ACCOUNT)"
Invoke-Gcloud config set compute/region $REGION
Invoke-Gcloud config set compute/zone $ZONE
Write-Host "      Billing linked. Default region/zone set." -ForegroundColor Green

# ── Step 2: Enable required APIs ─────────────────────────────────────────────
Write-Host ""
Write-Host "[2/5] Enabling required GCP APIs (this may take 2-3 min)..." -ForegroundColor Yellow

$APIS = @(
    "container.googleapis.com"
    "compute.googleapis.com"
    "cloudbuild.googleapis.com"
    "artifactregistry.googleapis.com"
    "sqladmin.googleapis.com"
    "redis.googleapis.com"
    "storage.googleapis.com"
    "secretmanager.googleapis.com"
    "cloudresourcemanager.googleapis.com"
    "iam.googleapis.com"
    "servicenetworking.googleapis.com"
    "monitoring.googleapis.com"
    "logging.googleapis.com"
    "cloudtrace.googleapis.com"
    "iamcredentials.googleapis.com"
    "certificatemanager.googleapis.com"
)

Invoke-Gcloud services enable @APIS
Write-Host "      All APIs enabled." -ForegroundColor Green

# ── Step 3: Create Terraform state bucket ────────────────────────────────────
Write-Host ""
Write-Host "[3/5] Creating Terraform state bucket 'gs://$TF_BUCKET'..." -ForegroundColor Yellow

if (Test-Gsutil ls "gs://$TF_BUCKET") {
    Write-Host "      Bucket already exists -- skipping creation." -ForegroundColor DarkYellow
} else {
    Invoke-Gsutil mb -l $REGION "gs://$TF_BUCKET"
    Write-Host "      Bucket created." -ForegroundColor Green
}

Invoke-Gsutil versioning set on "gs://$TF_BUCKET"
Write-Host "      Versioning enabled on state bucket." -ForegroundColor Green

# ── Step 4: Create Artifact Registry repository ───────────────────────────────
Write-Host ""
Write-Host "[4/5] Creating Artifact Registry repository '$AR_REPO'..." -ForegroundColor Yellow

if (Test-Gcloud artifacts repositories describe $AR_REPO "--location=$REGION") {
    Write-Host "      Repository already exists -- skipping creation." -ForegroundColor DarkYellow
} else {
    Invoke-Gcloud artifacts repositories create $AR_REPO `
        --repository-format=docker `
        "--location=$REGION" `
        "--description=GenAI Video Platform container images"
    Write-Host "      Artifact Registry repository created." -ForegroundColor Green
}

Invoke-Gcloud auth configure-docker "$REGION-docker.pkg.dev" --quiet
Write-Host "      Docker credential helper configured for $REGION-docker.pkg.dev." -ForegroundColor Green

# ── Step 5: Verify bootstrap ─────────────────────────────────────────────────
Write-Host ""
Write-Host "[5/5] Verifying bootstrap..." -ForegroundColor Yellow

$criticalApis = @(
    "container.googleapis.com"
    "artifactregistry.googleapis.com"
    "secretmanager.googleapis.com"
    "servicenetworking.googleapis.com"
)
$enabledCount = 0
foreach ($api in $criticalApis) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $result = & gcloud services list --enabled "--filter=config.name:$api" --format="value(config.name)" 2>$null
    $ErrorActionPreference = $prev
    if ($result -match $api) { $enabledCount++ }
}

if ($enabledCount -eq 4) {
    Write-Host "      OK  All 4 critical APIs confirmed enabled." -ForegroundColor Green
} else {
    Write-Host "      WARN  Only $enabledCount/4 critical APIs confirmed." -ForegroundColor Yellow
    Write-Host "            Run: gcloud services list --enabled" -ForegroundColor Yellow
}

$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$versioning = & gsutil versioning get "gs://$TF_BUCKET" 2>$null
$ErrorActionPreference = $prev
if ($versioning -match "Enabled") {
    Write-Host "      OK  Terraform state bucket versioning confirmed." -ForegroundColor Green
} else {
    Write-Host "      WARN  Could not confirm bucket versioning." -ForegroundColor Yellow
}

# ── Summary ───────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "  Bootstrap complete. Next steps:" -ForegroundColor Cyan
Write-Host ""
Write-Host "  1. Edit infrastructure/terraform/main.tf line 65:" -ForegroundColor White
Write-Host "     Set github_repo = `"your-org/your-repo`"" -ForegroundColor White
Write-Host ""
Write-Host "  2. Add GitHub repository secrets (Settings > Secrets):" -ForegroundColor White
Write-Host "     GCP_PROJECT_ID      = $($env:PROJECT_ID)" -ForegroundColor White
Write-Host "     TF_STATE_BUCKET     = $TF_BUCKET" -ForegroundColor White
Write-Host "     WIF_PROVIDER        = (after first terraform apply)" -ForegroundColor White
Write-Host "     WIF_SERVICE_ACCOUNT = (after first terraform apply)" -ForegroundColor White
Write-Host "     JWT_SECRET_KEY      = (openssl rand -hex 32)" -ForegroundColor White
Write-Host "     WANDB_API_KEY       = (from wandb.ai)" -ForegroundColor White
Write-Host "     GRAFANA_ADMIN_PASSWORD = (strong password)" -ForegroundColor White
Write-Host "     PROD_API_KEY        = (post-deploy eval key)" -ForegroundColor White
Write-Host ""
Write-Host "  3. Bootstrap WIF (first Terraform run -- one time only):" -ForegroundColor White
Write-Host "     cd infrastructure\terraform" -ForegroundColor White
Write-Host "     terraform init ``" -ForegroundColor White
Write-Host "       -backend-config=`"bucket=$TF_BUCKET`" ``" -ForegroundColor White
Write-Host "       -backend-config=`"prefix=terraform/state`"" -ForegroundColor White
Write-Host "     terraform apply ``" -ForegroundColor White
Write-Host "       -var=`"project_id=$($env:PROJECT_ID)`" ``" -ForegroundColor White
Write-Host "       -var=`"github_repo=your-org/your-repo`"" -ForegroundColor White
Write-Host ""
Write-Host "  4. After terraform apply, copy WIF outputs to GitHub secrets:" -ForegroundColor White
Write-Host "     terraform output wif_provider_name  -> WIF_PROVIDER" -ForegroundColor White
Write-Host "     terraform output sa_terraform_email -> WIF_SERVICE_ACCOUNT" -ForegroundColor White
Write-Host ""
Write-Host "  5. Push to main -- GitHub Actions takes over from here." -ForegroundColor White
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host ""
