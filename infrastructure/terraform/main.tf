# infrastructure/terraform/main.tf
# GCP infrastructure for GenAI Video Platform
# Provisions: VPC, GKE cluster, GPU node pools, GCS buckets, Cloud SQL, Redis, IAM, WIF

terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
    google-beta = {
      source  = "hashicorp/google-beta"
      version = "~> 5.0"
    }
  }
  backend "gcs" {
    bucket = "genai-video-prod-tf-state"
    prefix = "terraform/state"
  }
}

variable "project_id"          { type = string }
variable "region"              { default = "us-central1" }
variable "zone"                { default = "us-central1-a" }
variable "environment"         { default = "prod" }
variable "gke_master_version"  { default = "1.29" }
variable "cpu_pool_min" {
  type    = number
  default = 2
}
variable "cpu_pool_max" {
  type    = number
  default = 20
}
variable "a100_inf_pool_max" {
  type    = number
  default = 8
}
variable "a100_train_pool_max" {
  type    = number
  default = 4
}
variable "sql_tier"            { default = "db-custom-4-16384" }
variable "redis_memory_gb" {
  type    = number
  default = 8
}
variable "backup_retention" {
  type    = number
  default = 14
}
variable "enable_cloud_armor" {
  type    = bool
  default = true
}
variable "enable_cdn" {
  type    = bool
  default = true
}
variable "tf_state_bucket" {
  type    = string
  default = "genai-video-prod-tf-state"
}
variable "github_repo" {
  type        = string
  description = "GitHub repository in org/repo format for Workload Identity Federation (e.g. acme/genai-video-platform)"
  validation {
    condition     = can(regex("^[^/]+/[^/]+$", var.github_repo)) && var.github_repo != "your-org/genai-video-platform"
    error_message = "github_repo must be set to your actual GitHub org/repo (e.g. kshartul/genai-video-platform). Update the github_repo variable before running terraform apply."
  }
}

locals {
  name_prefix = "genai-video-${var.environment}"
  labels = {
    environment = var.environment
    managed_by  = "terraform"
    project     = "genai-video"
    cost-center = "ml-platform"
  }
}

# ── VPC and Private Networking ────────────────────────────────────────────────
resource "google_compute_network" "vpc" {
  name                    = "${local.name_prefix}-vpc"
  auto_create_subnetworks = false
  project                 = var.project_id
}

resource "google_compute_subnetwork" "gke" {
  name          = "${local.name_prefix}-gke-subnet"
  ip_cidr_range = "10.0.0.0/20"
  region        = var.region
  network       = google_compute_network.vpc.id
  project       = var.project_id

  secondary_ip_range {
    range_name    = "pods"
    ip_cidr_range = "10.4.0.0/14"
  }
  secondary_ip_range {
    range_name    = "services"
    ip_cidr_range = "10.8.0.0/20"
  }
}

resource "google_compute_router" "nat_router" {
  name    = "${local.name_prefix}-nat-router"
  network = google_compute_network.vpc.id
  region  = var.region
  project = var.project_id
}

resource "google_compute_router_nat" "nat" {
  name                               = "${local.name_prefix}-nat"
  router                             = google_compute_router.nat_router.name
  region                             = var.region
  project                            = var.project_id
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "ALL_SUBNETWORKS_ALL_IP_RANGES"
}

resource "google_compute_global_address" "sql_private_ip" {
  name          = "${local.name_prefix}-sql-private-ip"
  purpose       = "VPC_PEERING"
  address_type  = "INTERNAL"
  prefix_length = 16
  network       = google_compute_network.vpc.id
  project       = var.project_id
}

resource "google_service_networking_connection" "sql_vpc_conn" {
  network                 = google_compute_network.vpc.id
  service                 = "servicenetworking.googleapis.com"
  reserved_peering_ranges = [google_compute_global_address.sql_private_ip.name]
}

# ── GKE Cluster ──────────────────────────────────────────────────────────────
resource "google_container_cluster" "main" {
  provider = google-beta
  name     = "${local.name_prefix}-gke"
  location = var.region
  project  = var.project_id

  network    = google_compute_network.vpc.id
  subnetwork = google_compute_subnetwork.gke.id

  remove_default_node_pool = true
  initial_node_count       = 1

  min_master_version = var.gke_master_version

  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }

  ip_allocation_policy {
    cluster_secondary_range_name  = "pods"
    services_secondary_range_name = "services"
  }

  network_policy {
    enabled = true
  }

  private_cluster_config {
    enable_private_nodes    = true
    enable_private_endpoint = false
    master_ipv4_cidr_block  = "172.16.0.0/28"
  }

  release_channel {
    channel = "REGULAR"
  }

  addons_config {
    gce_persistent_disk_csi_driver_config { enabled = true }
    gcp_filestore_csi_driver_config { enabled = true }
  }

  resource_labels = local.labels
}

# ── CPU Node Pool (API + MLOps services) ─────────────────────────────────────
resource "google_container_node_pool" "cpu_nodes" {
  name       = "cpu-pool"
  cluster    = google_container_cluster.main.name
  location   = var.region
  project    = var.project_id
  node_count = var.cpu_pool_min

  autoscaling {
    min_node_count = var.cpu_pool_min
    max_node_count = var.cpu_pool_max
  }

  node_config {
    machine_type = "n2-standard-8"
    disk_size_gb = 100
    disk_type    = "pd-ssd"
    image_type   = "COS_CONTAINERD"

    oauth_scopes = [
      "https://www.googleapis.com/auth/cloud-platform"
    ]

    workload_metadata_config {
      mode = "GKE_METADATA"
    }

    labels = merge(local.labels, { pool = "cpu" })
    tags   = ["genai-video", "cpu-worker"]

    shielded_instance_config {
      enable_secure_boot          = true
      enable_integrity_monitoring = true
    }
  }

  management {
    auto_repair  = true
    auto_upgrade = true
  }
}

# ── A100 40GB Inference Node Pool (Celery GPU workers + Triton) ───────────────
resource "google_container_node_pool" "gpu_inference_nodes" {
  name     = "a100-inference-pool"
  cluster  = google_container_cluster.main.name
  location = var.region
  project  = var.project_id

  autoscaling {
    min_node_count = 0
    max_node_count = var.a100_inf_pool_max
  }

  node_config {
    machine_type = "a2-highgpu-1g"
    disk_size_gb = 200
    disk_type    = "pd-ssd"
    image_type   = "COS_CONTAINERD"

    guest_accelerator {
      type  = "nvidia-tesla-a100"
      count = 1
      gpu_driver_installation_config {
        gpu_driver_version = "LATEST"
      }
    }

    taint {
      key    = "nvidia.com/gpu"
      value  = "present"
      effect = "NO_SCHEDULE"
    }

    oauth_scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    labels       = merge(local.labels, { pool = "gpu-inference" })
    tags         = ["genai-video", "gpu-worker"]
  }

  management {
    auto_repair  = true
    auto_upgrade = true
  }
}

# ── A100 80GB Training Node Pool (LoRA distributed training) ─────────────────
resource "google_container_node_pool" "gpu_training_nodes" {
  name     = "a100-80gb-training-pool"
  cluster  = google_container_cluster.main.name
  location = "${var.region}-a"
  project  = var.project_id

  autoscaling {
    min_node_count = 0
    max_node_count = var.a100_train_pool_max
  }

  node_config {
    machine_type = "a2-ultragpu-8g"
    disk_size_gb = 500
    disk_type    = "pd-ssd"

    guest_accelerator {
      type  = "nvidia-a100-80gb"
      count = 8
      gpu_driver_installation_config {
        gpu_driver_version = "LATEST"
      }
    }

    taint {
      key    = "nvidia.com/gpu"
      value  = "training"
      effect = "NO_SCHEDULE"
    }

    labels = merge(local.labels, { pool = "gpu-training" })
  }
}

# ── GCS Buckets ──────────────────────────────────────────────────────────────
resource "google_storage_bucket" "raw_video" {
  name          = "${local.name_prefix}-raw"
  location      = var.region
  project       = var.project_id
  force_destroy = false

  versioning { enabled = true }
  uniform_bucket_level_access = true

  lifecycle_rule {
    action {
      type          = "SetStorageClass"
      storage_class = "NEARLINE"
    }
    condition {
      age = 30
    }
  }
  lifecycle_rule {
    action { type = "Delete" }
    condition { age = 365 }
  }

  labels = local.labels
}

resource "google_storage_bucket" "processed_video" {
  name     = "${local.name_prefix}-processed"
  location = var.region
  project  = var.project_id

  uniform_bucket_level_access = true

  cors {
    origin          = ["*"]
    method          = ["GET"]
    response_header = ["Content-Type"]
    max_age_seconds = 3600
  }

  lifecycle_rule {
    action { type = "Delete" }
    condition { age = 90 }
  }

  labels = local.labels
}

resource "google_storage_bucket" "models" {
  name     = "${local.name_prefix}-models"
  location = var.region
  project  = var.project_id

  versioning { enabled = true }
  uniform_bucket_level_access = true

  labels = local.labels
}

resource "google_storage_bucket" "backups" {
  name          = "${local.name_prefix}-backups"
  location      = var.region
  project       = var.project_id
  storage_class = "NEARLINE"

  lifecycle_rule {
    action { type = "Delete" }
    condition { age = 90 }
  }

  labels = local.labels
}

# ── Cloud SQL (PostgreSQL 15) ────────────────────────────────────────────────
resource "google_sql_database_instance" "main" {
  name             = "${local.name_prefix}-postgres"
  database_version = "POSTGRES_15"
  region           = var.region
  project          = var.project_id

  depends_on = [google_service_networking_connection.sql_vpc_conn]

  settings {
    tier              = var.sql_tier
    availability_type = "REGIONAL"

    backup_configuration {
      enabled                        = true
      point_in_time_recovery_enabled = true
      start_time                     = "02:00"
      backup_retention_settings {
        retained_backups = var.backup_retention
      }
    }

    ip_configuration {
      ipv4_enabled    = false
      private_network = google_compute_network.vpc.id
    }

    disk_autoresize       = true
    disk_autoresize_limit = 500

    database_flags {
      name  = "max_connections"
      value = "200"
    }
  }

  deletion_protection = true
}

resource "google_sql_database" "genai" {
  name     = "genai_video"
  instance = google_sql_database_instance.main.name
}

# ── Redis (Memorystore) ───────────────────────────────────────────────────────
resource "google_redis_instance" "cache" {
  name           = "${local.name_prefix}-redis"
  tier           = "STANDARD_HA"
  memory_size_gb = var.redis_memory_gb
  region         = var.region
  project        = var.project_id

  redis_version           = "REDIS_7_0"
  auth_enabled            = true
  transit_encryption_mode = "SERVER_AUTHENTICATION"
  connect_mode            = "PRIVATE_SERVICE_ACCESS"

  labels = local.labels
}

# ── IAM Service Accounts ─────────────────────────────────────────────────────
resource "google_service_account" "api" {
  account_id   = "genai-api"
  display_name = "GenAI Video API"
  project      = var.project_id
}

resource "google_service_account" "worker" {
  account_id   = "genai-worker"
  display_name = "GenAI Video Worker"
  project      = var.project_id
}

resource "google_service_account" "terraform" {
  account_id   = "genai-terraform"
  display_name = "GenAI Video Terraform"
  project      = var.project_id
}

resource "google_service_account" "cloudbuild" {
  account_id   = "genai-cloudbuild"
  display_name = "GenAI Video CloudBuild"
  project      = var.project_id
}

# ── IAM Role Bindings: API SA ─────────────────────────────────────────────────
resource "google_project_iam_member" "api_secret_accessor" {
  project = var.project_id
  role    = "roles/secretmanager.secretAccessor"
  member  = "serviceAccount:${google_service_account.api.email}"
}

resource "google_project_iam_member" "api_storage_creator" {
  project = var.project_id
  role    = "roles/storage.objectCreator"
  member  = "serviceAccount:${google_service_account.api.email}"
}

resource "google_project_iam_member" "api_storage_viewer" {
  project = var.project_id
  role    = "roles/storage.objectViewer"
  member  = "serviceAccount:${google_service_account.api.email}"
}

# ── IAM Role Bindings: Worker SA ──────────────────────────────────────────────
resource "google_storage_bucket_iam_member" "worker_models_admin" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.worker.email}"
}

resource "google_project_iam_member" "worker_secret_accessor" {
  project = var.project_id
  role    = "roles/secretmanager.secretAccessor"
  member  = "serviceAccount:${google_service_account.worker.email}"
}

resource "google_project_iam_member" "worker_ml_developer" {
  project = var.project_id
  role    = "roles/ml.developer"
  member  = "serviceAccount:${google_service_account.worker.email}"
}

resource "google_project_iam_member" "worker_ar_reader" {
  project = var.project_id
  role    = "roles/artifactregistry.reader"
  member  = "serviceAccount:${google_service_account.worker.email}"
}

# ── IAM Role Bindings: Terraform SA (CI only) ─────────────────────────────────
resource "google_project_iam_member" "terraform_container_admin" {
  project = var.project_id
  role    = "roles/container.admin"
  member  = "serviceAccount:${google_service_account.terraform.email}"
}

resource "google_project_iam_member" "terraform_compute_admin" {
  project = var.project_id
  role    = "roles/compute.admin"
  member  = "serviceAccount:${google_service_account.terraform.email}"
}

resource "google_project_iam_member" "terraform_cloudsql_admin" {
  project = var.project_id
  role    = "roles/cloudsql.admin"
  member  = "serviceAccount:${google_service_account.terraform.email}"
}

resource "google_project_iam_member" "terraform_redis_admin" {
  project = var.project_id
  role    = "roles/redis.admin"
  member  = "serviceAccount:${google_service_account.terraform.email}"
}

# ── IAM Role Bindings: Cloud Build SA ────────────────────────────────────────
resource "google_project_iam_member" "cloudbuild_ar_writer" {
  project = var.project_id
  role    = "roles/artifactregistry.writer"
  member  = "serviceAccount:${google_service_account.cloudbuild.email}"
}

resource "google_project_iam_member" "cloudbuild_container_developer" {
  project = var.project_id
  role    = "roles/container.developer"
  member  = "serviceAccount:${google_service_account.cloudbuild.email}"
}

resource "google_project_iam_member" "cloudbuild_sa_token_creator" {
  project = var.project_id
  role    = "roles/iam.serviceAccountTokenCreator"
  member  = "serviceAccount:${google_service_account.cloudbuild.email}"
}

# ── Workload Identity Federation for GitHub Actions ───────────────────────────
resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github-actions-pool"
  display_name              = "GitHub Actions Pool"
  project                   = var.project_id
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github-provider"
  project                            = var.project_id

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }

  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
  }

  attribute_condition = "assertion.repository == '${var.github_repo}'"
}

resource "google_service_account_iam_member" "github_wi" {
  service_account_id = google_service_account.terraform.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository/${var.github_repo}"
  depends_on         = [google_iam_workload_identity_pool_provider.github]
}

# ── Outputs ──────────────────────────────────────────────────────────────────
output "gke_cluster_name"      { value = google_container_cluster.main.name }
output "gke_cluster_endpoint" {
  value     = google_container_cluster.main.endpoint
  sensitive = true
}
output "raw_bucket_name"       { value = google_storage_bucket.raw_video.name }
output "models_bucket_name"    { value = google_storage_bucket.models.name }
output "processed_bucket_name" { value = google_storage_bucket.processed_video.name }
output "backups_bucket_name"   { value = google_storage_bucket.backups.name }
output "redis_host" {
  value     = google_redis_instance.cache.host
  sensitive = true
}
output "postgres_connection" {
  value     = google_sql_database_instance.main.connection_name
  sensitive = true
}
output "sa_api_email"        { value = google_service_account.api.email }
output "sa_worker_email"     { value = google_service_account.worker.email }
output "sa_terraform_email"  { value = google_service_account.terraform.email }
output "sa_cloudbuild_email" { value = google_service_account.cloudbuild.email }
output "wif_provider_name"   { value = google_iam_workload_identity_pool_provider.github.name }
output "vpc_network_name"    { value = google_compute_network.vpc.name }
