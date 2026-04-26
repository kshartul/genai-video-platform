terraform {
backend "gcs" {
bucket = "genai-video-prod-tf-state"
prefix = "terraform/state"
}
}