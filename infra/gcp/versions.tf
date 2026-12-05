# Versions de Terraform et du provider Google (épinglées : un plan reproductible).
terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0" # 6.x seulement : pas de rupture surprise en 7.0
    }
  }
  # État local par défaut. En équipe : backend "gcs" (un bucket), avec verrou.
}

provider "google" {
  project = var.project_id
  region  = var.region
}
