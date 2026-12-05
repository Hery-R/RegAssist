# Entrées du déploiement ; valeurs dans terraform.tfvars (non commité), voir l'exemple.

variable "project_id" {
  description = "Projet GCP qui accueille RegAssist."
  type        = string
}

variable "region" {
  description = "Région : Europe, pour garder les données dans l'UE (RGPD)."
  type        = string
  default     = "europe-west1"
}

variable "api_image" {
  description = "Image de l'API, ex. europe-west1-docker.pkg.dev/<projet>/regassist/api:<tag>."
  type        = string
}

variable "front_image" {
  description = "Image du front (construite avec NEXT_PUBLIC_API_URL = l'URL de l'API)."
  type        = string
}

variable "qdrant_url" {
  description = "Adresse du cluster Qdrant Cloud (la clé est dans Secret Manager)."
  type        = string
}

variable "langfuse_public_key" {
  description = "Clé publique Langfuse ; vide = traçage coupé (et pas de secret Langfuse lu)."
  type        = string
  default     = ""
}

variable "api_min_instances" {
  description = "0 = coût nul au repos mais ~40 s au premier appel ; 1 = toujours prête."
  type        = number
  default     = 0
}

variable "deletion_protection" {
  description = "Empêche terraform destroy de supprimer les services (true en production)."
  type        = bool
  default     = false
}
