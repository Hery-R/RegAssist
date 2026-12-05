# Entrées du déploiement Azure ; même logique que infra/gcp.

variable "subscription_id" {
  description = "Abonnement Azure."
  type        = string
}

variable "location" {
  description = "Région : Europe (RGPD)."
  type        = string
  default     = "westeurope"
}

variable "api_image" {
  description = "Image publique de l'API (ex. ghcr.io/<compte>/regassist-api:v1)."
  type        = string
}

variable "front_image" {
  description = "Image publique du front."
  type        = string
}

variable "qdrant_url" {
  description = "Adresse du cluster Qdrant Cloud."
  type        = string
}

variable "llm_api_key" {
  description = "Clé du LLM. sensitive : jamais affichée par plan ou apply."
  type        = string
  sensitive   = true
}

variable "qdrant_api_key" {
  description = "Clé Qdrant Cloud."
  type        = string
  sensitive   = true
}
