# Valeurs affichées après terraform apply.

output "front_url" {
  description = "Adresse publique de l'interface."
  value       = google_cloud_run_v2_service.front.uri
}

output "api_url" {
  description = "Adresse de l'API : à passer en NEXT_PUBLIC_API_URL au build du front."
  value       = google_cloud_run_v2_service.api.uri
}

output "registry" {
  description = "Préfixe des images à pousser (docker push <registry>/api:<tag>)."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}
