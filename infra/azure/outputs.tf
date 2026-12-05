# Valeurs affichées après terraform apply.

output "front_url" {
  description = "Adresse publique de l'interface."
  value       = "https://${azurerm_container_app.front.latest_revision_fqdn}"
}

output "api_url" {
  description = "Adresse de l'API (NEXT_PUBLIC_API_URL du front)."
  value       = "https://${azurerm_container_app.api.latest_revision_fqdn}"
}
