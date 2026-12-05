# RegAssist sur Azure : deux Container Apps (API, front), équivalent de Cloud Run.
#
# Différence avec GCP : les secrets sont passés en variables (stockés chiffrés par
# Container Apps, mais présents dans l'état Terraform). En production : Key Vault +
# identité managée, et un état distant chiffré.

resource "azurerm_resource_group" "main" {
  name     = "rg-regassist"
  location = var.location
}

# Journaux des conteneurs (obligatoire pour un environnement Container Apps).
resource "azurerm_log_analytics_workspace" "logs" {
  name                = "log-regassist"
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
}

resource "azurerm_container_app_environment" "env" {
  name                       = "cae-regassist"
  location                   = azurerm_resource_group.main.location
  resource_group_name        = azurerm_resource_group.main.name
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id
}

# --- Front ------------------------------------------------------------------------------
resource "azurerm_container_app" "front" {
  name                         = "regassist-front"
  container_app_environment_id = azurerm_container_app_environment.env.id
  resource_group_name          = azurerm_resource_group.main.name
  revision_mode                = "Single"

  ingress {
    external_enabled = true # accessible depuis Internet
    target_port      = 8080
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas = 0
    max_replicas = 2
    container {
      name   = "front"
      image  = var.front_image
      cpu    = 0.5
      memory = "1Gi"
    }
  }
}

# --- API --------------------------------------------------------------------------------
resource "azurerm_container_app" "api" {
  name                         = "regassist-api"
  container_app_environment_id = azurerm_container_app_environment.env.id
  resource_group_name          = azurerm_resource_group.main.name
  revision_mode                = "Single"

  # Secrets de l'application, référencés plus bas par leur nom.
  secret {
    name  = "llm-api-key"
    value = var.llm_api_key
  }
  secret {
    name  = "qdrant-api-key"
    value = var.qdrant_api_key
  }

  ingress {
    external_enabled = true
    target_port      = 8080
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas = 0
    max_replicas = 1 # limite de débit en mémoire : une seule copie des compteurs
    container {
      name   = "api"
      image  = var.api_image
      cpu    = 2
      memory = "4Gi" # ~2,3 Go de modèles en RAM

      env {
        name  = "QDRANT_URL"
        value = var.qdrant_url
      }
      env {
        name  = "CORS_ORIGINS"
        value = jsonencode(["https://${azurerm_container_app.front.latest_revision_fqdn}"])
      }
      env {
        name        = "LLM_API_KEY"
        secret_name = "llm-api-key"
      }
      env {
        name        = "QDRANT_API_KEY"
        secret_name = "qdrant-api-key"
      }

      # Le chargement des modèles prend ~40 s avant que /health réponde.
      startup_probe {
        transport               = "HTTP"
        port                    = 8080
        path                    = "/health"
        interval_seconds        = 10
        failure_count_threshold = 12
      }
    }
  }
}
