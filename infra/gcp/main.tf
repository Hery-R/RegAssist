# RegAssist sur Google Cloud : deux services Cloud Run (API, front) + registre + secrets.
#
#   navigateur ──► front (Cloud Run, public) ── page statique
#        └───────► api   (Cloud Run, public) ──► Qdrant Cloud, NVIDIA NIM, Langfuse
#
# Les secrets sont créés vides ici ; leurs valeurs s'ajoutent hors Terraform (voir README),
# pour qu'elles n'apparaissent jamais dans l'état Terraform.

locals {
  # Secrets lus par l'API : variable d'environnement -> nom du secret.
  secrets = merge(
    { LLM_API_KEY = "llm-api-key", QDRANT_API_KEY = "qdrant-api-key" },
    var.langfuse_public_key == "" ? {} : { LANGFUSE_SECRET_KEY = "langfuse-secret-key" },
  )
}

# --- APIs Google à activer -------------------------------------------------------------
resource "google_project_service" "apis" {
  for_each = toset([
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false # ne coupe pas l'API si d'autres projets s'en servent
}

# --- Registre des images Docker ---------------------------------------------------------
resource "google_artifact_registry_repository" "images" {
  repository_id = "regassist"
  format        = "DOCKER"
  location      = var.region
  depends_on    = [google_project_service.apis]
}

# --- Identité de l'API : un compte de service dédié, sans aucun autre droit -------------
resource "google_service_account" "api" {
  account_id   = "regassist-api"
  display_name = "RegAssist API (Cloud Run)"
}

# --- Secrets : contenant créé ici, valeur ajoutée à la main -----------------------------
resource "google_secret_manager_secret" "secrets" {
  for_each  = local.secrets
  secret_id = each.value
  replication {
    user_managed {
      replicas {
        location = var.region # copie dans l'UE uniquement
      }
    }
  }
  depends_on = [google_project_service.apis]
}

# L'API peut lire ces secrets, et rien d'autre (moindre privilège).
resource "google_secret_manager_secret_iam_member" "api_reads" {
  for_each  = google_secret_manager_secret.secrets
  secret_id = each.value.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}

# --- Front : Next.js en mode standalone -------------------------------------------------
resource "google_cloud_run_v2_service" "front" {
  name                = "regassist-front"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = var.deletion_protection

  template {
    scaling {
      min_instance_count = 0 # page légère : démarrage à froid de 1 à 2 s
      max_instance_count = 2
    }
    containers {
      image = var.front_image
      ports {
        container_port = 8080
      }
      resources {
        limits = { cpu = "1", memory = "512Mi" }
      }
    }
  }
  depends_on = [google_project_service.apis]
}

# --- API : FastAPI + modèles de recherche en mémoire ------------------------------------
resource "google_cloud_run_v2_service" "api" {
  name                = "regassist-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = var.deletion_protection

  template {
    service_account = google_service_account.api.email
    timeout         = "300s" # une question en SSE peut durer plus d'une minute

    scaling {
      min_instance_count = var.api_min_instances
      # 1 instance au plus : la limite de débit est en mémoire (une seule copie des
      # compteurs), et le coût comme le quota du LLM restent bornés.
      max_instance_count = 1
    }

    containers {
      image = var.api_image
      ports {
        container_port = 8080
      }
      resources {
        limits = { cpu = "2", memory = "4Gi" } # ~2,3 Go de modèles chargés en RAM
        # CPU alloué aussi entre les requêtes : le flux SSE continue après l'envoi des en-têtes.
        cpu_idle = false
      }

      # Le chargement des modèles prend ~40 s : Cloud Run attend /health avant d'envoyer du trafic.
      startup_probe {
        http_get {
          path = "/health"
        }
        initial_delay_seconds = 10
        period_seconds        = 5
        failure_threshold     = 24 # jusqu'à 10 + 24 × 5 = 130 s
      }

      env {
        name  = "QDRANT_URL"
        value = var.qdrant_url
      }
      env {
        name  = "CORS_ORIGINS" # seul le front déployé peut lire les réponses de l'API
        value = jsonencode([google_cloud_run_v2_service.front.uri])
      }
      env {
        name  = "LANGFUSE_PUBLIC_KEY"
        value = var.langfuse_public_key
      }

      # Une variable d'environnement par secret, lue dans Secret Manager au démarrage.
      dynamic "env" {
        for_each = local.secrets
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.secrets[env.key].secret_id
              version = "latest"
            }
          }
        }
      }
    }
  }
  depends_on = [google_secret_manager_secret_iam_member.api_reads]
}

# --- Accès public (démo) : n'importe qui peut appeler les deux services ------------------
# La protection de l'API est la limite de débit (5/min par IP, 300/jour) ; voir l'ADR 0009.
resource "google_cloud_run_v2_service_iam_member" "public" {
  for_each = {
    front = google_cloud_run_v2_service.front.name
    api   = google_cloud_run_v2_service.api.name
  }
  name     = each.value
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}
