# RegAssist

Assistant RAG agentique sur la réglementation européenne — **AI Act** (2024/1689), **RGPD** (2016/679), **DORA** (2022/2554).

> 🚧 En construction. Le README complet (architecture, démo, résultats d'évaluation, gouvernance, déploiement) arrive en phase 10.

## Démarrage rapide (dev)

Prérequis : Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker, Node 20+.

```bash
cp .env.example .env          # puis renseigner LLM_API_KEY (clé NVIDIA NIM gratuite)
docker compose up -d qdrant
cd backend
uv sync
uv run pytest
uv run regassist ingest       # télécharge et découpe les 3 règlements (EUR-Lex)
uv run regassist index        # calcule les vecteurs et remplit Qdrant (~30 min sur CPU)
uv run regassist ask "Dans quel délai notifier une violation de données ?"
uv run regassist classify "Une banque refuse automatiquement des crédits avec une IA"
```

`classify` renvoie le niveau de risque AI Act (interdit, haut, limité, minimal) en JSON validé, avec les articles qui le justifient.

## API HTTP

```bash
uv run regassist serve        # http://127.0.0.1:8000, documentation interactive sur /docs
curl -N -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Dans quel délai notifier une violation de données ?"}'
```

| Route | Rôle |
|---|---|
| `GET /health` | le serveur répond |
| `POST /ask` | flux SSE : un événement `step` par étape de l'agent, puis `answer` (ou `error`) |
| `POST /classify` | niveau de risque AI Act, en JSON |

La réponse est envoyée d'un bloc après l'étape de vérification : on diffuse la progression, jamais un texte encore non vérifié.

## Interface web

```bash
uv run --directory backend regassist serve   # l'API, dans un premier terminal
cd frontend && npm install && npm run dev     # le front, sur http://localhost:3000
```

Deux onglets : une question (la progression des 5 étapes s'affiche en direct, puis la réponse et ses sources EUR-Lex), et la classification AI Act d'un système décrit en langage courant. Autre adresse d'API : `NEXT_PUBLIC_API_URL` dans `frontend/.env.local`. Vérifications : `npm test`, `npm run lint`, `npm run build`.

## Serveur MCP

RegAssist peut servir d'outil à un autre assistant (Claude Desktop, un IDE…) via le protocole MCP. Trois outils en lecture seule :

| Outil | Rôle |
|---|---|
| `search_regulations` | passages bruts des règlements, sans LLM |
| `ask_regulation` | réponse citée de l'agent, ou refus |
| `classify_ai_system` | niveau de risque AI Act en JSON |

Déclaration dans Claude Desktop (`claude_desktop_config.json`), en adaptant le chemin :

```json
{
  "mcpServers": {
    "regassist": {
      "command": "uv",
      "args": ["run", "--directory", "C:/chemin/vers/RegAssist/backend", "regassist", "mcp"]
    }
  }
}
```

Qdrant doit tourner (`docker compose up -d qdrant`) et `.env` contenir la clé LLM.

## Déploiement (Google Cloud)

L'infra est décrite dans `infra/gcp` (Terraform) : deux services Cloud Run (API et front), un registre d'images et les secrets dans Secret Manager. `infra/azure` décrit l'équivalent sur Azure Container Apps : validé en CI, jamais appliqué.

Prérequis : un projet GCP, `gcloud`, Terraform, et un cluster [Qdrant Cloud](https://cloud.qdrant.io) (offre gratuite).

1. **Remplir Qdrant Cloud** (une fois, ~30 min) : `QDRANT_URL=… QDRANT_API_KEY=… uv run --directory backend regassist index`
2. **Créer le registre et les secrets** : dans `infra/gcp`, copier `terraform.tfvars.example` en `terraform.tfvars` et le compléter, puis :
   ```bash
   terraform init
   terraform apply -target=google_artifact_registry_repository.images -target=google_secret_manager_secret.secrets
   printf '%s' "$LLM_API_KEY" | gcloud secrets versions add llm-api-key --data-file=-
   printf '%s' "$QDRANT_API_KEY" | gcloud secrets versions add qdrant-api-key --data-file=-
   ```
   Les valeurs des clés ne passent jamais par Terraform : elles n'apparaissent pas dans son état.
3. **Construire et pousser les images.** Le front a besoin de l'URL de l'API dès le build ; sur Cloud Run elle vaut `https://regassist-api-<numéro du projet>.<région>.run.app`.
   ```bash
   gcloud auth configure-docker europe-west1-docker.pkg.dev
   docker build -t $REGISTRY/api:v1 backend && docker push $REGISTRY/api:v1
   docker build --build-arg NEXT_PUBLIC_API_URL=$API_URL -t $REGISTRY/front:v1 frontend && docker push $REGISTRY/front:v1
   ```
4. **Déployer** : `terraform apply` affiche `front_url` et `api_url`.

Protection de la démo publique : 5 requêtes par minute et par adresse IP, 300 par jour pour tout le service (`RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`), une seule instance d'API. Voir l'ADR 0009.

## Intégration continue

- **CI** (`.github/workflows/ci.yml`, à chaque push et PR) : lint, types et tests du backend et du front, build des deux images Docker, `terraform validate` pour GCP et Azure.
- **Éval** (`.github/workflows/eval.yml`) : 10 questions du golden set dans les 3 configurations, échec si la faithfulness de l'agent passe sous 0,85. Lancée quand une PR touche l'agent ou la recherche, chaque lundi, ou à la main. Secrets GitHub nécessaires : `LLM_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`.
