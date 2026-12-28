# RegAssist

Assistant RAG agentique sur la réglementation européenne : **AI Act** (2024/1689), **RGPD** (2016/679) et **DORA** (2022/2554).
Chaque réponse cite les articles officiels d'EUR-Lex, ou est **refusée** quand les textes ne suffisent pas.

![Démo : une question sur la notification d'une violation de données, la progression de l'agent, puis la réponse citée](docs/demo.gif)

- **Questions-réponses citées** : un agent LangGraph reformule, cherche, trie les extraits, rédige puis vérifie sa réponse.
- **Classification AI Act** : un système décrit en langage courant reçoit son niveau de risque (interdit, haut, limité, minimal), justifié par les articles.
- **Trois accès** : interface web, API HTTP en streaming (SSE), serveur MCP pour d'autres assistants.
- **Mesuré** : golden set de 60 questions, trois configurations comparées, porte de qualité en CI.

## Architecture

```mermaid
flowchart LR
    U[Navigateur] --> F[Front Next.js]
    F -- "POST /ask (SSE)<br>POST /classify" --> A[API FastAPI]
    C[Claude Desktop, IDE] -- MCP stdio --> M[Serveur MCP]
    A --> G[Agent LangGraph]
    M --> G
    G --> R[Recherche hybride]
    R --> Q[(Qdrant<br>dense + BM25)]
    R --> K[Reranker]
    G --> L[LLM NVIDIA NIM]
    G -. traces .-> LF[Langfuse]
    E[EUR-Lex] -- "ingest, index<br>(une fois)" --> Q
```

**L'agent** : chaque étape qui peut échouer termine par un refus explicite plutôt qu'une supposition.

```mermaid
flowchart LR
    S((question)) --> route
    route -- dans le périmètre --> retrieve
    retrieve --> grade
    grade -- extraits utiles --> generate
    generate --> check
    check -- appuyée --> OK((réponse citée))
    route -- hors périmètre --> X((refus))
    grade -- rien d'utile --> X
    check -- non appuyée --> X
```

| Étape | Rôle | Modèle |
|---|---|---|
| `route` | Question dans le périmètre ? La reformule dans le vocabulaire des textes | Nemotron Super VL 120B, sans raisonnement |
| `retrieve` | Dense (EmbeddingGemma) + BM25, fusion RRF avec un reranker en 3ᵉ vote | Locaux, sur CPU |
| `grade` | Garde les extraits utiles | Nemotron Super VL 120B, sans raisonnement |
| `generate` | Rédige la réponse en citant `[n]` | Nemotron Super VL 120B |
| `check` | Chaque affirmation est-elle appuyée par un extrait ? | Nemotron Super VL 120B |

## Résultats d'évaluation

60 questions (54 couvertes par les textes, 6 hors corpus), trois configurations, faithfulness jugée par un modèle d'une autre famille. Détail et analyse : [eval/report.md](eval/report.md).

> Mesuré le 21 novembre 2026 avec Nemotron Ultra 550B (rédaction, vérification), Nemotron Lightning 30B (tri) et MiniMax M3.1 (juge), remplacés depuis ([ADR 0002](docs/adr/0002-llm.md)). À remesurer avec les modèles actuels.

| Métrique | naive | hybrid | **agentic** |
|---|---|---|---|
| Hit@5 (recherche) | 81 % | 87 % | 80 % |
| Faithfulness (RAGAS) | 0,96 | 0,95 | 0,95 |
| Refus corrects (hors corpus) | 0 % | 0 % | **83 %** |
| Refus à tort | 0 % | 0 % | 7 % |
| Latence p50 | 9,6 s | 14,8 s | 51,2 s |

`naive` = recherche dense puis réponse ; `hybrid` = recherche hybride puis réponse ; `agentic` = l'agent complet.
**L'agent est retenu** : seul à refuser hors corpus, il préfère se taire que répondre faux, ce qu'on attend d'un outil de conformité. Il le paie en latence.

## Stack

| Domaine | Choix | Pourquoi (ADR) |
|---|---|---|
| Base vectorielle | Qdrant, vecteurs denses et creux (BM25) | [0001](docs/adr/0001-vector-store.md) |
| LLM | NVIDIA NIM via le SDK OpenAI | [0002](docs/adr/0002-llm.md) |
| Découpage | Par paragraphe d'article | [0003](docs/adr/0003-chunking.md) |
| Agent | LangGraph | [0004](docs/adr/0004-langgraph.md) |
| Classification | Sortie JSON validée par Pydantic | [0005](docs/adr/0005-classifier.md) |
| API | FastAPI, SSE | [0006](docs/adr/0006-api.md) |
| MCP | SDK MCP officiel | [0007](docs/adr/0007-mcp.md) |
| Front | Next.js, Tailwind | [0008](docs/adr/0008-frontend.md) |
| Déploiement | Docker, Cloud Run, Terraform, GitHub Actions | [0009](docs/adr/0009-deploiement.md) |
| Observabilité | Langfuse | [gouvernance](docs/gouvernance.md) |

## Démarrage rapide

Prérequis : Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker, Node 20+, une clé [NVIDIA NIM](https://build.nvidia.com) (gratuite).

```bash
cp .env.example .env          # puis renseigner LLM_API_KEY
docker compose up -d qdrant
cd backend
uv sync
uv run regassist ingest       # télécharge et découpe les 3 règlements (EUR-Lex)
uv run regassist index        # calcule les vecteurs et remplit Qdrant (~30 min sur CPU)
uv run regassist ask "Dans quel délai notifier une violation de données ?"
uv run regassist classify "Une banque refuse automatiquement des crédits avec une IA"
uv run regassist evaluate --limit 10   # évaluation sur 10 questions du golden set
```

## Interface web

```bash
uv run --directory backend regassist serve   # l'API, dans un premier terminal
cd frontend && npm install && npm run dev     # le front, sur http://localhost:3000
```

Deux onglets : une question (les 5 étapes de l'agent s'affichent en direct, puis la réponse et ses sources EUR-Lex), et la classification AI Act. Autre adresse d'API : `NEXT_PUBLIC_API_URL` dans `frontend/.env.local`.

## API HTTP

```bash
uv run regassist serve        # http://127.0.0.1:8000, documentation interactive sur /docs
curl -N -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Dans quel délai notifier une violation de données ?"}'
```

| Route | Rôle |
|---|---|
| `GET /health` | Le serveur répond |
| `POST /ask` | Flux SSE : un événement `step` par étape de l'agent, puis `answer` (ou `error`) |
| `POST /classify` | Niveau de risque AI Act, en JSON |

La réponse part d'un bloc après la vérification : on diffuse la progression, jamais un texte encore non vérifié.

## Serveur MCP

RegAssist peut servir d'outil à un autre assistant (Claude Desktop, un IDE…). Trois outils en lecture seule :

| Outil | Rôle |
|---|---|
| `search_regulations` | Passages bruts des règlements, sans LLM |
| `ask_regulation` | Réponse citée de l'agent, ou refus |
| `classify_ai_system` | Niveau de risque AI Act en JSON |

Dans `claude_desktop_config.json`, en adaptant le chemin :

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

Qdrant doit tourner et `.env` contenir la clé LLM.

## Qualité

- `ruff` (lint et format), `mypy --strict`, `pytest` (77 tests, 98 % de couverture, minimum exigé 80 %), hooks `pre-commit`.
- Front : ESLint, `tsc`, Vitest.
- **CI** (`.github/workflows/ci.yml`, à chaque push et PR) : backend, front, build des deux images Docker, `terraform validate` pour GCP et Azure.
- **Porte d'évaluation** (`.github/workflows/eval.yml`) : 10 questions dans les 3 configurations, échec si la faithfulness de l'agent passe sous 0,85. Lancée quand une PR touche l'agent ou la recherche, chaque lundi, ou à la main. Secrets GitHub : `LLM_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`.
- **Maintien de Qdrant** (`.github/workflows/qdrant-keepalive.yml`) : une requête par jour, car le cluster gratuit est suspendu puis supprimé sans activité. Échoue si le cluster ne répond plus. GitHub coupe les tâches planifiées d'un dépôt public après 60 jours sans commit : les réactiver dans l'onglet Actions.

## Déploiement (Google Cloud)

`infra/gcp` (Terraform) : deux services Cloud Run (API et front), un registre d'images, les secrets dans Secret Manager. `infra/azure` décrit l'équivalent sur Azure Container Apps : validé en CI, jamais appliqué.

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
4. **Déployer** : `terraform apply` affiche `front_url` et `api_url` (vérifier que `api_url` est celle du build du front).
5. **Tout supprimer** : `terraform destroy`.

Protection de la démo publique : 5 requêtes par minute et par IP, 300 par jour au total, une seule instance d'API. Poser une alerte de budget avant de déployer : elle prévient, sans plafonner les dépenses.

## Gouvernance

Traçabilité des réponses, données personnelles (masquage des traces, conservation, fournisseur du LLM), sécurité et limites connues : [docs/gouvernance.md](docs/gouvernance.md).

**RegAssist aide à lire les textes : ce n'est pas un avis juridique.** Ouvrir les articles cités avant de s'appuyer sur une réponse.

## Structure

```
backend/src/regassist/
  ingestion/     EUR-Lex -> morceaux par paragraphe
  retrieval/     encodeurs, Qdrant, RRF, reranker
  agent/         graphe LangGraph, classifieur, client LLM, traçage
  api.py         FastAPI (SSE) et limite de débit
  mcp_server.py  serveur MCP
  evaluation.py  golden set, métriques, rapport
frontend/        Next.js
eval/            golden set et rapport
infra/           Terraform GCP et Azure
docs/            ADR et gouvernance
```
