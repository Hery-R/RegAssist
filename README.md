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
