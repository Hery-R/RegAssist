# RegAssist

Assistant RAG agentique sur la réglementation européenne — **AI Act** (2024/1689), **RGPD** (2016/679), **DORA** (2022/2554).

> 🚧 En construction. Le README complet (architecture, démo, résultats d'évaluation, gouvernance, déploiement) arrive en phase 10.

## Démarrage rapide (dev)

Prérequis : Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker, Node 20+.

```bash
cp .env.example .env
docker compose up -d qdrant
cd backend
uv sync
uv run pytest
```
