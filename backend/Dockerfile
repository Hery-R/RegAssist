# Image de l'API RegAssist : FastAPI + modèles de recherche locaux (embedding, BM25, reranker).
# Construire depuis backend/ : docker build -t regassist-api backend
FROM python:3.11-slim

# uv copié depuis son image officielle, version épinglée (même que le poste de dev).
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data
# UV_COMPILE_BYTECODE : .pyc précompilés, démarrage plus rapide
# UV_NO_CACHE : pas de copie des paquets téléchargés dans l'image
# PYTHONUNBUFFERED : logs affichés tout de suite (pas retenus en mémoire)
# DATA_DIR : les modèles vont dans /app/data/models

# Utilisateur sans privilèges, créé AVANT les modèles : un chown après coup
# recopierait les 2,3 Go dans une nouvelle couche (l'image doublerait de taille).
RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data

WORKDIR /app/backend

# 1) Dépendances seules : cette couche reste en cache tant que uv.lock ne change pas.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2) Le code de l'application.
COPY src ./src
RUN uv sync --locked --no-dev

# 3) Modèles téléchargés au build (~2,3 Go) par l'utilisateur app : démarrage sans
#    réseau vers Hugging Face. Une faille dans l'app ne donne pas root.
USER app
RUN .venv/bin/python -c "\
from regassist.config import get_settings; \
from regassist.retrieval import factory; \
from regassist.retrieval.reranker import CrossEncoderReranker; \
s = get_settings(); \
factory.build_dense(s); factory.build_sparse(s); \
CrossEncoderReranker(s.reranker_model, s.models_dir)"

EXPOSE 8080
# Cloud Run fournit $PORT. --proxy-headers : l'IP du client vient de X-Forwarded-For
# (sinon toutes les requêtes auraient l'IP du proxy, et une seule limite pour tous).
CMD exec .venv/bin/uvicorn regassist.api:app --host 0.0.0.0 --port ${PORT:-8080} \
    --proxy-headers --forwarded-allow-ips="*"
