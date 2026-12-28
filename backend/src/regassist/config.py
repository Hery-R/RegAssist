"""Configuration typée, lue dans les variables d'environnement ou le fichier `.env`.

Chaque champ correspond à une variable du même nom en majuscules (`llm_model` -> LLM_MODEL).
On n'ajoute un champ que quand une fonctionnalité s'en sert.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Racine du dépôt : ce fichier est dans backend/src/regassist/, donc 3 niveaux au-dessus.
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Tous les réglages de l'application, validés par Pydantic."""

    # extra="ignore" : une variable inconnue dans .env ne fait pas planter l'application.
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    # Modèles locaux (fastembed, ONNX) : aucune clé API pour la recherche.
    embedding_model: str = "google/embeddinggemma-300m"  # vecteurs denses, 768 dim
    reranker_model: str = "jinaai/jina-reranker-v2-base-multilingual"  # 3e vote RRF

    # N'importe quelle API compatible OpenAI ; par défaut, l'offre gratuite de NVIDIA NIM.
    llm_base_url: str = "https://integrate.api.nvidia.com/v1"  # adresse de l'API
    llm_api_key: SecretStr | None = None  # SecretStr : jamais affichée en clair dans les logs
    llm_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"  # rédige et vérifie la réponse
    llm_fast_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"  # tri de la question/extraits
    # Le tri n'a pas besoin de raisonner : 1 s au lieu de 20 à 80 s. True si le fournisseur
    # refuse le paramètre `chat_template_kwargs` (propre à NIM et vLLM).
    llm_fast_thinking: bool = False
    llm_judge_model: str = "thinkingmachines/inkling-2-mini"  # juge de l'éval, autre famille

    # Traçage Langfuse actif seulement si les deux clés sont présentes (région UE par défaut).
    langfuse_public_key: str | None = None  # pk-lf-…
    langfuse_secret_key: SecretStr | None = None  # sk-lf-…
    langfuse_base_url: str = "https://cloud.langfuse.com"  # région UE

    # Qdrant : Docker en local (sans clé), Qdrant Cloud en prod (avec clé).
    qdrant_url: str = "http://localhost:6333"  # le conteneur de docker-compose.yml
    qdrant_api_key: SecretStr | None = None  # inutile en local
    qdrant_collection: str = "regassist"  # nom de la collection

    data_dir: Path = REPO_ROOT / "data"  # HTML bruts, chunks, modèles, résultats d'éval

    # Sites autorisés à appeler l'API depuis un navigateur (le front Next.js en local).
    cors_origins: list[str] = ["http://localhost:3000"]

    # Limites de débit de /ask et /classify : protègent le quota du LLM.
    rate_limit_per_minute: int = 5  # par adresse IP
    rate_limit_per_day: int = 300  # pour tout le service

    @property
    def models_dir(self) -> Path:
        """Cache des poids de modèles téléchargés (ignoré par git, comme tout data/)."""
        return self.data_dir / "models"


@lru_cache(maxsize=1)  # lit .env une seule fois ; les tests vident ce cache
def get_settings() -> Settings:
    """La config partagée (lue une seule fois)."""
    return Settings()
