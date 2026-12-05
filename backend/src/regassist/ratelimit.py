"""Limite de débit en mémoire : protège le quota du LLM d'une démo publique.

Fenêtre glissante : on garde l'heure des dernières requêtes de chaque clé (une adresse IP,
ou « all » pour la limite globale) et on refuse au-delà de `limit` sur `window` secondes.
En mémoire, donc propre à chaque instance : suffisant avec une seule instance Cloud Run.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

MAX_KEYS = 10_000  # au-delà, on fait le ménage des clés inactives (mémoire bornée)


class RateLimiter:
    """Au plus `limit` requêtes par `window` secondes et par clé."""

    def __init__(
        self, limit: int, window: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """`clock` est injectable : les tests avancent le temps sans attendre."""
        self.limit = limit
        self.window = window
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}  # clé -> heures des requêtes récentes
        self._lock = threading.Lock()  # les requêtes arrivent dans plusieurs threads

    def allow(self, key: str) -> bool:
        """Compte la requête et renvoie True, ou False si la limite est atteinte."""
        now = self.clock()
        with self._lock:
            if len(self._hits) > MAX_KEYS:
                self._forget_idle(now)
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window:  # oublie ce qui est sorti de la fenêtre
                hits.popleft()
            if len(hits) >= self.limit:
                return False  # refusée : elle n'est pas comptée
            hits.append(now)
            return True

    def _forget_idle(self, now: float) -> None:
        """Supprime les clés sans requête dans la fenêtre."""
        idle = [k for k, h in self._hits.items() if not h or h[-1] <= now - self.window]
        for key in idle:
            del self._hits[key]
