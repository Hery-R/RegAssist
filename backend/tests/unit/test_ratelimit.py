"""Tests de la limite de débit, avec une fausse horloge (aucune attente réelle)."""

import pytest

from regassist import ratelimit
from regassist.ratelimit import RateLimiter


class Clock:
    """Horloge manuelle : le test avance le temps lui-même."""

    def __init__(self) -> None:
        """Part de t = 0 s."""
        self.now = 0.0

    def __call__(self) -> float:
        """Renvoie l'heure courante, comme time.monotonic."""
        return self.now


def test_refuses_beyond_the_limit_then_accepts_again() -> None:
    """2 requêtes par minute : la 3e est refusée, puis acceptée une minute plus tard."""
    clock = Clock()
    limiter = RateLimiter(limit=2, window=60, clock=clock)
    assert [limiter.allow("ip-1") for _ in range(3)] == [True, True, False]
    assert limiter.allow("ip-2")  # chaque adresse a son propre compteur
    clock.now = 60  # les 2 premières requêtes sortent de la fenêtre
    assert limiter.allow("ip-1")


def test_refused_requests_are_not_counted() -> None:
    """Insister pendant le blocage ne prolonge pas l'attente."""
    clock = Clock()
    limiter = RateLimiter(limit=1, window=60, clock=clock)
    limiter.allow("ip")
    clock.now = 30
    assert not limiter.allow("ip")  # refusée, donc pas enregistrée
    clock.now = 60
    assert limiter.allow("ip")


def test_idle_keys_are_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    """Au-delà de MAX_KEYS adresses, les inactives sont supprimées (mémoire bornée)."""
    monkeypatch.setattr(ratelimit, "MAX_KEYS", 2)
    clock = Clock()
    limiter = RateLimiter(limit=1, window=60, clock=clock)
    for ip in ("a", "b", "c"):
        limiter.allow(ip)
    clock.now = 61  # « a », « b » et « c » sont désormais inactives
    limiter.allow("d")
    assert set(limiter._hits) == {"d"}
