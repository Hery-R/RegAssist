"""Masquage des données personnelles avant l'envoi des traces à Langfuse."""

from regassist.agent.tracing import mask_pii


def test_masks_personal_data_in_text() -> None:
    # Chaque type de donnée est remplacé par son étiquette, le reste du texte est gardé.
    text = (
        "Je suis jean.dupont@exemple.fr, tél. 06 12 34 56 78 ou +33 1 23 45 67 89, "
        "IBAN FR76 3000 6000 0112 3456 7890 189, carte 4970 1012 3456 7890."
    )
    masked = mask_pii(data=text)
    assert masked == (
        "Je suis [email], tél. [téléphone] ou [téléphone], IBAN [iban], carte [carte]."
    )


def test_keeps_legal_references() -> None:
    # Les références juridiques ne ressemblent à aucune donnée personnelle : intactes.
    text = "Article 33 du RGPD (2016/679, CELEX 32016R0679) : notification sous 72 heures."
    assert mask_pii(data=text) == text


def test_masks_nested_structures() -> None:
    # Les traces sont des dictionnaires et des listes (messages du LLM) : tout est parcouru.
    data = {"messages": [{"role": "user", "content": "a@b.fr"}], "n": 3}
    assert mask_pii(data=data) == {"messages": [{"role": "user", "content": "[email]"}], "n": 3}
