# ADR 0004 — Agent en graphe d'états LangGraph, avec refus explicites

**Statut** : accepté · **Date** : 2026-11-19

## Contexte
Pour des banques et des cabinets de conseil, une réponse fausse mais assurée est pire qu'une absence de réponse. L'assistant doit :
- répondre uniquement à partir des textes, avec des citations vérifiables ;
- refuser quand la question sort du périmètre, quand aucun passage n'y répond, ou quand la réponse n'est pas appuyée par les textes ;
- rester lisible et testable étape par étape.

## Options considérées
| Option | Pour | Contre |
|---|---|---|
| **Graphe d'états (LangGraph)** | Étapes et branchements explicites, chaque nœud testable, état partagé typé, traçable nœud par nœud | Une dépendance de plus |
| Chaîne fixe (recherche → réponse) | Très simple | Pas de refus, pas de contrôle de pertinence ni de vérification |
| Agent libre (le LLM choisit ses outils en boucle) | Flexible | Comportement imprévisible, plus d'appels, difficile à évaluer |
| Graphe codé à la main (if / else) | Aucune dépendance | Réinvente l'état, le streaming et la visualisation que LangGraph apporte (utiles pour l'API SSE en phase 6) |

## Décision
Un graphe déterministe de 5 nœuds :

```
route ──► retrieve ──► grade ──► generate ──► check ──► réponse citée
  │                      │                      │
  └ hors périmètre       └ aucun extrait utile  └ réponse non appuyée ──► refus explicite
```

1. **route** (modèle sans raisonnement, JSON) : la question est-elle dans le périmètre ? Quels règlements vise-t-elle ? Il la **reformule** aussi avec le vocabulaire juridique pour la recherche (« scoring de crédit » → « évaluer la solvabilité… note de crédit »).
2. **retrieve** : la recherche hybride de l'ADR 0001, top 5, filtrée par règlement.
3. **grade** (modèle sans raisonnement) : il garde les extraits qui aident à répondre.
4. **generate** (grand modèle) : il rédige à partir des extraits seuls, avec un `[n]` après chaque affirmation.
5. **check** : deux vérifications.
   - Le code vérifie qu'au moins un `[n]` correspond à un extrait existant.
   - Le grand modèle, avec raisonnement, juge si la réponse est appuyée.

Les numéros de citation inventés sont retirés. Chaque citation porte le lien EUR-Lex de son extrait.

Le LLM et le retriever sont **injectés** dans `build_graph`, ce qui permet de tester le graphe avec un faux LLM et un Qdrant en mémoire.

## Conséquences
- \+ Les trois refus sont des chemins du graphe, testés unitairement, et non un espoir placé dans le prompt.
- \+ Chaque nœud est une span Langfuse : on voit quelle étape a échoué et pourquoi.
- \+ Les mêmes nœuds pourront être diffusés en streaming par l'API (phase 6).
- − 4 appels LLM par question au lieu d'un : plus de latence et de tokens (mesuré : ~7 s, ~7 200 tokens).
- − Un graphe fixe ne gère pas les questions qui demandent plusieurs recherches successives. C'est acceptable pour ce corpus, à revoir si l'évaluation le montre.
