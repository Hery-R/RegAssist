# ADR 0008 — Front : Next.js, une page, l'API appelée depuis le navigateur

**Statut** : accepté · **Date** : 2026-11-30

## Contexte
Un recruteur ou un client ouvre une page web, pas un terminal. Il faut une interface simple pour poser une question, voir l'agent travailler, lire la réponse avec ses sources, et classer un système d'IA.

## Options considérées
| Option | Pour | Contre |
|---|---|---|
| Streamlit / Gradio | Python seulement, rapide | Rendu « prototype », peu crédible pour une banque |
| **Next.js (React, TypeScript)** | Standard du marché, typé, build statique | Un second langage dans le dépôt |
| Front servi par FastAPI | Un seul serveur | Mélange les responsabilités |

| Appel de l'API | Pour | Contre |
|---|---|---|
| **Depuis le navigateur (fetch + flux)** | Le flux SSE arrive tel quel ; page statique, hébergeable partout | CORS à configurer ; URL de l'API visible |
| Via une route Next.js (proxy) | API cachée | Un saut de plus à relayer en streaming |

## Décision
- **Next.js 16, App Router, Tailwind** ; une seule page, rendue statiquement. Les parties interactives sont des composants client (`"use client"`).
- **`fetch` + lecture du flux** plutôt qu'`EventSource`, qui ne sait faire que des GET (or `/ask` est un POST avec un corps JSON).
- **Découpage SSE maison** (`parseSSE`, ~20 lignes, testé) : un événement peut arriver coupé en plusieurs morceaux, et un accent coupé entre deux octets.
- **Markdown** (`react-markdown`) : les réponses du LLM contiennent du gras et des listes ; les `[n]` deviennent des liens vers la source. Pas de HTML brut : aucun risque d'injection de script.
- **Annulation** (`AbortController`) : une nouvelle question coupe le flux de la précédente.
- **Tests** Vitest sur la logique pure (flux, citations, erreurs) ; vérification visuelle dans le navigateur.

## Conséquences
- \+ Démo crédible : progression en direct, sources cliquables vers EUR-Lex, niveau de risque coloré.
- \+ Page statique : hébergeable sur n'importe quel CDN ou Cloud Run.
- − `NEXT_PUBLIC_API_URL` est figée au build : une image par environnement.
- − Pas de tests de composants React ni de bout en bout (Playwright) : à ajouter si l'interface grossit.
- − Pas d'historique de conversation : chaque question est indépendante (choix assumé, l'agent n'a pas de mémoire).
