# ADR 0001 — Qdrant comme vector store, avec recherche hybride

**Statut** : accepté · **Date** : 2026-11-18

## Contexte
Les questions réglementaires mélangent :
- des **formulations libres** (« peut-on refuser un crédit automatiquement ? »), bien servies par la recherche sémantique ;
- des **termes exacts** (« article 22 », « TLPT », « 72 heures », « annexe III »), que les embeddings captent mal.

Il nous faut donc une recherche dense **et** lexicale, des filtres par règlement, un mode local pour les tests et une offre gérée gratuite pour la prod.

## Options considérées
| Option | Pour | Contre |
|---|---|---|
| **Qdrant** | Vecteurs denses + sparse dans la même collection, IDF calculé côté serveur, filtres sur payload, mode `:memory:` pour les tests, cluster cloud gratuit (1 Go) | Un service de plus à opérer |
| pgvector | SQL, une seule base | BM25 à bricoler (tsvector ≠ BM25), pas de sparse natif, pas d'offre gratuite simple sur GCP |
| Chroma / FAISS | Très simples | Pas de sparse/hybride natif, FAISS sans filtres ni persistance serveur |
| Elasticsearch / OpenSearch | BM25 de référence, hybride | Lourd à opérer, coûteux en cloud |

## Décision
- **Qdrant**, en Docker en local (v1.20.2, épinglée) et sur Qdrant Cloud free tier en prod.
- Une collection, deux vecteurs nommés par point :
  - `dense` : mistral-embed, 1024 dimensions, cosinus ;
  - `bm25` : vecteur sparse BM25 en français (fastembed `Qdrant/bm25`, racinisation et mots vides), `modifier=IDF`.
- **Fusion RRF (k = 60) codée côté application**, et non avec la fusion intégrée de Qdrant, pour garder l'algorithme explicite et testé unitairement.
- Les 20 meilleurs candidats fusionnés sont **reranker** par un cross-encoder (`BAAI/bge-reranker-v2-m3-int8`, ONNX via fastembed, sans PyTorch).
- Le payload contient le chunk complet : la recherche renvoie directement de quoi citer, sans base secondaire.

## Conséquences
- \+ Une seule source de vérité pour le dense et le lexical : aucun index BM25 à synchroniser.
- \+ Tests rapides et hors ligne grâce à `QdrantClient(":memory:")`.
- \+ Le mode `naive` (dense seul) reste disponible pour la comparaison en évaluation.
- − Le reranker ajoute de la latence CPU, à mesurer en phase 4.
- − Le free tier Qdrant Cloud (1 Go) suffit pour environ 2 000 chunks × 1 024 floats, mais pas pour un corpus 100 fois plus grand.
