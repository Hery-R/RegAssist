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
  - `dense` : `google/embeddinggemma-300m` calculé **en local** (fastembed, ONNX), 768 dimensions, cosinus ;
  - `bm25` : vecteur sparse BM25 en français (fastembed `Qdrant/bm25`, racinisation et mots vides), `modifier=IDF`.
- **Fusion RRF (k = 60) codée côté application**, et non avec la fusion intégrée de Qdrant, pour garder l'algorithme explicite et testé unitairement.
- Les 20 meilleurs candidats fusionnés sont classés par un cross-encoder (`jinaai/jina-reranker-v2-base-multilingual`, ONNX via fastembed, sans PyTorch). Ce classement est **fusionné par RRF avec les deux autres comme un 3ᵉ vote**, au lieu de décider seul (voir ci-dessous). Mesuré sur CPU : `bge-reranker-v2-m3-int8` mettait 32 s par requête ; jina, avec des textes coupés à 600 caractères et traités un par un, environ 3,5 s.

### Mesure sur le golden set (phase 4, 54 questions couvertes, recherche seule)
| Méthode | Hit@5 | Recall@5 |
|---|---|---|
| Dense seul | 81 % | 80 % |
| BM25 seul | 69 % | 65 % |
| RRF dense + BM25 | 85 % | 82 % |
| RRF puis reranker (dernier mot) | 81 % | 80 % |
| **RRF dense + BM25 + reranker (3ᵉ vote)** | **87 %** | **84 %** |

La bonne réponse figure parmi les 20 candidats dans 96 % des cas, mais le reranker seul n'en garde que 81 % dans son top 5 : il ne lit que 600 caractères, et les articles longs (AI Act art. 5 §1, 5 400 caractères) perdent le point qui répond. Lire le texte complet corrige ces cas, mais coûte 10 à 17 s par requête. En 3ᵉ vote, il départage sans pouvoir éliminer seul ce que le dense et BM25 classent haut. L'écart 85 % → 87 % ne représente qu'une question nette sur 54 : c'est un gain modeste, mais c'est la seule configuration où le reranker apporte quelque chose.
- Le payload contient le chunk complet : la recherche renvoie directement de quoi citer, sans base secondaire.

### Choix du modèle d'embedding
mistral-embed était prévu, mais Mistral n'a plus d'offre gratuite. Les embeddings sont donc calculés en local : aucune clé API, aucun coût. Quatre modèles multilingues ont été mesurés sur CPU (même machine) :

| Modèle | Requête | Indexation des 1 913 chunks (estimée) |
|---|---|---|
| paraphrase-multilingual-mpnet-base-v2 | 37 ms | ~4 min |
| **embeddinggemma-300m** | **68 ms** | **~5 min** |
| multilingual-e5-large | 85 ms | ~11 min |
| Qwen3-Embedding-0.6B | 142 ms (1,7 s en version int8) | ~20 min |

embeddinggemma-300m est retenu : récent, bien classé sur les benchmarks multilingues publics et deux fois plus rapide que e5-large. mpnet est plus rapide, mais c'est un modèle ancien qui n'a pas été entraîné pour la recherche documentaire. Les préfixes requête/document attendus par chaque modèle sont ajoutés par `LocalDenseEncoder`. La qualité réelle sera mesurée en phase 4 sur le golden set ; changer de modèle ne demande que la variable `EMBEDDING_MODEL` et une réindexation.

## Conséquences
- \+ Une seule source de vérité pour le dense et le lexical : aucun index BM25 à synchroniser.
- \+ Tests rapides et hors ligne grâce à `QdrantClient(":memory:")`.
- \+ Le mode `naive` (dense seul) reste disponible pour la comparaison en évaluation.
- − Le reranker ajoute environ 3,5 s de latence CPU par requête, pour un gain mesuré modeste (+2 points de hit@5).
- − Les paragraphes très longs restent mal représentés. Les découper par point (a, b, c…) aiderait, mais changerait les identifiants des morceaux et donc les références du golden set.
- − Le free tier Qdrant Cloud (1 Go) suffit largement pour environ 2 000 chunks × 768 floats, mais pas pour un corpus 100 fois plus grand.
