# Rapport d'évaluation

Généré le 2026-11-21 par `regassist evaluate` · réponse et vérification nvidia/nemotron-3-ultra-550b-a55b, tri nvidia/nemotron-3.5-lightning-30b-a3b, juge minimaxai/minimax-m3.1-flash.

| Métrique | naive | hybrid | agentic |
|---|---|---|---|
| Questions évaluées | 60/60 | 60/60 | 60/60 |
| Hit@5 (recherche) | 81% | 87% | 80% |
| Recall@5 (recherche) | 80% | 84% | 74% |
| Précision des citations | 45% | 50% | 51% |
| Faithfulness (RAGAS) | 0.96 | 0.95 | 0.95 |
| Refus corrects (hors corpus) | 0% | 0% | 83% |
| Refus à tort (questions couvertes) | 0% | 0% | 7% |
| Latence p50 | 9.6 s | 14.8 s | 51.2 s |
| Latence p95 | 26.0 s | 45.1 s | 92.3 s |

## Définitions

- **Configurations** : `naive` = recherche dense seule puis réponse ; `hybrid` = dense + BM25, fusion RRF, reranker, puis réponse ; `agentic` = l'agent LangGraph (reformulation, tri des extraits, vérification, refus). Les deux premières ne refusent jamais.
- **Hit@5 / Recall@5** : sur les questions couvertes, au moins un / la part des morceaux de référence du golden set parmi les 5 morceaux renvoyés par la recherche.
- **Précision des citations** : part des morceaux cités dans la réponse qui sont des morceaux de référence (comparaison exacte au paragraphe près : sévère).
- **Faithfulness** : définition RAGAS, part des affirmations de la réponse appuyées par les extraits fournis au modèle, jugée par un modèle d'une autre famille en un seul appel.
- **Refus** : hors corpus = questions `o01`–`o06` ; à tort = questions couvertes refusées.

## Analyse

Golden set de 60 questions : 54 couvertes par le corpus, 6 hors corpus (`o01`–`o06`). Un écart d'une question vaut environ 2 points sur les questions couvertes et 17 points sur les questions hors corpus.

### Recherche : l'hybride gagne
Hybrid (dense + BM25 + reranker en 3ᵉ vote RRF) bat la recherche dense seule : hit@5 87 % contre 81 %, recall@5 84 % contre 80 %. Ces chiffres sont identiques à la mesure faite sans LLM lors du choix du reranker (ADR 0001) : la recherche est déterministe.

L'agent cherche avec **sa reformulation** de la question. Ça l'aide sur les questions en langage courant, mais il perd parfois l'article qu'une recherche sur la question d'origine trouve. C'est le cas de « depuis quand DORA s'applique-t-il ? », où l'article 64 n'est pas retrouvé.

### L'agent n'est pas reproductible d'une exécution à l'autre
L'agent a été exécuté deux fois, la seule différence étant le modèle qui fait la vérification finale. Son hit@5 est passé de 85 % à 80 %, alors que la vérification n'intervient **qu'après** la recherche. Sept questions ont trouvé ou perdu leur référence entre les deux exécutions (a14, a20, g02, d03, d04, d06, d10). La cause : NIM ne rend pas les modèles déterministes, même avec `temperature=0`. La reformulation change donc d'une exécution à l'autre, et avec elle les passages trouvés. **Pour l'agent, les écarts de 1 à 3 questions sont du bruit.** Seul un calcul de moyenne sur plusieurs exécutions permettrait de les trancher.

### La vérification finale
| Exécution | Vérification par | Rejetées à tort par la vérification | Sans source | Refus à tort |
|---|---|---|---|---|
| 1 | Nemotron Lightning (petit) | g03, d06, x01, x02 | a14, d12 | 6/54 (11 %) |
| 2 | Nemotron Ultra (grand) | g07, d09 | a20, d12 | 4/54 (7 %) |

Rejouées, x01 et g03 passaient la vérification du petit modèle, qui changeait donc d'avis sur des réponses identiques. Avec le grand modèle, les quatre questions visées passent, mais deux autres sont rejetées. Le gain (de 6 à 4 refus à tort) va dans le bon sens, mais il reste dans la marge de bruit. Le grand modèle est gardé, car il ne coûte qu'environ 2 s de plus chez NIM.

### Hors corpus : un refus « déguisé »
Sur « Que dit l'arrêt Schrems II ? » (o03), l'agent n'a pas renvoyé le refus prévu. Il a écrit « les extraits ne mentionnent pas l'arrêt Schrems II… », puis il a ajouté des faits tirés de sa mémoire (la date, l'invalidation du Privacy Shield), qu'aucun extrait n'appuie, en citant deux passages voisins sur les transferts. C'est le cas le plus instructif du rapport : le modèle sait qu'il ne devrait pas répondre, mais il répond quand même. Une piste serait de demander à la vérification de rejeter toute affirmation absente des extraits, même présentée comme du contexte.

### Les citations sont plus justes que le chiffre ne le laisse penser
La précision des citations (45 à 51 %) ne compte comme juste qu'un paragraphe de référence exact. Parmi les citations qui ne sont pas des références :
- 28 à 34 % renvoient à un **considérant** du même sujet (le considérant 58 pour le crédit, par exemple) ;
- 16 à 28 % renvoient à **un autre paragraphe du même article** ;
- seules 8 à 14 % sont vraiment hors sujet.

### Fidélité
De 0.95 à 0.98 selon la configuration : Nemotron s'en tient aux extraits qu'on lui donne. Le seuil prévu pour la CI (≥ 0.85) est largement atteint. Les écarts entre configurations, d'environ 0.03, sont dans le bruit du juge.

### Latence
Les latences ont été mesurées avec 4 questions traitées en parallèle (`--workers 4`), sur l'offre gratuite de NIM, qui a ses files d'attente. Elles servent à comparer les configurations entre elles, pas à prédire le temps d'attente d'un utilisateur seul. L'agent fait 4 appels au LLM par question, contre 1 pour les deux autres configurations : c'est ce qui le rend le plus lent.

### Conclusion
- **hybrid** donne la meilleure recherche ;
- **agentic** est le seul à refuser hors corpus (5 sur 6) et cite un peu plus juste. Il paie cela en latence (environ 3 fois plus lent) et en refus à tort (7 %) ;
- l'outil sert à de la conformité, où mieux vaut refuser que répondre faux : **l'agent est la configuration retenue**.

Pistes, par ordre de gain attendu :
1. Chercher à la fois sur la question d'origine et sur la reformulation, puis fusionner les résultats par RRF. Ça éviterait les pertes d'articles comme a14 ou d12.
2. Durcir la vérification contre les ajouts tirés de la mémoire du modèle (o03).
3. Exécuter l'évaluation de l'agent 3 fois et publier la moyenne et l'écart.
