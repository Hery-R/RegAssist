# ADR 0005 — Classifieur AI Act : grille fixe et JSON validé

**Statut** : accepté · **Date** : 2026-11-25

## Contexte
Face à l'AI Act, la première question d'une entreprise est : « dans quelle catégorie tombe mon système d'IA ? ». Tout en découle : interdiction, obligations lourdes du haut risque, simple transparence, ou rien. Il faut :
- un résultat **structuré**, exploitable par une autre application (API, front, tableau de suivi) ;
- un niveau **justifié par les articles**, vérifiable par un juriste ;
- une qualité **mesurée** sur des cas dont on connaît la réponse.

## Options considérées
| Option | Pour | Contre |
|---|---|---|
| Réutiliser l'agent questions-réponses | Rien à écrire | Texte libre, pas de niveau exploitable ; la recherche peut rater l'article décisif |
| Recherche seule + JSON | Simple | En phase 4, la recherche ratait des articles. Si l'annexe III manque, le classement est faux |
| **Grille fixe + recherche + JSON validé** | L'AI Act énumère lui-même ses catégories : le modèle a toujours la liste complète sous les yeux | ~5 700 tokens de plus par appel |
| Règles codées à la main (mots-clés) | Déterministe | Fragile : « scoring », « solvabilité », « note de crédit » désignent la même chose |

## Décision
- **Grille fixe** lue par id (`ChunkStore.get`) : art. 5 §1, art. 6 §1-3, annexe III points 1 à 8, art. 50 §1-4.
- **4 passages de contexte** cherchés sur la description, limités à l'AI Act (définitions, considérants, exceptions).
- **L'ordre de l'AI Act est imposé** dans le prompt : interdit, puis haut risque, puis limité, puis minimal ; on retient le premier qui s'applique.
- **Le grand modèle** classe (en phase 4, le petit était instable sur les décisions fines).
- **Pydantic** valide le JSON (`risk_level` limité à 4 valeurs, 3 obligations au plus). En cas d'erreur, le modèle voit le message d'erreur et corrige, une seule fois.
- **Citations vérifiées en code** : les numéros inventés sont retirés. `grounded=false` signale un niveau non minimal sans aucune source valide.
- Pas de LangGraph : le traitement est linéaire, sans branche ni refus, donc une simple fonction suffit.

## Mesure
12 cas rédigés pour la banque et le conseil (`eval/classification.jsonl`), 3 par niveau, dont deux pièges : la détection de fraude, exclue du haut risque, et la reconnaissance des émotions au travail, interdite. Résultat : **12/12 niveaux corrects** (`regassist classify-eval`, environ 1 min par cas sur NIM).

## Conséquences
- \+ Sortie JSON stable, prête pour l'API (phase 6) et le serveur MCP (phase 7).
- \+ Le niveau s'appuie toujours sur la liste officielle, pas sur la chance de la recherche.
- − 12 cas écrits par nous ne prouvent pas la robustesse : ce sont surtout des cas nets. Les cas limites (art. 6 §3 « tâche préparatoire », produits de l'annexe I) restent à tester.
- − Le **niveau** est mesuré, pas la **qualité des obligations**. Sur le cas du crédit, le modèle a ajouté l'art. 50 §1 (informer qu'on parle à une IA), qui ne s'applique pas à un scoring. Une relecture humaine reste nécessaire : ce n'est pas un avis juridique.
- − Le non-déterminisme de NIM (voir l'ADR 0002) peut changer le niveau sur un cas limite d'une exécution à l'autre.
