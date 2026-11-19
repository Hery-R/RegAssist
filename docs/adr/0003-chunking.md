# ADR 0003 — Découpage selon la structure juridique

**Statut** : accepté · **Date** : 2026-11-17

## Contexte
RegAssist doit citer l'article exact (« RGPD, art. 17, §3 »). Un découpage par taille fixe (ex. 512 tokens) coupe au milieu d'un paragraphe, mélange deux articles dans un même chunk et perd la référence juridique.

## Décision
- **Source** : le HTML EUR-Lex (FR), et non le PDF. Le HTML expose la structure par des `id` stables (`art_17`, `017.001`, `cpt_III.sct_3`, `anx_III`, `rct_42`), alors que le PDF obligerait à deviner la structure avec des regex.
- **Unité de chunk** = l'unité citable :
  - un **paragraphe d'article**, avec ses points a), b)… ;
  - un article sans paragraphes numérotés reste entier s'il fait moins de 2 000 caractères, sinon il est coupé **par point** (ex. les définitions de l'art. 3) ;
  - un **point d'annexe**, numéroté `A.1` ou `1.a` lorsque l'annexe a des intertitres ;
  - un **considérant**.
- **Métadonnées** sur chaque chunk : règlement, type, numéro, paragraphe/point, titre, chapitre, section, URL EUR-Lex avec ancre. L'identifiant est stable et lisible : `gdpr:art-17:3`.
- Les identifiants doivent être uniques. L'ingestion échoue s'il y a un doublon, ce qui a révélé deux structures d'annexes non prévues pendant le développement.

## Conséquences
- \+ Les citations sont exactes et vérifiables : chaque chunk renvoie à l'ancre EUR-Lex.
- \+ Les chunks ont une taille naturelle (médiane d'environ 450 caractères), adaptée à l'embedding.
- − Quelques paragraphes sont longs (max. environ 7 000 caractères, RGPD art. 70 §1). Le modèle d'embedding tronque les textes trop longs, et le reranker n'en lit que les 600 premiers caractères : c'est moins précis : on pourra les recouper par point si l'évaluation le justifie.
- − Le parser dépend du format HTML d'EUR-Lex. Les tests sur un échantillon et la vérification des doublons signalent toute régression.
