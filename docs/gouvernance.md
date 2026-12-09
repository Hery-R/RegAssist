# Gouvernance de RegAssist

Ce que l'outil fait, d'où viennent ses réponses, où passent les données et ce qu'il ne sait pas faire.
Notre lecture des textes, pas un avis juridique.

## 1. Rôle de l'outil

RegAssist aide à **lire** l'AI Act, le RGPD et DORA : il retrouve les articles pertinents, en tire une réponse citée, ou refuse.
Il ne remplace ni un juriste ni un DPO, et ne prend aucune décision sur une personne.

**Au regard de l'AI Act**, c'est un assistant conversationnel généraliste, hors des usages à haut risque de l'annexe III.
L'obligation qui s'applique est la **transparence** (art. 50) : le front indique que les réponses sont générées par une IA et sont à vérifier sur les textes cités.

## 2. Traçabilité : d'où vient chaque réponse

| Élément | Comment on le retrouve |
|---|---|
| Textes sources | HTML français officiel d'EUR-Lex, par identifiant CELEX (32024R1689, 32016R0679, 32022R2554), téléchargé une fois à l'ingestion |
| Passages utilisés | Chaque réponse cite ses extraits `[n]`, avec article, paragraphe et lien EUR-Lex |
| Absence de source | Trois refus explicites : hors périmètre, aucun extrait utile, réponse non appuyée par les extraits |
| Déroulé d'une question | Trace Langfuse : une étape par nœud de l'agent, chaque appel au LLM avec ses entrées et sorties |
| Qualité mesurée | Golden set de 60 questions, rapport `eval/report.md`, porte de CI à 0,85 de faithfulness |
| Choix techniques | Décisions d'architecture dans `docs/adr/`, historique dans git |

## 3. Données personnelles (RGPD)

Le corpus ne contient que des textes publics. Les seules données personnelles possibles sont **celles qu'un utilisateur écrit dans sa question**.

| Où passe la question | Ce qui est gardé | Protection |
|---|---|---|
| Front (navigateur) | Rien : ni cookie, ni mesure d'audience, police servie par le site | — |
| API (Cloud Run, UE) | Rien sur disque. Logs de requêtes : IP, route, navigateur, pas le contenu. La limite de débit garde les IP en mémoire jusqu'au redémarrage de l'instance | Région `europe-west1` |
| LLM (NVIDIA NIM, API hébergée) | Selon la politique de NVIDIA | **Non masqué** : la question est envoyée telle quelle |
| Langfuse (cloud, région UE) | Question, extraits, réponse, durées | Masquage des emails, téléphones, IBAN et cartes avant l'envoi (`mask_pii`) ; ni identifiant d'utilisateur ni de session |

**Limites et choix pour une mise en production :**
- Le masquage par motifs ne reconnaît ni les noms, ni les adresses, ni les cas atypiques. Il réduit le risque sans le supprimer.
- **Durée de conservation des traces** : à fixer dans les paramètres du projet Langfuse (par exemple 30 jours), ou en supprimant les traces à la main. Sans clés Langfuse, rien n'est tracé.
- **LLM** : en banque, un modèle auto-hébergé dans l'UE ou un fournisseur avec un contrat de sous-traitance (art. 28) et des transferts encadrés. La démo utilise l'offre gratuite de NIM : à ne pas alimenter avec des données réelles.
- Le plus simple reste d'**inviter l'utilisateur à ne pas saisir de données personnelles**, ce qu'aucune question réglementaire n'exige.

## 4. Sécurité

- Clés dans `.env` (jamais commité) ou dans Secret Manager ; jamais dans l'état Terraform pour GCP.
- Conteneurs non-root ; compte de service de l'API limité à la lecture de ses secrets.
- Limite de débit (5 requêtes par minute par IP, 300 par jour) et CORS réservé au front déployé.
- Réponses affichées en Markdown sans HTML brut : pas d'injection de script par le LLM.
- Outils MCP en lecture seule.

## 5. Limites connues

Mesurées sur le golden set (détail dans `eval/report.md`) :
- **7 % de refus à tort** sur les questions couvertes : la vérification est prudente, parfois trop.
- **Ajouts tirés de la mémoire du modèle** : sur une question hors corpus (l'arrêt Schrems II), l'agent a dit ne rien trouver, puis ajouté des faits non sourcés.
- **Résultats non reproductibles** : NIM n'est pas déterministe, un écart de 1 à 3 questions entre deux exécutions est du bruit.
- **Citations** : 51 % pointent exactement le paragraphe de référence ; la plupart des autres visent un considérant ou un paragraphe voisin sur le même sujet.
- **Latence** : environ 50 s par question pour l'agent sur l'offre gratuite.

Périmètre :
- Trois règlements dans leur version publiée au Journal officiel. Ni actes délégués, ni normes techniques (RTS de DORA), ni lignes directrices (CEPD, AI Office), ni jurisprudence, ni droit national.
- Le corpus ne se met pas à jour seul : une modification des textes impose de relancer `ingest` et `index`.
- Le golden set n'a pas été relu par un juriste.

## 6. Usage recommandé

- Toujours ouvrir les articles cités avant de s'appuyer sur une réponse.
- Un refus n'est pas une réponse négative : il veut dire que les textes indexés ne suffisent pas.
- La classification AI Act est une **première orientation**, à confirmer par une analyse juridique (exceptions de l'art. 6 § 3, produits de l'annexe I).
