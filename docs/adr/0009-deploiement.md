# ADR 0009 — Déploiement : Cloud Run, images autonomes, limite de débit, porte d'évaluation

**Statut** : accepté · **Date** : 2026-12-05

## Contexte
RegAssist doit tourner en ligne comme démo publique, sans coûter cher au repos ni épuiser le quota gratuit du LLM. Chaque changement doit être vérifié automatiquement, y compris la qualité des réponses, et pas seulement le code.

## Options considérées
| Hébergement | Pour | Contre |
|---|---|---|
| **Cloud Run (GCP)** | Conteneur standard, 0 € au repos, HTTPS fourni, région UE | Démarrage à froid (~40 s avec nos modèles) |
| Azure Container Apps | Équivalent, courant en banque | Écrit et validé, mais pas déployé (un seul cloud suffit à la démo) |
| VM + Docker Compose | Simple à comprendre | Payée 24 h/24, mises à jour et TLS à gérer soi-même |
| Kubernetes (GKE/AKS) | Standard des grandes équipes | Surdimensionné pour deux conteneurs |

| Protection de l'API | Pour | Contre |
|---|---|---|
| Clé d'API | Classique entre serveurs | Le front l'enverrait depuis le navigateur : lisible par tous, donc inutile |
| **Limite de débit (par IP + globale)** | Protège le quota sans gêner un visiteur honnête | N'identifie personne |
| SSO d'entreprise (IAP, Entra ID) | La bonne réponse pour un usage interne en banque | Inadapté à une démo publique |

## Décision
- **Images Docker autonomes** : l'image de l'API embarque les modèles (~2,3 Go), téléchargés au build. Le démarrage ne dépend pas de Hugging Face et l'image est reproductible. Utilisateur non-root dans les deux images.
- **Cloud Run**, région `europe-west1` (données dans l'UE). API : 2 CPU, 4 Go, **une instance au plus**, sonde `/health` qui patiente pendant le chargement des modèles.
- **Secrets dans Secret Manager**, créés vides par Terraform et remplis avec `gcloud` : leurs valeurs ne sont jamais dans l'état Terraform. L'API a son propre compte de service, qui ne peut lire que ces secrets.
- **Limite de débit en mémoire** : 5 requêtes par minute et par IP, 300 par jour au total. Elle suffit avec une seule instance.
- **CORS** limité à l'URL du front déployé, injectée par Terraform.
- **CI** : backend, front, images et Terraform (GCP et Azure) à chaque PR. Rien n'est publié ni déployé automatiquement.
- **Porte d'évaluation** : 10 questions × 3 configurations sur le vrai LLM, échec sous 0,85 de faithfulness. Lancée seulement quand l'agent ou la recherche changent, chaque lundi (pour détecter une dérive du modèle chez le fournisseur) ou à la main : une éval complète coûte ~1 h 30 et du quota.

## Conséquences
- \+ Coût quasi nul au repos ; une seule commande (`terraform apply`) recrée tout.
- \+ Une régression de qualité de l'agent bloque la PR, comme un test qui échoue.
- − Image de l'API de 4,3 Go, premier appel en ~40 s si `api_min_instances = 0`.
- − La limite par IP se contourne en falsifiant l'en-tête `X-Forwarded-For` (uvicorn fait confiance au proxy) ; la limite globale tient quand même. Elle repart de zéro à chaque redémarrage.
- − Le front a besoin de l'URL de l'API dès son build : déploiement en deux temps (voir le README).
- − 10 questions ne remplacent pas le golden set complet : la porte détecte une chute nette, pas une baisse de 2 points.
- − Pas encore de déploiement continu (CD), pas d'état Terraform distant, pas de domaine personnalisé.
- − Qdrant Cloud gratuit suspend un cluster inactif : une requête quotidienne (GitHub Actions) le garde actif. S'il était supprimé, `regassist index` le recrée en ~30 min.
- − Azure : secrets passés en variables (présents dans l'état) ; en production, Key Vault et identité managée.
