# QUID — contrat du projet

À remplir **avant** toute expérience (point C1), puis à relire à la fin (bilan).
Au départ, certaines réponses sont des hypothèses : la colonne de droite dit ce que les expériences ont confirmé ou changé.

Compétition : `playground-series-s5e12` — Diabetes Prediction Challenge — https://www.kaggle.com/competitions/playground-series-s5e12
Accès et règles vérifiés le : *date* — compétition **terminée** : soumission tardive possible ? *oui / non (capture)* ; score sans classement actif.

## Q — Question

> Nous prédisons la probabilité **qu'une personne soit diagnostiquée diabétique** (`diagnosed_diabetes`) **pour chaque personne** du test, **à partir de ses informations démographiques, de mode de vie et de santé**.
> Cette prédiction pourrait aider à **décider qui inviter en priorité à un dépistage** (scénario pédagogique : données synthétiques, aucune utilité médicale démontrée).

| Réponse au départ | Confirmé ou modifié à la fin |
|---|---|
| Classer les personnes par risque de diabète diagnostiqué | |

## U — Univers

- Une ligne représente : une personne (700 000 lignes d'entraînement, 26 colonnes dont `id` et la cible).
- Les variables sont disponibles : à vérifier une par une. Une variable qui découle du diagnostic (traitement, suivi…) serait une fuite → `drop_cols`.
- Des lignes partagent-elles une personne ou une source ? Données synthétiques : a priori non, à vérifier (doublons).
- Existe-t-il un ordre temporel ? Pas de date, **mais** la communauté signale que train et test n'ont pas la même distribution et qu'un effet lié à l'`id` existe. À mesurer à l'inspection : l'`id` porte-t-il un signal ? les distributions train/test diffèrent-elles ?
- Données synthétiques générées par Kaggle à partir d'un jeu réel de diabète.
- **Split retenu (provisoire)** : aléatoire stratifié, 5 folds, graine 2026. Si l'inspection confirme un décalage lié à l'`id`, comparer avec une validation qui imite ce décalage (ex. dernières lignes par `id` en validation) avant de valider C1.

| Réponse au départ | Confirmé ou modifié à la fin |
|---|---|
| | |

## I — Indicateurs

- Métrique officielle (copiée de la page Evaluation) : ROC AUC — *recopier la phrase exacte*
- Sens : plus haut = mieux
- Ce que le fichier doit contenir : une **probabilité** ; format `id,diagnosed_diabetes` (à vérifier sur sample_submission.csv)
- Référence : modèle constant (`E00_reference`), AUC attendue 0,5
- On ne compare jamais ce score à celui d’une autre compétition.

## D — Décision

- Règle de choix, annoncée avant les résultats : *ex. meilleure moyenne par fold parmi les essais annoncés ; si l’écart est inférieur à l’écart-type des folds, on garde le plus simple.*
- Budget : *N essais × K folds = … fits, durée estimée …*
- Rôle du score public : retour complémentaire, pas critère de réglage.
- Sélection finale Kaggle (2 soumissions) : la version figée + une version différente comme sécurité.

## Point C1 — validation

- [ ] URL et accès vérifiés
- [ ] QUID rédigé en quatre réponses
- [ ] Split et métrique proposés et justifiés
- [ ] `python run.py check` sans erreur, `runs/inspection.md` relu
- [ ] Accord obtenu → `"protocol_approved": true`

## Bilan (fin de projet)

- Ce que nous pensions au départ :
- Ce que les essais ont montré :
- Ce que nous décidons maintenant :
- Ce que nous devons encore vérifier :
- Conclusion : *Nous retenons … parce que notre validation montre … Notre score public est … (ou reste indisponible). Notre principale réserve est …*
