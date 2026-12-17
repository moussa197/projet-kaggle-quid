# QUID — contrat du projet

À remplir **avant** toute expérience (point C1), puis à relire à la fin (bilan).
Au départ, certaines réponses sont des hypothèses : la colonne de droite dit ce que les expériences ont confirmé ou changé.

- Compétition : `playground-series-s5e12` — Diabetes Prediction Challenge — https://www.kaggle.com/competitions/playground-series-s5e12
- Équipe : Moussa (protocole, expériences, soumissions) · Kalil (EDA, vérification des essais)
- Statut : compétition **terminée** (1er déc. 2025 → 1er janv. 2026, 4 206 équipes). **Soumission tardive possible** : bouton « Late Submission » présent, capture du 17/12/2026. Un score tardif n'a **pas de classement actif** : on ne parlera pas de « place ».

## Q — Question

> **Nous prédisons** la probabilité qu'une personne soit diagnostiquée diabétique (`diagnosed_diabetes`, 0/1) **pour** chaque personne du jeu de test (une ligne = une personne),
> **au moment** d'un bilan de santé de routine, avant tout test de diagnostic du diabète, avec seulement ce qui est connu à cet instant (démographie, mode de vie, mesures de santé, antécédents).
> **Cette prédiction pourrait aider à** classer les personnes par niveau de risque pour inviter en priorité les plus à risque à un dépistage.

Limites dites dès le départ : données **synthétiques** (générées par Kaggle), donc aucune utilité médicale démontrée ; l'AUC mesure un classement, pas une décision (le seuil dépendrait de la capacité de dépistage, non fournie ici).

| Réponse au départ | Confirmé ou modifié à la fin |
|---|---|
| Classer les personnes par risque de diabète diagnostiqué, au moment d'un bilan | |

## U — Univers *(partie de Kalil : conclusions de l'EDA, `notebooks/01_eda.ipynb`)*

- Une ligne représente : une personne (train 700 000 lignes × 26 colonnes, dont `id` et la cible).
- Disponibles au moment de prédire : à vérifier variable par variable. Toute variable qui découle du diagnostic (traitement, suivi…) serait une **fuite** → `drop_cols`.
- Lignes liées (même personne, même source) : données synthétiques, a priori non — vérifier les doublons.
- Ordre / décalage : pas de date, **mais** un décalage train/test et un effet lié à l'`id` sont signalés par la communauté. À mesurer : AUC adversariale train/test, taux de diabète par tranche d'`id`.
- **Split proposé (provisoire)** : validation croisée **stratifiée, 5 folds, graine 2026**, `id` retiré des variables. Si l'EDA confirme un décalage lié à l'`id`, on compare avec une validation qui l'imite (dernières lignes par `id`) **avant** de valider C1.

Conclusion de l'EDA (Kalil, `notebooks/annexe_validation.ipynb`) :
- **Une ligne** = le bilan synthétique d'une personne avant dépistage (mesures, habitudes, antécédents supposés disponibles à cet instant). 62,33 % de positifs, aucun manque, aucun doublon, aucun profil partagé train/test.
- **Fuites** : aucune alerte, la meilleure variable seule atteint une AUC de 0,597 (activité physique). À confirmer : le moment de collecte des antécédents et des analyses sanguines.
- **Décalage train/test = oui** : AUC adversariale hors pli **0,619** (activité physique, triglycérides, IMC). **L'id ne porte pas de signal** : AUC de l'id seul 0,49996, taux stable entre 61,9 % et 62,8 % sur 20 tranches.
- **Split retenu = stratifié 5 folds, graine 2026, sans id**, parce qu'aucune tendance selon l'id ne justifie une validation « derniers id ». **Conséquence** : le score local peut être optimiste pour le test ; l'écart local / public sera mesuré et documenté, pas corrigé en réglant sur le public.

| Réponse au départ | Confirmé ou modifié à la fin |
|---|---|
| Personnes indépendantes, split stratifié 5 folds | Confirmé (pas d'effet id) ; décalage train/test réel (AUC adversariale 0,619) → portée du score à nuancer |

## I — Indicateurs

- Métrique officielle (page Overview, relevée le 17/12/2026) : **ROC AUC**.
  - Objectif officiel (vu avec la traduction automatique du navigateur) : « Prédire la probabilité qu'un patient soit diagnostiqué avec le diabète ».
  - Tag de la compétition : **Roc Auc Score**.
  - ⚠️ La section *Evaluation* ne contient que le texte modèle de Kaggle (« Voici un exemple d'une page d'évaluation typique »), sans phrase de métrique. La métrique est donc établie par le tag officiel et l'objectif ; à confirmer par le premier score reçu (une soumission constante doit donner 0,5).
- Sens : **plus haut = mieux** (0,5 = hasard, 1 = parfait).
- Fichier attendu : une **probabilité** dans [0, 1] par `id` ; colonnes `id,diagnosed_diabetes` (à confirmer sur `sample_submission.csv`). Jamais de 0/1.
- Référence : modèle constant `E00_reference`, AUC attendue 0,5. Tout modèle doit battre cette référence sur **les mêmes folds**.
- Repère externe (non comparable tel quel) : des notebooks publics annoncent ≈ 0,72 en validation locale ; un projet public a 0,728 en local mais 0,685 sur le classement public → le décalage train/test peut rendre la CV optimiste.
- On ne compare jamais ce score à celui d'une autre compétition (ex. 0,958 en fraude S6E11).

## D — Décision

- **Règle de choix, annoncée avant les résultats** : on retient l'essai avec la **meilleure moyenne d'AUC par fold** parmi les essais annoncés dans le plan. Si l'écart avec un essai plus simple est inférieur à l'écart-type entre folds, ou s'il n'apparaît pas dans au moins 4 folds sur 5, on garde **le plus simple**.
- **Plan d'essais annoncé** (une modification à la fois) :

| Essai | Modification | Hypothèse |
|---|---|---|
| E00_reference | modèle constant | point de départ, AUC ≈ 0,5 |
| E01_lineaire | régression logistique | un modèle simple capte déjà l'essentiel du signal |
| E02_lineaire_log1p | + log des variables asymétriques | les variables très étirées gênent le linéaire |
| E03_lightgbm | LightGBM | les interactions (âge × IMC…) apportent du signal |
| E04_lightgbm_counts | + fréquences des valeurs | la fréquence d'une valeur porte un signal (vu en S6E11) |
| E05_lightgbm_te | + encodage par la cible (dans le fold) | les catégories ont un effet mieux résumé par leur taux |

- **Budget** : 6 essais × 5 folds = **30 fits CV** + 1 test technique + 1 réentraînement par soumission. Durée à mesurer sur le test technique ; si un fit LightGBM dépasse 2 min, on travaille d'abord sur 100 000 lignes (graine 2026) **en le disant**, puis on confirme sur tout le train.
- **Score public** : retour complémentaire, **pas** critère de réglage. En cas d'écart local / public : vérifier fichier, métrique, protocole, puis documenter.
- **Sélection finale Kaggle (2 soumissions)** : la version figée dans `journal/decision.json` + une version différente et plus simple comme sécurité.

### Décision métier : le seuil

- Le modèle ne diagnostique pas : il décide **qui est invité à une prise de sang de confirmation**.
- Rater un diabétique coûte bien plus cher qu'un test en trop → on privilégie le **rappel**.
- **Règle** : seuil le plus haut qui garde **au moins 90 % des diabétiques détectés**, choisi sur les prédictions OOF (jamais sur le test ni le score public).
- **Seuil provisoire : 0,447** (LightGBM, AUC 0,727) → 82 % des patients invités, 90 % des diabétiques détectés.
- Le fichier Kaggle reste des probabilités : le seuil sert la décision, pas la soumission.

## Point C1 — validation

- [x] URL et accès vérifiés (capture « Late Submission » du 17/12/2026)
- [x] QUID rédigé en quatre réponses (U complété avec l'EDA de Kalil)
- [x] Split et métrique justifiés (EDA : pas d'effet id, décalage train/test documenté)
- [ ] `python run.py check` sans erreur, `runs/inspection.md` relu
- [x] Décision métier (seuil, rappel visé, équité) annoncée avant les résultats
- [ ] Accord du binôme / du prof → `"protocol_approved": true`

## Bilan (fin de projet)

- Ce que nous pensions au départ :
- Ce que les essais ont montré :
- Ce que nous décidons maintenant :
- Ce que nous devons encore vérifier :
- Conclusion : *Nous retenons … parce que notre validation montre … Notre score public est … (ou reste indisponible). Notre principale réserve est …*
