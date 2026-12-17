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
| Classer les personnes par risque de diabète diagnostiqué, au moment d'un bilan | Confirmé, mais le classement reste modeste (AUC privée 0,695) et, à 62 % de diabétiques, il n'évite que 18 % des tests à 90 % de rappel → utile surtout pour **l'ordre de priorité** |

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

- **Résultats** (5 folds stratifiés, graine 2026, calculés sur Kaggle CPU, `journal/experiences.csv`) :

| Essai | AUC moyenne (écart-type) | Contre son parent | Décision |
|---|---|---|---|
| E00_reference | 0,5000 (0,0000) | — | plancher |
| E01_lineaire | 0,6944 (0,0005) | +0,194, 5/5 folds | gardé |
| E02_lineaire_log1p | 0,6935 (0,0003) | −0,001, **0/5 folds** | **abandonné** |
| E03_lightgbm | 0,7274 (0,0003) | +0,033, 5/5 folds | gardé |
| E04_lightgbm_counts | 0,7279 (0,0004) | +0,0005, 5/5 folds | à confirmer |
| **E05_lightgbm_te** | **0,7303 (0,0004)** | +0,0028 contre E03 ; +0,0023 et 5/5 folds contre E04 | **retenu** |

  E05 a été lancé deux fois (session Kaggle interrompue) : score identique au millionième → calcul reproductible.

- **Budget** : 6 essais × 5 folds = **30 fits CV** + 1 test technique + 1 réentraînement par soumission. Durée à mesurer sur le test technique ; si un fit LightGBM dépasse 2 min, on travaille d'abord sur 100 000 lignes (graine 2026) **en le disant**, puis on confirme sur tout le train.
- **Score public** : retour complémentaire, **pas** critère de réglage. En cas d'écart local / public : vérifier fichier, métrique, protocole, puis documenter.
- **Sélection finale Kaggle (2 soumissions)** : la version figée dans `journal/decision.json` + une version différente et plus simple comme sécurité.
- **Décision figée** (`journal/decision.json`) : **E05_lightgbm_te**, AUC 0,7303. Soumissions tardives (`journal/soumissions.csv`) :

| Soumission | CV locale | Public | Privé |
|---|---|---|---|
| E01_lineaire (sécurité, plus simple) | 0,6944 | 0,6852 | 0,6797 |
| **E05_lightgbm_te (retenu)** | **0,7303** | **0,6979** | **0,6954** |

### Décision métier : le seuil

- Le modèle ne diagnostique pas : il décide **qui est invité à une prise de sang de confirmation**.
- Rater un diabétique coûte bien plus cher qu'un test en trop → on privilégie le **rappel**.
- **Règle** : seuil le plus haut qui garde **au moins 90 % des diabétiques détectés**, choisi sur les prédictions OOF (jamais sur le test ni le score public).
- **Seuil final : 0,439** (E05, prédictions OOF) → **81,7 %** des patients invités, **90 %** des diabétiques détectés, précision 68,7 % (1,46 prise de sang par diabétique trouvé), **62 diabétiques ratés pour 1 000** patients.
- **Équité** : au seuil 0,439, le rappel reste entre **89,6 % et 91,3 %** pour chaque genre, origine et niveau de revenu.
- Le seuil bouge à peine entre E03 (0,447 ; 81,8 % invités) et E05 (0,439 ; 81,7 %) : les gains d'AUC de quelques millièmes **ne changent rien pour l'hôpital**.
- Rapport complet : `docs/seuil_E05_final.md` (commande `python run.py seuil E05_lightgbm_te`).
- Le fichier Kaggle reste des probabilités : le seuil sert la décision, pas la soumission.

## Point C1 — validation

- [x] URL et accès vérifiés (capture « Late Submission » du 17/12/2026)
- [x] QUID rédigé en quatre réponses (U complété avec l'EDA de Kalil)
- [x] Split et métrique justifiés (EDA : pas d'effet id, décalage train/test documenté)
- [x] `python run.py check` sans erreur, `runs/inspection.md` relu (sur Kaggle, 17/12/2026 ; empreinte des données `199131861cc323e3-d11df43d01ecb8c1`)
- [x] Décision métier (seuil, rappel visé, équité) annoncée avant les résultats
- [x] Accord du binôme → `"protocol_approved": true`

## Bilan (fin de projet)

- **Ce que nous pensions au départ** : des personnes indépendantes, un split stratifié suffisant, un modèle à arbres utile pour capter les interactions, et un effet possible de l'`id` signalé par la communauté.
- **Ce que les essais ont montré** :
  - aucune variable seule ne dépasse une AUC de 0,6 : le signal est dans les **combinaisons** (LightGBM +0,033 sur la logistique) ;
  - le log n'aide pas (E02 abandonné), les fréquences aident à peine (+0,0005), l'encodage par la cible aide un peu (+0,003) ;
  - l'`id` ne porte aucun signal, mais train et test sont **décalés** (AUC adversariale 0,619) ;
  - ce décalage s'est vu sur Kaggle : CV 0,730 → privé 0,695 pour E05, contre 0,694 → 0,680 pour E01. **La CV a bien classé les modèles, mais a surestimé leur niveau**, surtout celui du modèle complexe (gain local +0,036, réel +0,016).
- **Ce que nous décidons** : nous retenons E05 pour classer les patients, avec un seuil de 0,439 (rappel 90 %). Pour un hôpital, à ce niveau d'AUC et avec 62 % de diabétiques, le modèle sert surtout à **décider qui appeler en premier** ; si une prise de sang coûte peu, tester tout le monde reste une option sérieuse.
- **Ce que nous devons encore vérifier** : E06 (E05 + fréquences), une validation qui imite le décalage (pondération par l'AUC adversariale), la calibration des probabilités, et le moment de collecte des antécédents.
- **Conclusion** : *Nous retenons E05 (LightGBM + encodage par la cible) parce que notre validation montre la meilleure AUC moyenne (0,7303, 5/5 folds devant E04). Notre score Kaggle est de 0,6979 en public et 0,6954 en privé, en soumission tardive sans classement actif. Notre principale réserve est le décalage train/test, qui rend la validation locale optimiste d'environ 0,035.*
