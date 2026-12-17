# Fiche modèle du Diabetes Prediction Challenge

**État au 17 décembre 2026.** Le binôme n’a pas encore figé le choix du modèle dans le journal partagé.

## Question, utilisateur et décision

Dans un scénario pédagogique, une équipe de dépistage classe des profils selon la probabilité de diagnostic positif lors d’un bilan. Les données synthétiques ne démontrent aucune utilité médicale.

## Compétition, cible, métrique et format de soumission

[Kaggle S5E12](https://www.kaggle.com/competitions/playground-series-s5e12) demande une probabilité de diagnostic positif entre 0 et 1 par profil. Le CSV reprend les colonnes `id,diagnosed_diabetes` dans l’ordre du modèle de soumission. La ROC AUC mesure la qualité du classement. Un score plus élevé indique un meilleur classement.

## Données, provenance, accès et limites

Chaque membre récupère les trois CSV auprès de Kaggle après acceptation des conditions. Ils restent dans `data/`, hors Git. Une ligne représente le bilan synthétique d’une personne. Le train contient 700 000 lignes et 26 colonnes, dont 24 variables explicatives, l’identifiant et le diagnostic. Le test contient 300 000 lignes sans diagnostic.

Le train compte 436 307 positifs (62,33 %) et 263 693 négatifs (37,67 %). Ces proportions décrivent ce fichier uniquement. L’[analyse descriptive](../notebooks/01_eda.ipynb) ne détecte ni valeur manquante ni profil exact répété ou partagé. On conserve les 118 mesures où la pression systolique ne dépasse pas la diastolique (70 dans le train et 48 dans le test).

## Split et informations disponibles au moment de prédire

On suppose que les mesures, habitudes et antécédents précèdent le diagnostic. Vérifier la chronologie des analyses sanguines et des antécédents avant toute utilisation réelle. Exclure toute information postérieure, la cible et l’identifiant des entrées.

La validation croisée stratifiée répartit les profils en cinq plis fixes avec la graine 2026. Chaque tour réserve 140 000 profils pour l’évaluation et utilise les 560 000 autres pour apprendre le modèle et ses transformations. Chaque profil reçoit ainsi une prédiction hors pli, issue d’un modèle qui ne l’a jamais vu.

L’[annexe de validation](../notebooks/annexe_validation.ipynb) montre une AUC de 0,49996 pour l’identifiant seul et aucune tendance durable sur vingt tranches. Aucune date ne justifie une séparation chronologique. L’indépendance des profils reste une hypothèse.

## Référence simple et choix de modèle

E00 attribue un score constant, soit une AUC théorique de 0,5. Le [contrat QUID](../QUID.md) privilégie la meilleure AUC moyenne. On conserve le modèle plus simple si le gain est inférieur à l’écart-type entre plis ou si moins de quatre plis sur cinq progressent.

## Expériences, scores et ressources

Le journal partagé ne contient encore ni résultats par pli ni décision finale. La comparaison entre essai retenu et essai écarté, les durées et la mémoire restent à documenter à partir des mesures. Voir la [revue du registre](essais_kalil.md).

## Artefacts, versions, commande de reproduction et contrat d’inférence

Pour reproduire les contrôles, exécuter les deux notebooks ci-dessus depuis la racine avec les CSV locaux, les dépendances du projet et Matplotlib. Le modèle final, sa version et sa commande d’inférence restent à préciser. Vérifier une prédiction finie par identifiant, sans réordonner les lignes du test.

## Risques, sous-groupes et erreurs connues

Sans identifiant ni cible, LightGBM reconnaît l’origine des profils avec une AUC de 0,6190. L’activité physique, les triglycérides et l’IMC contribuent le plus à cette distinction. Le score local pourrait donc surestimer la performance sur le test.

D’après le [rapport provisoire E03](seuil_E03_provisoire.md), au seuil de 0,4467, le scénario invite 81,8 % des profils et retrouve 90 % des positifs. Le rappel, proportion de positifs invités, varie de 89,5 % à 91,0 % selon l’origine déclarée. Le résultat global ne garantit donc pas 90 % dans chaque groupe. La capacité de dépistage reste inconnue.

## Signal de surveillance et action concrète

Recalculer le seuil sur les prédictions hors pli du modèle retenu. Si le rappel passe sous 90 % dans un groupe, examiner son effectif et les cas manqués puis documenter l’écart. Si le score public diverge, contrôler le fichier et les distributions avant d’interpréter l’écart. Ne pas régler le modèle sur le score public.

## Contribution de chaque membre

Kalil analyse les données et vérifie les essais. Moussa pilote le protocole, les entraînements et les soumissions. Le binôme décide du modèle final.
