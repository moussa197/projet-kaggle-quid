# Hypothèses et revue des essais de Kalil

## Trois propositions pour C3

Chaque essai repart de **E03_lightgbm** avec les variables d’origine, les mêmes paramètres et les mêmes plis. On ajoute une seule colonne par essai, sans cumuler les idées. Les calculs utilisent seulement la ligne du bilan, sans cible ni identifiant.

| Essai | Colonne ajoutée | Hypothèse à tester |
|---|---|---|
| E06_pression_pulsee | `systolic_bp - diastolic_bp` | Je pense que l’écart entre les deux pressions peut améliorer le classement parce qu’un arbre peut tester directement cet écart en une seule coupure. |
| E07_non_hdl | `cholesterol_total - hdl_cholesterol` | Je pense que le cholestérol non-HDL peut améliorer le classement parce que deux profils ayant le même total peuvent avoir des parts de HDL différentes. |
| E08_ratio_tg_hdl | `triglycerides / hdl_cholesterol` | Je pense que le rapport peut améliorer le classement parce qu’à triglycérides égaux, il distingue directement les profils selon leur HDL. |

**Contrôles préalables.** Les 70 écarts de pression nuls ou négatifs du train et les 48 du test restent tels quels. Ajouter un indicateur ou les corriger changerait aussi le traitement des données. Le cholestérol total ne descend jamais sous le HDL. Le HDL minimal vaut 21 dans le train et 22 dans le test. Pour de nouvelles données, refuser le calcul du rapport si le HDL est nul ou absent. Le décalage des triglycérides entre fichiers limite la portée d’un éventuel gain local.

**Avant exécution.** Le plan initial s’arrête à E05. Ces propositions ajoutent 15 entraînements sur cinq plis si le binôme les inscrit au registre et annonce un nouveau plan. Aucun résultat pour E06 à E08 à ce stade. Pour chaque essai, comparer les cinq différences d’AUC avec E03. Garder E03 si le gain moyen est inférieur à l’écart-type entre plis ou si moins de quatre plis progressent.

## Relecture du registre au 17 décembre 2026

Les six définitions dans [experiments.py](../experiments.py) comportent une hypothèse. Comparaison au parent déclaré, indépendamment de l’ordre des essais.

| Essai | Parent | Modification déclarée | Avis avant exécution |
|---|---|---|---|
| E00 | Aucun | Score constant | Référence, AUC théorique de 0,5 |
| E01 | E00 | Régression logistique | Un changement de modèle |
| E02 | E01 | Transformation log1p | Même régression, C reste à 0,1 |
| E03 | E01 | LightGBM | Un changement de modèle, sans log1p |
| E04 | E03 | Fréquences | Une famille de variables, calcul à isoler dans chaque pli |
| E05 | E03 | Encodage par la cible | Une famille de variables, vérifier les plis internes pour éviter les fuites |

**Journal.** Aucun fichier `journal/experiences.csv` dans le dépôt partagé lors de la revue. Le [rapport E03](seuil_E03_provisoire.md) documente un seuil, sans fournir les empreintes des plis. Aucune exécution ne peut donc encore être validée.

À chaque ligne reçue, comparer les empreintes `data_hash` et `split_hash` à E00. Ces codes identifient les données et le découpage. Vérifier la graine 2026, la stratification, les cinq scores ROC AUC et le statut. Relire l’hypothèse annoncée et comparer la configuration au parent. Documenter les écarts avant de comparer les scores. Un échec reste au journal.
