# Seuil — E03_lightgbm

Prédictions OOF (700000 lignes), part de diabétiques dans le train : 62.3 %.
Règle annoncée : seuil le plus haut qui garde un rappel >= 90 % -> **seuil = 0.4467**.

## Seuils comparés

| regle | seuil | invites_% | rappel_% | precision_% | specificite_% | diabetiques_rates_pour_1000 | tests_par_diabetique_trouve |
|---|---|---|---|---|---|---|---|
| capacite_50 | 0.6283 | 50.0 | 62.3 | 77.7 | 70.4 | 234.7 | 1.29 |
| rappel_80 | 0.5285 | 69.0 | 80.0 | 72.2 | 49.1 | 124.7 | 1.38 |
| defaut_0.5 | 0.5 | 73.9 | 84.0 | 70.9 | 42.9 | 100.0 | 1.41 |
| rappel_85 | 0.4918 | 75.2 | 85.0 | 70.5 | 41.1 | 93.5 | 1.42 |
| rappel_90 | 0.4467 | 81.8 | 90.0 | 68.6 | 31.7 | 62.3 | 1.46 |
| rappel_95 | 0.3817 | 89.4 | 95.0 | 66.2 | 19.9 | 31.2 | 1.51 |
| cout_FN5_FP1 | 0.1702 | 99.5 | 99.9 | 62.6 | 1.2 | 0.6 | 1.6 |

## Rappel par sous-groupe au seuil 0.4467

| variable | groupe | effectif | taux_diabete_% | rappel_% | invites_% | precision_% |
|---|---|---|---|---|---|---|
| gender | Female | 363237 | 62.2 | 89.9 | 81.8 | 68.4 |
| gender | Male | 333085 | 62.4 | 90.1 | 81.8 | 68.7 |
| gender | Other | 3678 | 64.1 | 90.2 | 82.8 | 69.8 |
| ethnicity | Asian | 60120 | 62.8 | 90.6 | 82.6 | 68.9 |
| ethnicity | Black | 106301 | 62.4 | 90.0 | 81.8 | 68.6 |
| ethnicity | Hispanic | 129984 | 61.6 | 89.5 | 80.9 | 68.1 |
| ethnicity | Other | 17442 | 63.6 | 91.0 | 83.7 | 69.1 |
| ethnicity | White | 386153 | 62.4 | 90.0 | 81.9 | 68.6 |
| income_level | High | 17234 | 62.4 | 89.8 | 82.0 | 68.3 |
| income_level | Low | 85803 | 63.0 | 90.6 | 83.1 | 68.8 |
| income_level | Lower-Middle | 178570 | 62.7 | 90.4 | 82.4 | 68.8 |
| income_level | Middle | 290557 | 62.0 | 89.6 | 81.3 | 68.4 |
| income_level | Upper-Middle | 127836 | 62.0 | 89.8 | 81.3 | 68.5 |
