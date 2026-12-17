# Seuil — E05_lightgbm_te

Prédictions OOF (700000 lignes), part de diabétiques dans le train : 62.3 %.
Règle annoncée : seuil le plus haut qui garde un rappel >= 90 % -> **seuil = 0.4393**.

## Seuils comparés

| regle | seuil | invites_% | rappel_% | precision_% | specificite_% | diabetiques_rates_pour_1000 | tests_par_diabetique_trouve |
|---|---|---|---|---|---|---|---|
| capacite_50 | 0.6314 | 50.0 | 62.5 | 77.9 | 70.7 | 233.7 | 1.28 |
| rappel_80 | 0.5267 | 68.8 | 80.0 | 72.5 | 49.7 | 124.7 | 1.38 |
| defaut_0.5 | 0.5 | 73.1 | 83.5 | 71.2 | 44.2 | 102.8 | 1.4 |
| rappel_85 | 0.4876 | 75.0 | 85.0 | 70.7 | 41.6 | 93.5 | 1.42 |
| rappel_90 | 0.4393 | 81.7 | 90.0 | 68.7 | 32.1 | 62.3 | 1.46 |
| rappel_95 | 0.3729 | 89.2 | 95.0 | 66.4 | 20.4 | 31.2 | 1.51 |

## Rappel par sous-groupe au seuil 0.4393

| variable | groupe | effectif | taux_diabete_% | rappel_% | invites_% | precision_% |
|---|---|---|---|---|---|---|
| gender | Female | 363237 | 62.2 | 89.9 | 81.7 | 68.5 |
| gender | Male | 333085 | 62.4 | 90.0 | 81.7 | 68.8 |
| gender | Other | 3678 | 64.1 | 91.3 | 84.1 | 69.6 |
| ethnicity | Asian | 60120 | 62.8 | 90.4 | 82.2 | 69.1 |
| ethnicity | Black | 106301 | 62.4 | 90.1 | 81.8 | 68.7 |
| ethnicity | Hispanic | 129984 | 61.6 | 89.6 | 81.0 | 68.2 |
| ethnicity | Other | 17442 | 63.6 | 90.8 | 83.0 | 69.6 |
| ethnicity | White | 386153 | 62.4 | 90.0 | 81.7 | 68.7 |
| income_level | High | 17234 | 62.4 | 90.1 | 81.8 | 68.6 |
| income_level | Low | 85803 | 63.0 | 90.4 | 82.6 | 69.0 |
| income_level | Lower-Middle | 178570 | 62.7 | 90.4 | 82.1 | 69.0 |
| income_level | Middle | 290557 | 62.0 | 89.7 | 81.3 | 68.4 |
| income_level | Upper-Middle | 127836 | 62.0 | 89.8 | 81.2 | 68.6 |
