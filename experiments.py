"""Le registre des expériences. C'est ICI qu'on ajoute un essai, AVANT de le lancer.

Règles (méthode QUID) :
- chaque essai a une hypothèse écrite (« je change… parce que je pense que… ») ;
- chaque essai change UNE chose par rapport à son parent (sinon on ne sait pas ce qui a aidé) ;
- on ne supprime pas un essai raté : il reste dans le journal.

Champs : hypothese, parent, changement, model, params, features.
Modèles : dummy, linear, random_forest, lightgbm, xgboost, catboost.
Familles de variables : log1p, counts, target_encoding (apprises dans chaque fold).
"""

EXPERIMENTS = {
    "E00_reference": dict(
        hypothese="Référence constante : point de départ mesuré. Tout modèle doit faire mieux sur les mêmes folds.",
        parent=None,
        changement="aucun (référence)",
        model="dummy",
    ),
    "E01_lineaire": dict(
        hypothese="Un modèle linéaire régularisé capte déjà une bonne partie du signal.",
        parent="E00_reference",
        changement="modèle : constant -> régression linéaire/logistique (C=0.1)",
        model="linear",
        params={"C": 0.1},
    ),
    "E02_lineaire_log1p": dict(
        hypothese="Les variables très asymétriques gênent le linéaire ; log1p devrait l'aider.",
        parent="E01_lineaire",
        changement="variables : + log1p sur les colonnes positives très asymétriques",
        model="linear",
        params={"C": 0.1},
        features=["log1p"],
    ),
    "E03_lightgbm": dict(
        hypothese="Des arbres boostés captent des seuils et des interactions que le linéaire rate.",
        parent="E01_lineaire",
        changement="modèle : linéaire -> LightGBM (early stopping interne)",
        model="lightgbm",
    ),
    "E04_lightgbm_counts": dict(
        hypothese="Sur des données synthétiques, la fréquence des valeurs exactes porte un signal.",
        parent="E03_lightgbm",
        changement="variables : + fréquence de chaque valeur numérique",
        model="lightgbm",
        features=["counts"],
    ),
    "E05_lightgbm_te": dict(
        hypothese="Le taux de la cible par valeur exacte apporte une information que les arbres ne voient pas seuls.",
        parent="E03_lightgbm",
        changement="variables : + encodage par la cible (appris dans chaque fold, K-fold interne)",
        model="lightgbm",
        features=["target_encoding"],
    ),
}
