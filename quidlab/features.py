"""Familles de variables, toujours apprises sur la partie apprentissage du fold (jamais sur la validation)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def _numeric(X):
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


class Log1p:
    """Écrase les très grandes valeurs positives (utile surtout aux modèles linéaires)."""

    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, X, y):
        if self.cols is None:
            self.cols = [c for c in _numeric(X) if X[c].min() >= 0 and X[c].skew() > 1]
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            X[c] = np.log1p(X[c])
        return X

    fit_transform_train = lambda self, X, y: self.fit(X, y).transform(X)  # noqa: E731


class Counts:
    """Ajoute la fréquence de chaque valeur exacte, comptée sur l'apprentissage du fold."""

    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, X, y):
        self.cols = self.cols or _numeric(X)
        self.maps = {c: X[c].value_counts() for c in self.cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            X[c + "_count"] = X[c].map(self.maps[c]).fillna(0).astype(float)
        return X

    fit_transform_train = lambda self, X, y: self.fit(X, y).transform(X)  # noqa: E731


class TargetEncoding:
    """Moyenne lissée de la cible par valeur exacte.

    Lignes d'apprentissage : encodées par un K-fold interne (une ligne n'utilise jamais sa propre cible).
    Validation et test : encodés avec les statistiques de tout l'apprentissage du fold.
    """

    def __init__(self, cols=None, smoothing=20, inner_folds=5, seed=7):
        self.cols, self.smoothing, self.inner_folds, self.seed = cols, smoothing, inner_folds, seed

    def _table(self, v, y):
        g = pd.DataFrame({"v": v, "y": y}).groupby("v", observed=True).y.agg(["sum", "count"])
        return (g["sum"] + self.prior * self.smoothing) / (g["count"] + self.smoothing)

    def fit(self, X, y):
        self.cols = self.cols or list(X.columns)
        self.prior = float(np.mean(y))
        self.tables = {c: self._table(X[c].astype(str).to_numpy(), y) for c in self.cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            X[c + "_te"] = X[c].astype(str).map(self.tables[c]).astype(float).fillna(self.prior)
        return X

    def fit_transform_train(self, X, y):
        self.fit(X, y)
        out = X.copy()
        inner = KFold(self.inner_folds, shuffle=True, random_state=self.seed)
        for c in self.cols:
            v = X[c].astype(str).to_numpy()
            col = np.empty(len(X))
            for i, j in inner.split(v):
                col[j] = pd.Series(v[j]).map(self._table(v[i], y[i])).astype(float).fillna(self.prior).to_numpy()
            out[c + "_te"] = col
        return out


FAMILIES = {"log1p": Log1p, "counts": Counts, "target_encoding": TargetEncoding}


def apply_features(spec, Xa, ya, Xb, Xt):
    """spec = liste de noms ou de (nom, paramètres). Apprend chaque étape sur (Xa, ya) seulement."""
    for item in spec or []:
        name, params = (item, {}) if isinstance(item, str) else item
        step = FAMILIES[name](**params)
        Xa = step.fit_transform_train(Xa, ya)
        Xb, Xt = step.transform(Xb), step.transform(Xt)
    return Xa, Xb, Xt
