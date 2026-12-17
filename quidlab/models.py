"""Familles de modèles. Chaque fit repart d'un modèle neuf ; la préparation est apprise sur l'apprentissage du fold."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import METRICS

BOOSTED = {"lightgbm", "xgboost", "catboost"}


def _cols(X):
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    return [c for c in X.columns if c not in cat], cat


def _prep(X, onehot):
    num, cat = _cols(X)
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=10, max_categories=50) if onehot else \
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    steps = [("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                               ("scale", StandardScaler())] if onehot else
                              [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]), num)]
    if cat:
        steps.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="inconnu")), ("encode", enc)]), cat))
    return ColumnTransformer(steps)


def _strings(X):
    X = X.copy()
    for c in _cols(X)[1]:
        X[c] = X[c].astype(str)
    return X


def _predict(model, X, cfg):
    if cfg.metric == "roc_auc":
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def _build(name, params, cfg, X, n_estimators=None):
    task = METRICS[cfg.metric][0]
    clf = task == "classification"
    p = dict(params or {})
    if name == "dummy":
        if clf:
            return DummyClassifier(strategy="prior")
        return DummyRegressor(strategy="median" if cfg.metric == "mae" else "mean")
    if name == "linear":
        est = LogisticRegression(C=p.get("C", 0.1), max_iter=2000) if clf else Ridge(alpha=p.get("alpha", 10.0))
        return Pipeline([("prep", _prep(X, onehot=True)), ("model", est)])
    if name == "random_forest":
        kw = dict(n_estimators=p.get("n_estimators", 200), min_samples_leaf=p.get("min_samples_leaf", 20),
                  max_features=p.get("max_features", "sqrt"), n_jobs=-1, random_state=cfg.seed)
        est = RandomForestClassifier(**kw) if clf else RandomForestRegressor(**kw)
        return Pipeline([("prep", _prep(X, onehot=False)), ("model", est)])
    if name == "lightgbm":
        import lightgbm as lgb
        kw = dict(learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=1.0, n_estimators=5000, n_jobs=-1, verbose=-1, random_state=cfg.seed)
        kw.update(p)
        if n_estimators:
            kw["n_estimators"] = n_estimators
        return lgb.LGBMClassifier(**kw) if clf else lgb.LGBMRegressor(**kw)
    if name == "xgboost":
        import xgboost as xgb
        kw = dict(learning_rate=0.05, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
                  reg_lambda=1.0, n_estimators=5000, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
                  n_jobs=-1, random_state=cfg.seed)
        kw.update(p)
        if n_estimators:
            kw["n_estimators"] = n_estimators
        return xgb.XGBClassifier(**kw) if clf else xgb.XGBRegressor(**kw)
    if name == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        kw = dict(iterations=4000, learning_rate=0.08, depth=6, random_seed=cfg.seed, verbose=False, allow_writing_files=False,
                  cat_features=_cols(X)[1])
        kw.update(p)
        if n_estimators:
            kw["iterations"] = n_estimators
        return CatBoostClassifier(**kw) if clf else CatBoostRegressor(**kw)
    raise ValueError(f"modèle inconnu : {name}")


def fit_predict(name, params, cfg, Xa, ya, Xb, Xt):
    """Apprend sur (Xa, ya) ; prédit la validation Xb et le test Xt.

    Les boostings s'arrêtent tôt (early stopping) sur 10 % tirés de l'APPRENTISSAGE du fold,
    pas sur la validation : la validation reste une mesure honnête.
    """
    info = {}
    if name in BOOSTED:
        clf = METRICS[cfg.metric][0] == "classification"
        i, j = train_test_split(np.arange(len(Xa)), test_size=0.1, random_state=cfg.seed, stratify=ya if clf else None)
        A, E = Xa.iloc[i], Xa.iloc[j]
        if name == "catboost":
            A, E, Xb, Xt = _strings(A), _strings(E), _strings(Xb), _strings(Xt)
        model = _build(name, params, cfg, Xa)
        if name == "lightgbm":
            import lightgbm as lgb
            import inspect as _inspect
            if "eval_X" in _inspect.signature(model.fit).parameters:  # LightGBM >= 4.7
                model.fit(A, ya[i], eval_X=(E,), eval_y=(ya[j],), callbacks=[lgb.early_stopping(200, verbose=False)])
            else:
                model.fit(A, ya[i], eval_set=[(E, ya[j])], callbacks=[lgb.early_stopping(200, verbose=False)])
            info["best_iteration"] = int(model.best_iteration_)
        elif name == "xgboost":
            model.set_params(early_stopping_rounds=200)
            model.fit(A, ya[i], eval_set=[(E, ya[j])], verbose=False)
            info["best_iteration"] = int(model.best_iteration) + 1
        else:
            model.fit(A, ya[i], eval_set=(E, ya[j]), early_stopping_rounds=200, use_best_model=True)
            info["best_iteration"] = int(model.get_best_iteration()) + 1
    else:
        model = _build(name, params, cfg, Xa)
        model.fit(Xa, ya)
    return _predict(model, Xb, cfg), _predict(model, Xt, cfg), info


def refit_full(name, params, cfg, X, y, Xt, infos):
    """Réentraîne la configuration choisie sur tout le train (étape 6 de la recette)."""
    n_est = None
    if name in BOOSTED:
        iters = [inf["best_iteration"] for inf in infos if "best_iteration" in inf]
        n_est = max(1, int(round(np.median(iters) * 1.1)))  # +10 % : un peu plus de données qu'en CV
        if name == "catboost":
            X, Xt = _strings(X), _strings(Xt)
    model = _build(name, params, cfg, X, n_estimators=n_est)
    model.fit(X, y)
    return _predict(model, Xt, cfg), n_est
