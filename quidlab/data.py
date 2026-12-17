"""Chargement contrôlé des trois fichiers Kaggle et inspection (C2 : inspecter avant de transformer)."""
import hashlib

import numpy as np
import pandas as pd

from .config import METRICS


def file_hash(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


def load_data(cfg):
    d = cfg.data_dir
    paths = {name: d / f"{name}.csv" for name in ["train", "test", "sample_submission"]}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} introuvable. Télécharger les données sur la page Data de la compétition "
                "(après avoir accepté les règles) et les placer dans data/. Ne jamais les remplacer par des données simulées."
            )
    train = pd.read_csv(paths["train"])
    test = pd.read_csv(paths["test"])
    sample = pd.read_csv(paths["sample_submission"])
    t, i = cfg.target, cfg.id_col
    assert t in train.columns, f"cible « {t} » absente de train.csv"
    assert t not in test.columns, f"la cible « {t} » ne doit pas être dans test.csv"
    assert i in train.columns and i in test.columns, f"identifiant « {i} » absent"
    assert test[i].is_unique, "identifiants du test non uniques"
    assert list(sample.columns) == [i, t], f"sample_submission doit contenir exactement [{i}, {t}], trouvé {list(sample.columns)}"
    assert sample[i].astype(str).equals(test[i].astype(str)), "sample_submission et test.csv n'ont pas les mêmes id dans le même ordre"
    if cfg.row_limit:
        train = train.sample(n=min(int(cfg.row_limit), len(train)), random_state=cfg.seed).sort_index()
    data_hash = file_hash(paths["train"]) + "-" + file_hash(paths["test"])
    return train.reset_index(drop=True), test, sample, data_hash


def encode_target(train, cfg):
    """Renvoie y numérique et l'information pour revenir aux étiquettes d'origine."""
    raw = train[cfg.target]
    task = METRICS[cfg.metric][0]
    if task == "regression":
        return raw.astype(float).to_numpy(), None
    if cfg.metric == "roc_auc":
        pos = str(cfg.positive_label)
        if pd.api.types.is_numeric_dtype(raw):
            # cible lue en float (1.0 / 0.0) : on compare des nombres, pas du texte
            try:
                pos_num = float(cfg.positive_label)
            except (TypeError, ValueError):
                pos_num = None
            if pos_num is not None:
                labels = raw.astype(float).map(lambda v: pos if v == pos_num else str(v))
            else:
                labels = raw.astype(str)
        else:
            labels = raw.astype(str)
        if pos not in set(labels):
            raise ValueError(f"positive_label « {pos} » absent de la cible (valeurs : {sorted(set(labels))[:10]})")
        if labels.nunique() != 2:
            raise ValueError("ROC AUC binaire : la cible doit avoir exactement deux valeurs")
        return (labels == pos).astype(int).to_numpy(), {"positive_label": pos}
    classes = np.array(sorted(raw.unique(), key=str))
    mapping = {c: k for k, c in enumerate(classes)}
    return raw.map(mapping).to_numpy(), {"classes": classes}


def split_features(train, test, cfg):
    """Variables du modèle : on retire l'id, la cible et les exclusions justifiées (fuites, colonnes indisponibles)."""
    drop = {cfg.id_col, cfg.target, *cfg.drop_cols}
    if cfg.group_col:
        drop.add(cfg.group_col)
    cols = [c for c in train.columns if c not in drop]
    missing = [c for c in cols if c not in test.columns]
    assert not missing, f"colonnes absentes du test : {missing}"
    X, Xt = train[cols].copy(), test[cols].copy()
    for df in (X, Xt):
        for c in df.columns:
            if df[c].dtype == bool:
                df[c] = df[c].astype(int)
    cats = [c for c in cols if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cats:
        categories = pd.Index(sorted(set(X[c].dropna().astype(str)) | set(Xt[c].dropna().astype(str))))
        X[c] = pd.Categorical(X[c].astype("string"), categories=categories)
        Xt[c] = pd.Categorical(Xt[c].astype("string"), categories=categories)
    return X, Xt


def inspect(cfg):
    """Rapport d'inspection écrit dans runs/inspection.md (dimensions, types, cible, cardinalité, alertes de fuite)."""
    from sklearn.metrics import roc_auc_score

    train, test, sample, data_hash = load_data(cfg)
    y, _ = encode_target(train, cfg)
    X, Xt = split_features(train, test, cfg)
    lines = [f"# Inspection — {cfg.competition}", "", f"Empreinte des données : `{data_hash}`", "",
             f"- train : {train.shape[0]} lignes × {train.shape[1]} colonnes",
             f"- test : {test.shape[0]} lignes ; sample_submission conforme ({list(sample.columns)})",
             f"- doublons exacts dans train (hors id) : {int(train.drop(columns=[cfg.id_col]).duplicated().sum())}", ""]
    if METRICS[cfg.metric][0] == "classification":
        counts = train[cfg.target].astype(str).value_counts()
        lines += ["## Cible", "", "| valeur | lignes | part |", "|---|---|---|"]
        lines += [f"| {k} | {v} | {v / len(train):.4f} |" for k, v in counts.items()]
    else:
        d = train[cfg.target].describe()
        lines += ["## Cible", "", "| statistique | valeur |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in d.items()]
    lines += ["", "## Variables", "", "| variable | type | manquants | valeurs distinctes | signal seul | alerte |", "|---|---|---|---|---|---|"]
    binary = METRICS[cfg.metric][0] == "classification" and len(set(y)) == 2
    for c in X.columns:
        s = X[c]
        alert = []
        nun = s.nunique()
        signal = ""
        if binary:
            v = s.cat.codes if isinstance(s.dtype, pd.CategoricalDtype) else s
            v = pd.Series(v).fillna(pd.Series(v).median())
            if v.nunique() > 1:
                if isinstance(s.dtype, pd.CategoricalDtype):  # taux de la cible par catégorie
                    v = pd.Series(y).groupby(s.cat.codes.values).transform("mean")
                a = roc_auc_score(y, v)
                a = max(a, 1 - a)
                signal = f"AUC {a:.3f}"
                if a > 0.95:
                    alert.append("signal suspect : fuite ?")
        if isinstance(s.dtype, pd.CategoricalDtype) and nun > 500:
            alert.append("> 500 catégories : adapter l'encodage")
        if nun <= 1:
            alert.append("constante")
        lines.append(f"| {c} | {s.dtype} | {s.isna().mean():.3f} | {nun} | {signal} | {', '.join(alert)} |")
    if binary:
        a = roc_auc_score(y, train[cfg.id_col].rank())
        lines += ["", f"Signal de l'identifiant seul : AUC {max(a, 1 - a):.3f} (l'id est retiré des variables par défaut)."]
    lines += ["", "## À vérifier à la main (U de QUID)", "",
              "- Chaque variable est-elle disponible au moment de prédire ?",
              "- Des lignes partagent-elles une personne, un client, une source ? (split par groupe)",
              "- Existe-t-il un ordre temporel ? (split chronologique)"]
    cfg.runs_dir.mkdir(exist_ok=True)
    out = cfg.runs_dir / "inspection.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, "\n".join(lines)
