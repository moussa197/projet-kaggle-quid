"""Plan, validation croisée, journal, comparaison, décision figée, soumission contrôlée."""
import csv
import getpass
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import METRICS
from .data import encode_target, load_data, split_features
from .features import apply_features
from .metrics import score
from .models import BOOSTED, fit_predict, refit_full
from .protocol import get_folds

JOURNAL_COLUMNS = [
    "experiment_id", "date", "author", "competition", "hypothesis", "parent", "change", "code_hash",
    "data_hash", "split_hash", "split", "configuration", "seed", "official_metric", "metric_value",
    "metric_std", "folds_scores", "oof_metric", "seconds", "peak_memory_mb", "status", "decision", "next_hypothesis",
]


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _author():
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return "inconnu"


def _peak_memory_mb():
    """Pic mémoire du processus (pas seulement la taille d'un tableau)."""
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:
        try:
            import psutil
            info = psutil.Process().memory_info()
            return round(getattr(info, "peak_wset", info.rss) / 2**20, 1)
        except ImportError:
            return "non mesuré"


def _code_hash(spec):
    h = hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode())
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def load_experiments(cfg):
    import importlib.util
    spec = importlib.util.spec_from_file_location("experiments", cfg.root / "experiments.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k, e in mod.EXPERIMENTS.items():
        for field in ["hypothese", "changement", "model"]:
            if not e.get(field):
                raise ValueError(f"{k} : champ « {field} » obligatoire (une expérience commence par une hypothèse)")
    return mod.EXPERIMENTS


def _journal_path(cfg):
    cfg.journal_dir.mkdir(exist_ok=True)
    return cfg.journal_dir / "experiences.csv"


def read_journal(cfg):
    p = _journal_path(cfg)
    return pd.read_csv(p, dtype=str) if p.is_file() else pd.DataFrame(columns=JOURNAL_COLUMNS)


def _append_journal(cfg, row):
    p = _journal_path(cfg)
    new = not p.is_file()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=JOURNAL_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in JOURNAL_COLUMNS})


def plan(cfg, exp_ids):
    """Écrit le plan AVANT de lancer : candidats, nombre de fits, durée estimée."""
    exps = load_experiments(cfg)
    journal = read_journal(cfg)
    k = int(cfg.n_folds)
    rows, total_fits, total_s = [], 0, 0.0
    for e in exp_ids:
        if e not in exps:
            raise KeyError(f"{e} n'est pas dans experiments.py")
        fits = k + 1  # k folds + 1 réentraînement si l'essai est retenu
        past = journal[journal["configuration"].fillna("").str.contains(f'"model": "{exps[e]["model"]}"', regex=False)]
        per_fit = float(pd.to_numeric(past["seconds"], errors="coerce").median()) / k if len(past) else None
        est = per_fit * fits if per_fit else None
        total_fits += fits
        total_s += est or 0
        rows.append({"experiment_id": e, "fits": fits, "estimation_s": round(est, 1) if est else "inconnue (lancer d'abord un petit test)"})
    record = {"date": _now(), "competition": cfg.competition, "essais": rows, "fits_total": total_fits,
              "duree_estimee_min": round(total_s / 60, 1) if total_s else "inconnue",
              "regle": "moyenne de la métrique par fold, mêmes folds, annoncée avant les résultats"}
    with open(cfg.journal_dir / "plans.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def run_experiment(cfg, exp_id, author=None):
    exps = load_experiments(cfg)
    if exp_id not in exps:
        raise KeyError(f"{exp_id} n'est pas dans experiments.py")
    spec = exps[exp_id]
    train, test, sample, data_hash = load_data(cfg)
    y, _ = encode_target(train, cfg)
    X, Xt = split_features(train, test, cfg)
    pairs, fold, split_hash = get_folds(train, y, cfg, data_hash)
    oof = np.full(len(y), np.nan)
    test_pred = np.zeros(len(Xt))
    fold_scores, infos = [], []
    t0 = time.time()
    for f, (a, b) in enumerate(pairs):
        Xa, Xb, Xtf = apply_features(spec.get("features"), X.iloc[a], y[a], X.iloc[b], Xt)
        pv, pt, info = fit_predict(spec["model"], spec.get("params"), cfg, Xa, y[a], Xb, Xtf)
        oof[b] = pv
        if METRICS[cfg.metric][0] == "regression" or cfg.metric == "roc_auc":
            test_pred += np.asarray(pt, dtype=float) / len(pairs)
        s = score(cfg.metric, y[b], pv)
        fold_scores.append(s)
        infos.append(info)
        print(f"  {exp_id} fold {f + 1}/{len(pairs)} : {cfg.metric} = {s:.5f} {info or ''}", flush=True)
    seconds = round(time.time() - t0, 1)
    seen = ~np.isnan(oof)
    out = cfg.runs_dir / exp_id
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof)
    np.save(out / "test_cv.npy", test_pred)
    result = {"experiment_id": exp_id, "metric": cfg.metric, "folds": fold_scores,
              "mean": float(np.mean(fold_scores)), "std": float(np.std(fold_scores)),
              "oof": score(cfg.metric, y[seen], oof[seen]), "seconds": seconds, "infos": infos,
              "split_hash": split_hash, "data_hash": data_hash}
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    config_txt = json.dumps({"model": spec["model"], "params": spec.get("params", {}), "features": spec.get("features", [])},
                            ensure_ascii=False)
    _append_journal(cfg, {
        "experiment_id": exp_id, "date": _now(), "author": author or _author(), "competition": cfg.competition,
        "hypothesis": spec["hypothese"], "parent": spec.get("parent") or "", "change": spec["changement"],
        "code_hash": _code_hash(spec), "data_hash": data_hash, "split_hash": split_hash, "split": cfg.split,
        "configuration": config_txt, "seed": cfg.seed, "official_metric": cfg.metric,
        "metric_value": f"{result['mean']:.6f}", "metric_std": f"{result['std']:.6f}",
        "folds_scores": " ".join(f"{s:.6f}" for s in fold_scores), "oof_metric": f"{result['oof']:.6f}",
        "seconds": seconds, "peak_memory_mb": _peak_memory_mb(), "status": "terminé",
        "decision": "à décider", "next_hypothesis": ""})
    return result


def load_result(cfg, exp_id):
    p = cfg.runs_dir / exp_id / "result.json"
    if not p.is_file():
        raise FileNotFoundError(f"{exp_id} n'a pas encore tourné (python run.py cv {exp_id})")
    return json.loads(p.read_text(encoding="utf-8"))


def compare(cfg, a, b):
    """Écart fold par fold : une moyenne cache plusieurs histoires."""
    ra, rb = load_result(cfg, a), load_result(cfg, b)
    if ra["split_hash"] != rb["split_hash"]:
        raise RuntimeError("Comparaison refusée : les deux essais n'ont pas les mêmes folds (empreintes différentes).")
    sign = 1 if cfg.greater else -1
    rows = []
    for k, (x, z) in enumerate(zip(ra["folds"], rb["folds"])):
        rows.append({"fold": k + 1, a: round(x, 6), b: round(z, 6), "écart (b - a)": round(z - x, 6),
                     "b meilleur ?": "oui" if sign * (z - x) > 0 else "non"})
    df = pd.DataFrame(rows)
    wins = int((df["b meilleur ?"] == "oui").sum())
    gap = rb["mean"] - ra["mean"]
    verdict = (f"{b} fait mieux que {a} sur {wins}/{len(df)} folds ; écart moyen {gap:+.6f}. "
               + ("Gain régulier." if wins == len(df) and sign * gap > 0 else
                  "Gain irrégulier ou minuscule : conclusion prudente." if sign * gap > 0 else
                  f"Pas de gain : on garde {a}."))
    return df, verdict


def decide(cfg, exp_id, regle, preuve, limite):
    """Fige la version retenue (decision.json). Toute modification ultérieure = nouvelle version."""
    r = load_result(cfg, exp_id)
    spec = load_experiments(cfg)[exp_id]
    decision = {"date": _now(), "competition": cfg.competition, "experience_retenue": exp_id,
                "regle_de_choix": regle, "preuve": preuve, "limite": limite,
                "metrique": cfg.metric, "moyenne_folds": r["mean"], "scores_folds": r["folds"],
                "split_hash": r["split_hash"], "data_hash": r["data_hash"], "configuration": spec,
                "statut_du_score": "résultat de développement (la sélection a utilisé cette validation)"}
    path = cfg.journal_dir / "decision.json"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        archive = cfg.journal_dir / f"decision_{old['date'].replace(':', '-')}.json"
        archive.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")
    path.write_text(json.dumps(decision, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def check_submission(path, sample, cfg):
    """Relit le fichier écrit et vérifie tout ce qu'un to_csv sans erreur ne prouve pas."""
    sub = pd.read_csv(path, dtype={cfg.id_col: str})
    ref_ids = sample[cfg.id_col].astype(str).reset_index(drop=True)
    assert list(sub.columns) == list(sample.columns), "colonnes différentes de sample_submission"
    assert len(sub) == len(sample), "nombre de lignes différent"
    assert sub[cfg.id_col].equals(ref_ids), "identifiants absents ou dans un autre ordre"
    assert not sub.isna().any().any(), "valeurs manquantes"
    v = sub[cfg.target]
    if cfg.metric == "roc_auc":
        assert np.isfinite(v).all() and v.between(0, 1).all(), "probabilités hors de [0, 1]"
        assert not (v.nunique() == 2 and set(v.unique()) <= {0, 1}), "des 0/1 au lieu de probabilités : l'AUC demande des scores continus"
        if v.nunique() == 1:
            print("Attention : prédiction constante (normal pour la référence, AUC attendue 0,5).")
    elif METRICS[cfg.metric][0] == "regression":
        assert np.isfinite(v).all(), "valeurs infinies"
    return True


def submit(cfg, mode="refit"):
    path = cfg.journal_dir / "decision.json"
    if not path.is_file():
        raise FileNotFoundError("Aucune décision figée : lancer d'abord `python run.py decide ...`")
    decision = json.loads(path.read_text(encoding="utf-8"))
    exp_id, spec = decision["experience_retenue"], decision["configuration"]
    train, test, sample, data_hash = load_data(cfg)
    if data_hash != decision["data_hash"]:
        raise RuntimeError("Les données ont changé depuis la décision : refaire la comparaison.")
    y, enc = encode_target(train, cfg)
    X, Xt = split_features(train, test, cfg)
    if mode == "refit":
        Xa, _, Xtf = apply_features(spec.get("features"), X, y, X.iloc[:1], Xt)
        infos = load_result(cfg, exp_id)["infos"]
        pred, n_est = refit_full(spec["model"], spec.get("params"), cfg, Xa, y, Xtf, infos)
        note = f"réentraîné sur tout le train ({len(y)} lignes)" + (f", {n_est} arbres" if n_est else "")
    else:
        if not (cfg.metric == "roc_auc" or METRICS[cfg.metric][0] == "regression"):
            raise ValueError("mode folds : seulement pour des probabilités ou des valeurs")
        pred = np.load(cfg.runs_dir / exp_id / "test_cv.npy")
        note = "moyenne des modèles des folds"
    pred = np.asarray(pred)
    if enc and "classes" in enc:
        pred = enc["classes"][pred.astype(int)]
    sub = sample.copy()
    sub[cfg.target] = pred
    folder = cfg.runs_dir / "submissions"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"submission_{exp_id}_{datetime.now():%Y%m%d_%H%M}.csv"
    sub.to_csv(folder / name, index=False)
    check_submission(folder / name, sample, cfg)
    log = cfg.journal_dir / "soumissions.csv"
    new = not log.is_file()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "fichier", "experience", "mode", "cv_moyenne", "statut", "score_public", "note"])
        w.writerow([_now(), name, exp_id, note, f"{decision['moyenne_folds']:.6f}", "créé", "", ""])
    return folder / name, note


def record_status(cfg, fichier, statut, score_public=None, note=""):
    """Note le statut RÉEL reçu sur Kaggle : créé / accepté / évalué / refusé. Jamais de score inventé."""
    allowed = {"créé", "accepté", "évalué", "refusé", "en attente"}
    if statut not in allowed:
        raise ValueError(f"statut parmi {sorted(allowed)}")
    if statut != "évalué" and score_public is not None:
        raise ValueError("un score public n'existe que pour une soumission évaluée")
    log = cfg.journal_dir / "soumissions.csv"
    df = pd.read_csv(log, dtype=str)
    mask = df["fichier"] == fichier
    if not mask.any():
        raise KeyError(f"{fichier} absent de journal/soumissions.csv")
    df.loc[mask, "statut"] = statut
    df.loc[mask, "score_public"] = "" if score_public is None else str(score_public)
    if note:
        df.loc[mask, "note"] = note
    df.to_csv(log, index=False)
    return df[mask]


def set_decision(cfg, exp_id, decision, next_hypothesis=""):
    """Complète la colonne décision du journal (gardé / abandonné / à confirmer) pour la dernière ligne de l'essai."""
    p = _journal_path(cfg)
    df = pd.read_csv(p, dtype=str)
    idx = df.index[df["experiment_id"] == exp_id]
    if not len(idx):
        raise KeyError(exp_id)
    df.loc[idx[-1], "decision"] = decision
    if next_hypothesis:
        df.loc[idx[-1], "next_hypothesis"] = next_hypothesis
    df.to_csv(p, index=False)


__all__ = ["plan", "run_experiment", "compare", "decide", "submit", "record_status", "set_decision", "read_journal", "BOOSTED"]
