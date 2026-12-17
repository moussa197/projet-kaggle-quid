"""Test de bout en bout sur des données FICTIVES (jamais à soumettre).

Il vérifie que le chemin technique fonctionne : chargement, folds fixes, expériences,
journal, décision, soumission contrôlée. Il ne mesure aucune qualité réelle.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _fake_project(tmp_path, metric="roc_auc", n=1200):
    shutil.copy(ROOT / "experiments.py", tmp_path / "experiments.py")
    rng = np.random.default_rng(0)
    x1, x2 = rng.normal(size=n + 400), rng.exponential(size=n + 400)
    cat = rng.choice(["A", "B", "C"], size=n + 400)
    logit = 1.2 * x1 + 0.8 * (cat == "B") - 0.5 * x2
    df = pd.DataFrame({"id": np.arange(n + 400), "x1": x1, "x2": x2.round(2), "cat": cat})
    if metric == "roc_auc":
        target = np.where(rng.random(n + 400) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    else:
        target = 3 + logit + rng.normal(0, 0.3, n + 400)
    train = df.iloc[:n].assign(cible=target[:n])
    test = df.iloc[n:]
    (tmp_path / "data").mkdir()
    train.to_csv(tmp_path / "data/train.csv", index=False)
    test.to_csv(tmp_path / "data/test.csv", index=False)
    pd.DataFrame({"id": test["id"], "cible": 0.5}).to_csv(tmp_path / "data/sample_submission.csv", index=False)
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg.update(competition="DEMO_FICTIVE", url="aucune", target="cible", metric=metric,
               task="classification" if metric == "roc_auc" else "regression",
               positive_label="Yes", split_reason="observations fictives indépendantes", protocol_approved=True)
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return tmp_path


def run(*args):
    from run import main
    return main(list(args))


def test_refuse_sans_validation(tmp_path):
    root = _fake_project(tmp_path)
    cfg = json.loads((root / "config.json").read_text())
    cfg["protocol_approved"] = False
    (root / "config.json").write_text(json.dumps(cfg))
    assert run("--root", str(root), "cv", "E00_reference") == 1


@pytest.mark.parametrize("metric", ["roc_auc", "rmse"])
def test_parcours_complet(tmp_path, metric):
    root = _fake_project(tmp_path, metric)
    r = str(root)
    assert run("--root", r, "check") == 0
    assert run("--root", r, "inspect") == 0
    assert run("--root", r, "plan", "E00_reference", "E01_lineaire", "E03_lightgbm") == 0
    assert run("--root", r, "cv", "E00_reference", "E01_lineaire", "E05_lightgbm_te") == 0
    assert run("--root", r, "compare", "E00_reference", "E01_lineaire") == 0
    assert run("--root", r, "note", "E01_lineaire", "--decision", "gardé") == 0
    assert run("--root", r, "decide", "E05_lightgbm_te", "--regle", "moyenne des folds",
               "--preuve", "test", "--limite", "données fictives") == 0
    assert run("--root", r, "submit") == 0
    journal = pd.read_csv(root / "journal/experiences.csv")
    assert len(journal) == 3 and journal["split_hash"].nunique() == 1  # même terrain pour tous
    subs = pd.read_csv(root / "journal/soumissions.csv")
    fichier = subs["fichier"].iloc[-1]
    assert run("--root", r, "status", fichier, "--statut", "évalué", "--score", "0.9") == 0
    sub = pd.read_csv(root / "runs/submissions" / fichier)
    assert list(sub.columns) == ["id", "cible"] and len(sub) == 400
    if metric == "roc_auc":
        res = json.loads((root / "runs/E01_lineaire/result.json").read_text())
        assert np.mean(res["folds"]) > 0.7  # le linéaire bat nettement la référence fictive (0,5)


def test_score_invente_refuse(tmp_path):
    root = _fake_project(tmp_path)
    r = str(root)
    run("--root", r, "cv", "E00_reference")
    run("--root", r, "decide", "E00_reference", "--regle", "x", "--preuve", "x", "--limite", "x")
    run("--root", r, "submit")
    fichier = pd.read_csv(root / "journal/soumissions.csv")["fichier"].iloc[-1]
    assert run("--root", r, "status", fichier, "--statut", "accepté", "--score", "0.99") == 1
