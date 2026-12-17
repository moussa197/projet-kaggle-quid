"""Décision métier : choisir un seuil sur les prédictions OOF (jamais sur le test ni le score public).

L'AUC dit si le modèle classe bien. Le seuil dit QUI est concerné par l'action
(ici : qui est invité à un test sanguin de confirmation).
"""
import json

import numpy as np
import pandas as pd

from .data import encode_target, load_data


def confusion_at(y, p, s):
    pred = p >= s
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return tp, fp, fn, tn


def row_at(y, p, s):
    tp, fp, fn, tn = confusion_at(y, p, s)
    n = len(y)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    return {
        "seuil": round(float(s), 4),
        "invites_%": round(100 * (tp + fp) / n, 1),
        "rappel_%": round(100 * tp / (tp + fn), 1) if tp + fn else float("nan"),
        "precision_%": round(100 * prec, 1),
        "specificite_%": round(100 * tn / (tn + fp), 1) if tn + fp else float("nan"),
        "diabetiques_rates_pour_1000": round(1000 * fn / n, 1),
        "tests_par_diabetique_trouve": round(1 / prec, 2) if prec == prec and prec > 0 else float("nan"),
    }


def threshold_for_recall(y, p, target):
    """Seuil le plus haut qui garde un rappel >= target (on invite le moins de monde possible)."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))  # nombre de diabétiques à attraper
    return float(pos[k - 1])


def threshold_for_capacity(p, share):
    """Seuil qui invite exactement la part `share` des patients les plus à risque."""
    return float(np.quantile(p, 1 - share))


def threshold_for_cost(y, p, cost_fn, cost_fp):
    """Seuil qui minimise cost_fn * FN + cost_fp * FP."""
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 1001)))
    costs = []
    for s in grid:
        tp, fp, fn, tn = confusion_at(y, p, s)
        costs.append(cost_fn * fn + cost_fp * fp)
    return float(grid[int(np.argmin(costs))])


def subgroup_table(df, y, p, s, cols):
    rows = []
    for c in cols:
        for v, idx in df.groupby(c).indices.items():
            r = row_at(y[idx], p[idx], s)
            rows.append({"variable": c, "groupe": str(v), "effectif": len(idx),
                         "taux_diabete_%": round(100 * y[idx].mean(), 1),
                         "rappel_%": r["rappel_%"], "invites_%": r["invites_%"], "precision_%": r["precision_%"]})
    return pd.DataFrame(rows)


def _md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def report(cfg, exp, recall=0.90, capacity=None, cost_fn=None, cost_fp=1.0, groups=()):
    out = cfg.runs_dir / exp
    oof_path = out / "oof.npy"
    if not oof_path.is_file():
        raise FileNotFoundError(f"{oof_path} introuvable : lancer d'abord python run.py cv {exp}")
    train, _, _, _ = load_data(cfg)
    y, _ = encode_target(train, cfg)
    p = np.load(oof_path)
    assert len(p) == len(y), "OOF et train n'ont pas la même longueur (row_limit changé ?)"

    choices = {"defaut_0.5": 0.5, f"rappel_{int(recall * 100)}": threshold_for_recall(y, p, recall)}
    if capacity:
        choices[f"capacite_{int(capacity * 100)}"] = threshold_for_capacity(p, capacity)
    if cost_fn:
        choices[f"cout_FN{cost_fn:g}_FP{cost_fp:g}"] = threshold_for_cost(y, p, cost_fn, cost_fp)
    for r in (0.80, 0.85, 0.95):
        choices.setdefault(f"rappel_{int(r * 100)}", threshold_for_recall(y, p, r))

    table = pd.DataFrame([{"regle": k, **row_at(y, p, s)} for k, s in choices.items()])
    table = table.sort_values("seuil", ascending=False).reset_index(drop=True)
    chosen = choices[f"rappel_{int(recall * 100)}"]
    sub = subgroup_table(train, y, p, chosen, [g for g in groups if g in train.columns])

    base = round(100 * y.mean(), 1)
    text = [f"# Seuil — {exp}", "",
            f"Prédictions OOF ({len(y)} lignes), part de diabétiques dans le train : {base} %.",
            f"Règle annoncée : seuil le plus haut qui garde un rappel >= {int(recall * 100)} % -> **seuil = {chosen:.4f}**.", "",
            "## Seuils comparés", "", _md(table), ""]
    if len(sub):
        text += [f"## Rappel par sous-groupe au seuil {chosen:.4f}", "", _md(sub), ""]
    text = "\n".join(text)
    (out / "seuil.md").write_text(text, encoding="utf-8")
    (out / "seuil.json").write_text(json.dumps({"experiment": exp, "rule": f"rappel >= {recall}",
                                                 "threshold": chosen, "table": table.to_dict("records")},
                                                indent=1, ensure_ascii=False), encoding="utf-8")
    return out / "seuil.md", text
