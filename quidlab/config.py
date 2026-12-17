"""Lecture et contrôle de config.json : le contrat QUID du projet (point C1)."""
import json
from dataclasses import dataclass, field
from pathlib import Path

PLACEHOLDER = "A_COMPLETER"

# métrique -> (type de tâche, plus haut = mieux, ce que le modèle doit prédire)
METRICS = {
    "roc_auc": ("classification", True, "probabilité de la classe positive"),
    "accuracy": ("classification", True, "classe"),
    "f1_macro": ("classification", True, "classe"),
    "mae": ("regression", False, "valeur"),
    "rmse": ("regression", False, "valeur"),
    "rmsle": ("regression", False, "valeur positive"),
}
SPLITS = {"stratified", "random", "group", "time"}


class ConfigError(ValueError):
    pass


@dataclass
class Config:
    root: Path
    raw: dict = field(repr=False)

    def __getattr__(self, name):
        raw = self.__dict__.get("raw", {})
        if name in raw:
            return raw[name]
        raise AttributeError(name)

    @property
    def data_dir(self):
        return self.root / "data"

    @property
    def runs_dir(self):
        return self.root / "runs"

    @property
    def journal_dir(self):
        return self.root / "journal"

    @property
    def greater(self):
        return METRICS[self.metric][1]


def load_config(root=".", require_approved=False):
    root = Path(root).resolve()
    path = root / "config.json"
    if not path.is_file():
        raise ConfigError(f"config.json introuvable dans {root}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg = Config(root=root, raw=raw)
    problems = check_config(cfg)
    if require_approved:
        if problems:
            raise ConfigError("config.json incomplet :\n- " + "\n- ".join(problems))
        if raw.get("protocol_approved") is not True:
            raise ConfigError(
                "Protocole non validé. Remplir QUID.md et config.json, lancer `python run.py inspect`, "
                "faire valider le point C1, puis passer \"protocol_approved\": true."
            )
    return cfg


def check_config(cfg):
    """Liste les problèmes du contrat (vide = complet)."""
    raw, problems = cfg.raw, []
    for key in ["competition", "url", "target", "id_col", "metric", "split", "split_reason"]:
        value = raw.get(key)
        if value in (None, "") or (isinstance(value, str) and PLACEHOLDER in value):
            problems.append(f"« {key} » à compléter")
    metric = raw.get("metric")
    if metric not in METRICS:
        problems.append(f"métrique inconnue « {metric} » (choix : {', '.join(METRICS)})")
    elif raw.get("task") and raw["task"] != METRICS[metric][0]:
        problems.append(f"la métrique {metric} correspond à une tâche {METRICS[metric][0]}, pas {raw['task']}")
    if raw.get("split") not in SPLITS:
        problems.append(f"split inconnu « {raw.get('split')} » (choix : {', '.join(sorted(SPLITS))})")
    if raw.get("split") == "group" and not raw.get("group_col"):
        problems.append("split par groupe : renseigner group_col")
    if raw.get("split") == "time" and not raw.get("time_col"):
        problems.append("split temporel : renseigner time_col")
    if int(raw.get("n_folds", 0)) < 2:
        problems.append("n_folds doit valoir au moins 2")
    return problems
