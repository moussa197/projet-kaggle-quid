"""Folds fixes, enregistrés une fois et réutilisés par tous les essais (le terrain ne bouge pas)."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from .config import METRICS


def _assign(train, y, cfg):
    n, k, seed = len(train), int(cfg.n_folds), int(cfg.seed)
    fold = np.full(n, -1, dtype=int)
    classif = METRICS[cfg.metric][0] == "classification"
    if cfg.split in ("stratified", "random"):
        splitter = StratifiedKFold(k, shuffle=True, random_state=seed) if (classif and cfg.split == "stratified") \
            else KFold(k, shuffle=True, random_state=seed)
        parts = splitter.split(np.zeros(n), y)
    elif cfg.split == "group":
        groups = train[cfg.group_col].astype(str).to_numpy()
        splitter = StratifiedGroupKFold(k, shuffle=True, random_state=seed) if classif else GroupKFold(k)
        parts = splitter.split(np.zeros(n), y, groups)
    elif cfg.split == "time":
        # validation toujours postérieure à l'apprentissage : k blocs chronologiques, le 1er ne sert qu'à apprendre
        order = np.argsort(pd.to_datetime(train[cfg.time_col], utc=True).to_numpy(), kind="stable")
        blocks = np.array_split(order, k + 1)
        parts = [(np.concatenate(blocks[: j + 1]), blocks[j + 1]) for j in range(k)]
    else:
        raise ValueError(cfg.split)
    pairs = []
    for f, (a, b) in enumerate(parts):
        fold[b] = f
        pairs.append((np.asarray(a), np.asarray(b)))
    return fold, pairs


def get_folds(train, y, cfg, data_hash):
    """Crée runs/folds.csv au premier appel, puis le relit et vérifie qu'il correspond aux mêmes données."""
    path = cfg.runs_dir / "folds.csv"
    cfg.runs_dir.mkdir(exist_ok=True)
    fold, pairs = _assign(train, y, cfg)
    ids = train[cfg.id_col].astype(str).to_numpy()
    if path.is_file():
        saved = pd.read_csv(path, dtype={"id": str})
        if len(saved) != len(train) or not np.array_equal(saved["id"].to_numpy(), ids):
            raise RuntimeError("runs/folds.csv ne correspond plus aux données : le protocole a changé. "
                               "Annoncer ce changement, archiver runs/ et repartir d'une comparaison cohérente.")
        if not np.array_equal(saved["fold"].to_numpy(), fold):
            raise RuntimeError("Les folds recalculés diffèrent des folds enregistrés (seed, n_folds ou split modifiés ?).")
    else:
        pd.DataFrame({"id": ids, "fold": fold}).to_csv(path, index=False)
    for a, b in pairs:
        assert not set(a) & set(b), "fuite : une ligne est à la fois en apprentissage et en validation"
        if cfg.split == "group":
            g = train[cfg.group_col].astype(str).to_numpy()
            assert not set(g[a]) & set(g[b]), "split par groupe : un groupe est des deux côtés"
    split_hash = hashlib.sha256(fold.tobytes() + data_hash.encode()).hexdigest()[:16]
    return pairs, fold, split_hash
