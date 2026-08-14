"""Torch dataset and subject-wise splitting over the preprocessed shards."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

__all__ = ["WindowDataset", "subject_folds", "make_loaders", "collate", "sampler_weights"]


class WindowDataset(Dataset):
    """Windows selected from the preprocessed cache by a manifest slice.

    Shards are memory-mapped lazily and cached per worker, so a fold that only
    touches a few subjects never loads the rest of the corpus.
    """

    def __init__(self, manifest: pd.DataFrame, cache_root: str | Path):
        self.manifest = manifest.reset_index(drop=True)
        self.cache_root = Path(cache_root)
        self._cache: dict[str, dict[str, np.ndarray]] = {}

        codes, uniques = pd.factorize(self.manifest["subject"])
        self.subject_codes = codes.astype(np.int64)
        self.subjects = list(uniques)

        # A "recording" is one condition for one participant; used to mask
        # near-duplicate overlapping windows out of the contrastive denominator.
        keys = (
            self.manifest["condition"].astype(str) + "/" + self.manifest["session_id"].astype(str)
        )
        self.session_codes = pd.factorize(keys)[0].astype(np.int64)

    def __len__(self) -> int:
        return len(self.manifest)

    def _shard(self, name: str) -> dict[str, np.ndarray]:
        if name not in self._cache:
            with np.load(self.cache_root / name, allow_pickle=False) as data:
                keys = ["physio", "kinematic"]
                if "aux" in data:
                    keys.append("aux")
                self._cache[name] = {k: data[k] for k in keys}
        return self._cache[name]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        row = self.manifest.iloc[i]
        shard = self._shard(row["shard"])
        j = int(row["index"])

        target = float(row["target"])
        weight = float(row["weight"])
        if not np.isfinite(target):
            # Keep the window (the contrastive and physics terms still use it)
            # but make sure it contributes nothing to the supervised loss.
            target, weight = 0.0, 0.0

        return {
            "physio": torch.from_numpy(np.asarray(shard["physio"][j], dtype=np.float32)),
            "kinematic": torch.from_numpy(np.asarray(shard["kinematic"][j], dtype=np.float32)),
            "target": torch.tensor(target, dtype=torch.float32),
            "weight": torch.tensor(weight, dtype=torch.float32),
            "motion": torch.tensor(float(row["motion"]), dtype=torch.float32),
            "work_debt": torch.tensor(float(row["work_debt"]), dtype=torch.float32),
            "arousal": torch.tensor(float(row["arousal"]), dtype=torch.float32),
            "subject": torch.tensor(int(self.subject_codes[i]), dtype=torch.long),
            "session": torch.tensor(int(self.session_codes[i]), dtype=torch.long),
            "is_stress": torch.tensor(
                float(str(row["condition"]).upper() == "STRESS"), dtype=torch.float32
            ),
            # Marks pre-protocol rest, where the two conditions are behaviourally
            # identical; the adversarial term acts only on these windows.
            "is_baseline": torch.tensor(
                float(str(row["block_type"]) == "baseline"), dtype=torch.float32
            ),
            # Everything before the first button press, which includes the
            # unsupervised instrumentation span as well as the baseline block.
            # Caches written before this column existed fall back to the block.
            "pre_protocol": torch.tensor(
                float(row["pre_protocol"])
                if "pre_protocol" in row
                else float(str(row["block_type"]) == "baseline"),
                dtype=torch.float32,
            ),
            "aux": torch.from_numpy(
                np.asarray(shard["aux"][j] if "aux" in shard else np.zeros(0), dtype=np.float32)
            ),
        }


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def subject_folds(
    manifest: pd.DataFrame, n_folds: int = 5, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_idx, test_idx)`` with subjects held out as whole units.

    Splitting by subject rather than by window is essential here. Windows overlap
    by design, and every participant contributes to all three conditions, so a
    window-level split would place near-identical windows from the same person on
    both sides of the split and inflate every metric.
    """
    subjects = np.array(sorted(manifest["subject"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)

    n_folds = max(2, min(n_folds, len(subjects)))
    chunks = np.array_split(subjects, n_folds)

    for k in range(n_folds):
        test_subjects = set(chunks[k])
        mask = manifest["subject"].isin(test_subjects).to_numpy()
        yield np.where(~mask)[0], np.where(mask)[0]


def _condition_balance_weights(manifest: pd.DataFrame) -> np.ndarray:
    """Inverse-frequency weights over stress vs exercise windows.

    The release has roughly twice as many exercise as stress sessions; without
    rebalancing, a model can score well on aggregate error while being poor on
    precisely the stress windows the index is meant to detect.
    """
    is_stress = (manifest["condition"].str.upper() == "STRESS").to_numpy()
    weights = np.ones(len(manifest), dtype=np.float64)
    for value in (True, False):
        idx = is_stress == value
        count = idx.sum()
        if count:
            weights[idx] = 1.0 / count
    return weights


def sampler_weights(
    manifest: pd.DataFrame,
    balance_conditions: bool = True,
    baseline_fraction: float = 0.0,
) -> np.ndarray:
    """Per-window sampling weights combining condition balance and baseline enrichment.

    The two requirements are applied jointly rather than in sequence. Baseline
    windows are not distributed evenly across the two conditions, so boosting
    them after balancing would quietly unbalance the conditions again. Instead
    the windows are partitioned into the (condition x is-baseline) cells and a
    target probability mass is assigned to each cell directly, which satisfies
    both constraints exactly.

    Returns unnormalised weights; ``WeightedRandomSampler`` normalises.
    """
    n = len(manifest)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if not balance_conditions and not baseline_fraction:
        return np.ones(n, dtype=np.float64)

    is_stress = (manifest["condition"].astype(str).str.upper() == "STRESS").to_numpy()
    is_base = (manifest["block_type"].astype(str) == "baseline").to_numpy()

    conditions = [True, False] if balance_conditions else [None]
    baseline_fraction = float(np.clip(baseline_fraction, 0.0, 0.9))

    # Cell mass: split baseline_fraction across the baseline cells and the rest
    # across the non-baseline cells, equally between conditions when balancing.
    cells: list[tuple[np.ndarray, float]] = []
    for cond in conditions:
        cond_mask = np.ones(n, dtype=bool) if cond is None else (is_stress == cond)
        share = 1.0 / len(conditions)
        if baseline_fraction:
            cells.append((cond_mask & is_base, share * baseline_fraction))
            cells.append((cond_mask & ~is_base, share * (1.0 - baseline_fraction)))
        else:
            cells.append((cond_mask, share))

    weights = np.zeros(n, dtype=np.float64)
    present = [(m, mass) for m, mass in cells if m.sum()]
    total_mass = sum(mass for _, mass in present)
    if total_mass <= 0:  # pragma: no cover - only if every cell is empty
        return np.ones(n, dtype=np.float64)
    for mask, mass in present:
        weights[mask] = (mass / total_mass) / mask.sum()
    return weights


def make_loaders(
    manifest: pd.DataFrame,
    cache_root: str | Path,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    batch_size: int = 128,
    num_workers: int = 0,
    balance_conditions: bool = True,
    seed: int = 0,
    val_fraction: float = 0.2,
    baseline_fraction: float = 0.0,
) -> tuple[DataLoader, DataLoader | None, DataLoader]:
    """Build train / validation / test loaders for one fold.

    The validation split holds out further *subjects* from the training side, so
    early stopping never peeks at a subject it will later be scored on.
    """
    train_manifest = manifest.iloc[train_idx]
    test_manifest = manifest.iloc[test_idx]

    subjects = np.array(sorted(train_manifest["subject"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * val_fraction))) if len(subjects) > 2 else 0
    val_subjects = set(subjects[:n_val])

    if val_subjects:
        val_mask = train_manifest["subject"].isin(val_subjects)
        val_manifest = train_manifest[val_mask]
        train_manifest = train_manifest[~val_mask]
    else:
        val_manifest = None

    train_ds = WindowDataset(train_manifest, cache_root)
    test_ds = WindowDataset(test_manifest, cache_root)

    if (balance_conditions or baseline_fraction) and len(train_ds):
        w = sampler_weights(train_ds.manifest, balance_conditions, baseline_fraction)
        sampler = WeightedRandomSampler(
            torch.as_tensor(w, dtype=torch.double), num_samples=len(train_ds), replacement=True
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate,
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate,
            drop_last=True,
        )

    val_loader = None
    if val_manifest is not None and len(val_manifest):
        val_loader = DataLoader(
            WindowDataset(val_manifest, cache_root),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate,
        )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
    )
    return train_loader, val_loader, test_loader
