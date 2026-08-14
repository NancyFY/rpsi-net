"""Subject-wise cross-validated training loop."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data.dataset import make_loaders, subject_folds
from .losses import ContrastivePhysioLoss
from .metrics import evaluate_predictions
from .models.mcpinn import MultimodalContrastivePINN

log = logging.getLogger(__name__)

__all__ = ["train_fold", "run_cv", "resolve_device", "set_seed"]


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def adversary_lambda(epoch: int, epochs: int, ramp: bool) -> float:
    """Gradient-reversal strength for one epoch.

    With ``ramp`` off this is simply 1. With it on, the standard DANN schedule
    ``2 / (1 + exp(-10 p)) - 1`` over training progress ``p``: the adversary is
    untrained at the start, and a full-strength reversal against an untrained
    adversary propagates a gradient computed from an arbitrary decision
    boundary.
    """
    if not ramp:
        return 1.0
    p = epoch / max(epochs - 1, 1)
    return float(2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)


def _run_epoch(
    model, loader, criterion, optimizer, device, grad_clip, adv_scope="baseline"
) -> dict:
    training = optimizer is not None
    model.train(training)

    totals: dict[str, float] = {}
    n_batches = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out, adv_logit = model.forward_with_adversary(
                batch["physio"], batch["kinematic"], batch.get("aux")
            )
            terms = criterion(
                out.z_physio,
                out.z_kinematic,
                out.rpsi,
                batch["target"],
                batch["weight"],
                batch["motion"],
                batch["work_debt"],
                batch["arousal"],
                session=batch["session"],
                adversary_logit=adv_logit,
                is_baseline=batch["pre_protocol"]
                if adv_scope == "pre_protocol"
                else batch["is_baseline"],
                is_stress=batch["is_stress"],
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                terms.total.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            for key, value in terms._asdict().items():
                totals[key] = totals.get(key, 0.0) + float(value.detach())
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


@torch.no_grad()
def _collect_predictions(model, loader, device) -> dict[str, np.ndarray]:
    model.eval()
    keys = ("target", "weight", "motion", "work_debt", "arousal", "is_stress")
    buffers: dict[str, list] = {k: [] for k in (*keys, "pred")}
    for batch in loader:
        moved = {k: v.to(device) for k, v in batch.items()}
        pred = model(moved["physio"], moved["kinematic"], moved.get("aux")).rpsi.reshape(-1)
        buffers["pred"].append(pred.cpu().numpy())
        for k in keys:
            buffers[k].append(batch[k].numpy().reshape(-1))
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in buffers.items()}


def _predictions_frame(preds: dict[str, np.ndarray], test_manifest: pd.DataFrame) -> pd.DataFrame:
    """Attach identity columns so ``predictions.csv`` is self-describing.

    The test loader iterates ``test_manifest`` in order with shuffling off, so row
    *i* of the prediction arrays corresponds to row *i* of the manifest slice.
    Without this join a prediction cannot be traced back to a participant, a
    protocol stage or a point in time, which makes per-session plots and any
    error analysis impossible.
    """
    frame = pd.DataFrame(preds)
    if len(frame) != len(test_manifest):  # pragma: no cover - guards a silent mis-join
        raise RuntimeError(
            f"prediction/manifest length mismatch: {len(frame)} vs {len(test_manifest)}"
        )
    identity = test_manifest.reset_index(drop=True)[
        ["subject", "session_id", "condition", "protocol_version", "stage", "block_type", "t_start"]
    ]
    return pd.concat([identity, frame], axis=1)


def train_fold(
    cfg: Config,
    manifest: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold: int,
    device: torch.device | None = None,
) -> dict:
    """Train and evaluate one cross-validation fold."""
    device = device or resolve_device(cfg.train.device)
    set_seed(cfg.train.seed + fold)

    train_loader, val_loader, test_loader = make_loaders(
        manifest,
        cfg.cache_root,
        train_idx,
        test_idx,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        balance_conditions=cfg.train.balance_conditions,
        seed=cfg.train.seed + fold,
        baseline_fraction=cfg.train.baseline_fraction,
    )

    n_aux = int(next(iter(train_loader.dataset))["aux"].numel()) if len(train_loader.dataset) else 0
    model = MultimodalContrastivePINN.from_config(
        cfg.model,
        n_physio=len(cfg.signal.physio_channels),
        n_kin=len(cfg.signal.kinematic_channels),
        n_aux=n_aux,
    ).to(device)

    criterion = ContrastivePhysioLoss(cfg.loss)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)

    best_score, best_state, patience, history = float("inf"), None, 0, []
    scope = cfg.loss.adversary_scope
    for epoch in range(cfg.train.epochs):
        t0 = time.time()
        model.grad_reverse.lambd = adversary_lambda(
            epoch, cfg.train.epochs, cfg.train.adversary_ramp
        )
        tr = _run_epoch(
            model, train_loader, criterion, optimizer, device, cfg.train.grad_clip, scope
        )
        va = (
            _run_epoch(model, val_loader, criterion, None, device, 0, scope)
            if val_loader is not None
            else dict(tr)
        )
        scheduler.step()

        record = {
            "epoch": epoch,
            "seconds": round(time.time() - t0, 2),
            **{f"train_{k}": round(v, 5) for k, v in tr.items()},
            **{f"val_{k}": round(v, 5) for k, v in va.items()},
        }
        history.append(record)
        log.info(
            "fold %d epoch %d/%d train=%.4f val=%.4f "
            "(sup=%.4f con=%.4f cap=%.4f floor=%.4f rank=%.4f adv=%.4f)",
            fold,
            epoch + 1,
            cfg.train.epochs,
            tr["total"],
            va["total"],
            tr["supervised"],
            tr["contrastive"],
            tr["physics_cap"],
            tr["physics_floor"],
            tr["ranking"],
            tr["adversarial"],
        )

        # Early stopping tracks the supervised term only. The physics residuals
        # can be driven down by a degenerate constant predictor, so including
        # them in the selection criterion would reward exactly the collapse the
        # objective is meant to prevent.
        score = va["supervised"]
        if score < best_score - 1e-5:
            best_score, patience = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.train.early_stopping_patience:
                log.info("fold %d: early stop at epoch %d", fold, epoch + 1)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    preds = _collect_predictions(model, test_loader, device)
    test_manifest = manifest.iloc[test_idx]
    metrics = evaluate_predictions(
        preds["target"],
        preds["pred"],
        preds["weight"],
        preds["is_stress"],
        preds["motion"],
        block_type=test_manifest["block_type"].to_numpy(),
    )

    out_dir = Path(cfg.output_root) / f"fold_{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict()}, out_dir / "model.pt")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    _predictions_frame(preds, test_manifest).to_csv(out_dir / "predictions.csv", index=False)
    with open(out_dir / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    test_subjects = sorted(manifest.iloc[test_idx]["subject"].unique())
    return {
        "fold": fold,
        "test_subjects": test_subjects,
        "metrics": metrics,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
    }


def run_cv(cfg: Config) -> dict:
    """Run subject-wise cross-validation and aggregate the fold results."""
    cache_root = Path(cfg.cache_root)
    manifest_path = cache_root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found; run `rpsi preprocess` first")

    manifest = pd.read_csv(manifest_path)
    if manifest.empty:
        raise ValueError("manifest is empty; preprocessing produced no windows")

    device = resolve_device(cfg.train.device)
    log.info(
        "device=%s windows=%d subjects=%d", device, len(manifest), manifest["subject"].nunique()
    )

    results = []
    for fold, (train_idx, test_idx) in enumerate(
        subject_folds(manifest, cfg.train.n_folds, cfg.train.seed)
    ):
        if cfg.train.fold is not None and fold != cfg.train.fold:
            continue
        results.append(train_fold(cfg, manifest, train_idx, test_idx, fold, device))

    summary = {"folds": results, "aggregate": _aggregate(results)}
    out_root = Path(cfg.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    cfg.save(out_root / "config.yaml")
    return summary


def _aggregate(results: list[dict]) -> dict:
    """Mean and standard deviation across folds of the headline numbers."""
    if not results:
        return {}

    def gather(path: list[str]) -> list[float]:
        values = []
        for r in results:
            node = r["metrics"]
            for key in path:
                node = node.get(key, {}) if isinstance(node, dict) else {}
            if isinstance(node, (int, float)) and np.isfinite(node):
                values.append(float(node))
        return values

    fields = {
        "mae": ["regression", "mae"],
        "rmse": ["regression", "rmse"],
        "pearson_r": ["regression", "pearson_r"],
        "auroc_all": ["auroc_all"],
        "low_motion_auroc": ["low_motion", "auroc"],
        "within_session_auroc": ["within_session", "auroc"],
        "pre_protocol_auroc": ["pre_protocol", "auroc"],
        "motion_baseline_low_motion_auroc": ["motion_baseline_low_motion", "auroc"],
    }
    out = {}
    for name, path in fields.items():
        values = gather(path)
        out[name] = {
            "mean": float(np.mean(values)) if values else float("nan"),
            "std": float(np.std(values)) if values else float("nan"),
            "n_folds": len(values),
        }
    return out
