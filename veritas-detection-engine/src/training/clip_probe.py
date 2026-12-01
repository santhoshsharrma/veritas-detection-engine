"""CLIP linear-probe training + evaluation. CLIP itself is injected (embed_fn) so this is testable.

Evaluation mode is chosen from the data, and reported honestly:
  * >= 2 AI generators  -> leave-one-generator-out (LOGO): generalisation to UNSEEN generators.
  * 1 AI generator      -> in-distribution only. NOT a generalisation claim.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

from src.vision.clip_detector import l2_normalize

EmbedFn = Callable[[list[Image.Image]], np.ndarray]
REQUIRED = ("image_path", "label", "source_generator")
REAL_HOLDOUT = 0.2


def load_manifests(
    manifests: list[str], roots: list[str], max_per_group: int = 0, seed: int = 0
) -> pd.DataFrame:
    if len(roots) == 1:
        roots = roots * len(manifests)
    if len(roots) != len(manifests):
        raise ValueError("Give one --root for all manifests, or one --root per manifest.")
    frames = []
    for m, r in zip(manifests, roots, strict=True):
        df = pd.read_csv(m)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"{m}: missing columns {missing}; found {list(df.columns)}")
        if "split" not in df.columns:
            df["split"] = ""
        df["full_path"] = [str(Path(r) / p) for p in df["image_path"]]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    counts = df["label"].value_counts().to_dict()
    if set(counts) != {0, 1}:
        raise ValueError(f"Need both classes (0=real, 1=ai); manifest has label counts {counts}.")
    if max_per_group > 0:
        rng = np.random.default_rng(seed)
        keep: list[int] = []
        for idx in df.groupby(["source_generator", "label"]).indices.values():
            keep.extend(rng.choice(idx, size=min(len(idx), max_per_group), replace=False))
        df = df.iloc[sorted(keep)].reset_index(drop=True)
    return df


def extract(
    embed_fn: EmbedFn, paths: list[str], batch_size: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (features for readable images, boolean mask over `paths`). Bad files are skipped."""
    feats, ok = [], []
    for i in tqdm(range(0, len(paths), batch_size), desc="CLIP features"):
        imgs = []
        for p in paths[i : i + batch_size]:
            try:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB"))
                ok.append(True)
            except (OSError, ValueError):
                ok.append(False)
        if imgs:
            feats.append(np.asarray(embed_fn(imgs), dtype=np.float32))
    if not feats:
        raise ValueError("No readable images. Check --root and the manifest paths.")
    return l2_normalize(np.concatenate(feats)), np.array(ok)


def fit(x: np.ndarray, y: np.ndarray):
    mean, std = x.mean(0), x.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    clf.fit((x - mean) / std, y)
    return clf, mean, std


def _score(clf, mean, std, x, y) -> dict:
    p = clf.predict_proba((x - mean) / std)[:, 1]
    return {
        "n_test": int(len(y)),
        "accuracy": round(float(accuracy_score(y, p > 0.5)), 4),
        "auc": round(float(roc_auc_score(y, p)), 4),
    }


def _logo(x, y, gens, rng) -> dict:
    real = np.flatnonzero(y == 0)
    n_hold = max(1, int(len(real) * REAL_HOLDOUT))
    if len(real) < 2:
        raise ValueError("Need at least 2 real images for evaluation.")
    held = np.zeros(len(y), dtype=bool)
    held[rng.choice(real, size=n_hold, replace=False)] = True
    folds = {}
    for g in sorted(set(gens[y == 1])):
        test = ((gens == g) & (y == 1)) | held
        clf, mean, std = fit(x[~test], y[~test])
        folds[g] = _score(clf, mean, std, x[test], y[test])
        print(g, folds[g])
    return {
        "mode": "leave_one_generator_out",
        "note": "Each fold trains on the other generators and tests on the held-out one.",
        "folds": folds,
        "mean_accuracy": round(float(np.mean([f["accuracy"] for f in folds.values()])), 4),
        "mean_auc": round(float(np.mean([f["auc"] for f in folds.values()])), 4),
    }


def _in_distribution(x, y, split, rng) -> dict:
    use_split = all(
        {0, 1} <= set(y[split == s]) for s in ("train", "test")
    )
    if use_split:
        test = split == "test"
    else:
        test = np.zeros(len(y), dtype=bool)
        for c in (0, 1):
            idx = rng.permutation(np.flatnonzero(y == c))
            test[idx[: max(1, int(len(idx) * 0.2))]] = True
    clf, mean, std = fit(x[~test], y[~test])
    res = _score(clf, mean, std, x[test], y[test])
    res.update(
        mode="in_distribution",
        n_train=int((~test).sum()),
        warning="Single AI generator: in-distribution only. Do NOT present as generalisation.",
    )
    print(res)
    return res


def evaluate(x, y, gens, split, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if len(set(gens[y == 1])) >= 2:
        return _logo(x, y, gens, rng)
    return _in_distribution(x, y, split, rng)


def _features(df, embed_fn, batch_size, cache):
    paths = df["full_path"].tolist()
    if cache and Path(cache).exists():
        c = np.load(cache, allow_pickle=False)
        if np.array_equal(c["paths"], np.array(paths)):
            print("using cached features:", cache)
            return c["feats"], c["ok"]
    feats, ok = extract(embed_fn, paths, batch_size)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, paths=np.array(paths), feats=feats, ok=ok)
    return feats, ok


def train(
    df: pd.DataFrame,
    embed_fn: EmbedFn,
    out: str,
    metrics: str,
    batch_size: int = 16,
    cache: str | None = None,
    seed: int = 0,
) -> dict:
    feats, ok = _features(df, embed_fn, batch_size, cache)
    skipped = int((~ok).sum())
    if skipped:
        print(f"skipped {skipped} unreadable images")
    df = df[ok].reset_index(drop=True)
    y = df["label"].to_numpy()
    result = evaluate(feats, y, df["source_generator"].to_numpy(), df["split"].to_numpy(), seed)
    result["n_images"] = int(len(df))
    result["n_skipped_unreadable"] = skipped

    clf, mean, std = fit(feats, y)  # final head on everything
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mean=mean, std=std, coef=clf.coef_, intercept=clf.intercept_)
    Path(metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved", out, metrics)
    return result
