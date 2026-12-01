"""Train the CLIP linear probe.

    python scripts/train_clip.py --manifest data/manifest.csv --root data/cifake

Several datasets: repeat --manifest (and --root, or give one --root for all).
Slow on CPU; use --max-per-group 500 for a quick run, or a GPU (Kaggle) for the full set.
Outputs weights/clip_head.npz and results/clip_logo.json.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.clip_probe import load_manifests, train  # noqa: E402
from src.vision.clip_detector import CLIPDetector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--root", nargs="+", default=["."])
    ap.add_argument("--out", default="weights/clip_head.npz")
    ap.add_argument("--metrics", default="results/clip_logo.json")
    ap.add_argument("--cache", default="results/clip_features.npz")
    ap.add_argument("--max-per-group", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = load_manifests(a.manifest, a.root, a.max_per_group, a.seed)
    print(df.groupby(["source_generator", "label"]).size().to_string())
    det = CLIPDetector()
    train(df, det.embed, a.out, a.metrics, a.batch_size, a.cache, a.seed)


if __name__ == "__main__":
    main()