"""Build a manifest CSV (image_path, label, source_generator, split).

CIFAKE (<root>/{train,test}/{REAL,FAKE}/*.jpg):
    python scripts/make_manifest.py --root data/cifake --out data/cifake_manifest.csv

GenImage (<root>/<generator>/[train|val/]{ai,nature}/*):
    python scripts/make_manifest.py --layout genimage --root data/genimage \
        --out data/genimage_manifest.csv

Labels: 0 = real, 1 = AI-generated. Folder names are matched case-insensitively.
Paths are relative to --root unless --absolute is given.
"""
import argparse
import csv
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
FIELDS = ["image_path", "label", "source_generator", "split"]
CIFAKE_SOURCES = {"real": ("cifar10", 0), "fake": ("stable-diffusion-v1.4", 1)}


def _images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT) if d.is_dir() else []


def _children(parent: Path, names: set[str]) -> Iterator[Path]:
    if parent.is_dir():
        for c in sorted(parent.iterdir()):
            if c.is_dir() and c.name.lower() in names:
                yield c


def build_cifake(root: Path) -> list[dict]:
    rows = []
    for split_dir in _children(root, {"train", "test"}):
        for cls_dir in _children(split_dir, set(CIFAKE_SOURCES)):
            source, label = CIFAKE_SOURCES[cls_dir.name.lower()]
            for p in _images(cls_dir):
                rows.append((p, label, source, split_dir.name.lower()))
    return rows


def build_genimage(root: Path) -> list[dict]:
    rows = []
    for gdir in sorted(d for d in root.iterdir() if d.is_dir()):
        containers = list(_children(gdir, {"train", "val", "test"})) or [gdir]
        for sdir in containers:
            split = {"val": "test"}.get(sdir.name.lower(), sdir.name.lower())
            split = split if sdir is not gdir else "train"
            for cdir in _children(sdir, {"ai", "nature"}):
                is_ai = cdir.name.lower() == "ai"
                for p in _images(cdir):
                    rows.append((p, int(is_ai), gdir.name if is_ai else "real", split))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--layout", choices=["cifake", "genimage"], default="cifake")
    ap.add_argument("--absolute", action="store_true", help="write absolute image paths")
    ap.add_argument("--check-sizes", type=int, default=500, help="sample N images to verify size")
    args = ap.parse_args()

    if not args.root.is_dir():
        raise SystemExit(f"--root {args.root} is not a folder.")
    found = build_cifake(args.root) if args.layout == "cifake" else build_genimage(args.root)
    labels = Counter(r[1] for r in found)
    if set(labels) != {0, 1}:
        raise SystemExit(
            f"Need both real and AI images under {args.root}; found label counts {dict(labels)}. "
            "Check the folder layout (see the docstring)."
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for p, label, source, split in found:
            path = str(p.resolve()) if args.absolute else p.relative_to(args.root).as_posix()
            w.writerow(
                {"image_path": path, "label": label, "source_generator": source, "split": split}
            )

    print("counts:", dict(Counter((r[3], r[2], r[1]) for r in found)))
    step = max(1, len(found) // max(1, args.check_sizes))
    sizes: Counter = Counter()
    for p, *_ in found[::step]:
        try:
            with Image.open(p) as im:
                sizes[im.size] += 1
        except OSError:
            sizes["unreadable"] += 1
    print("sampled image sizes:", dict(sizes.most_common(5)))
    print(f"wrote {len(found)} rows -> {args.out}")


if __name__ == "__main__":
    main()