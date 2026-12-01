"""End-to-end: manifest builder -> probe training, with a fake embedder (no CLIP download)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from src.training.clip_probe import load_manifests, train  # noqa: E402


def _load_make_manifest():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_manifest.py"
    spec = importlib.util.spec_from_file_location("make_manifest", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_manifest"] = mod
    spec.loader.exec_module(mod)
    return mod


def fake_embed(images):
    # real images are dark, AI images bright: linearly separable 4-d "features"
    return np.array([[np.asarray(i).mean(), 1.0, 0.5, np.asarray(i).std() + 1] for i in images])


def _img(path: Path, value: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (value, value, value)).save(path)


def _write_manifest(rows, path: Path):
    path.write_text(
        "image_path,label,source_generator,split\n"
        + "\n".join(",".join(map(str, r)) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_cifake_layout_case_insensitive_and_in_distribution(tmp_path):
    mm = _load_make_manifest()
    for i in range(10):
        _img(tmp_path / "train" / "REAL" / f"{i}.jpg", 20 + i)
        _img(tmp_path / "train" / "fake" / f"{i}.jpg", 200 + i)
    rows = mm.build_cifake(tmp_path)
    assert {r[1] for r in rows} == {0, 1} and len(rows) == 20
    _write_manifest(
        [(p.relative_to(tmp_path).as_posix(), lab, src, sp) for p, lab, src, sp in rows],
        tmp_path / "m.csv",
    )
    df = load_manifests([str(tmp_path / "m.csv")], [str(tmp_path)])
    res = train(df, fake_embed, str(tmp_path / "h.npz"), str(tmp_path / "m.json"))
    assert res["mode"] == "in_distribution" and res["accuracy"] >= 0.9
    assert (tmp_path / "h.npz").exists()


def test_genimage_layout_runs_logo(tmp_path):
    mm = _load_make_manifest()
    for g in ("gen_a", "gen_b", "gen_c"):
        for i in range(8):
            _img(tmp_path / g / "train" / "ai" / f"{i}.png", 190 + i)
            _img(tmp_path / g / "train" / "nature" / f"{i}.png", 30 + i)
    rows = mm.build_genimage(tmp_path)
    _write_manifest(
        [(p.relative_to(tmp_path).as_posix(), lab, src, sp) for p, lab, src, sp in rows],
        tmp_path / "m.csv",
    )
    df = load_manifests([str(tmp_path / "m.csv")], [str(tmp_path)])
    res = train(df, fake_embed, str(tmp_path / "h.npz"), str(tmp_path / "m.json"))
    assert res["mode"] == "leave_one_generator_out"
    assert set(res["folds"]) == {"gen_a", "gen_b", "gen_c"}
    assert json.loads((tmp_path / "m.json").read_text())["mean_accuracy"] >= 0.9


def test_single_class_manifest_is_rejected(tmp_path):
    _write_manifest([("a.jpg", 1, "x", "train"), ("b.jpg", 1, "x", "train")], tmp_path / "m.csv")
    with pytest.raises(ValueError, match="both classes"):
        load_manifests([str(tmp_path / "m.csv")], [str(tmp_path)])


def test_unreadable_file_is_skipped(tmp_path):
    for i in range(6):
        _img(tmp_path / f"r{i}.png", 30 + i)
        _img(tmp_path / f"f{i}.png", 200 + i)
    (tmp_path / "bad.png").write_bytes(b"not an image")
    rows = [(f"r{i}.png", 0, "real", "") for i in range(6)]
    rows += [(f"f{i}.png", 1, "gen", "") for i in range(6)] + [("bad.png", 1, "gen", "")]
    _write_manifest(rows, tmp_path / "m.csv")
    df = load_manifests([str(tmp_path / "m.csv")], [str(tmp_path)])
    res = train(df, fake_embed, str(tmp_path / "h.npz"), str(tmp_path / "m.json"))
    assert res["n_skipped_unreadable"] == 1 and res["n_images"] == 12
