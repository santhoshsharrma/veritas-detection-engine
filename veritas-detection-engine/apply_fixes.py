"""
Run from the repo root:  python apply_fixes.py
Applies 5 fixes.
Each edit asserts its target text exists, thus fails loudly instead of corrupting files.
"""

from pathlib import Path


def edit(path, old, new):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    assert old in s, f"{path}: expected text not found:\n{old[:80]}"
    p.write_text(s.replace(old, new, 1), encoding="utf-8")
    print("edited", path)


# ---- FIX 1: make API images look like the training images (the big one) -------------------
Path("src/vision/preprocess.py").write_text(
    '''"""Put an arbitrary upload into the domain the detector was trained and evaluated on.

CIFAKE / the GenImage evaluation used 32x32 JPEG (quality 75) images upscaled to the model's input
size. A full-resolution upload fed straight to the model is a different distribution, so its score
means nothing. Keep this identical to the downscale step used in the GenImage evaluation.
"""
import io

from PIL import Image

TRAIN_SIZE = 32
TRAIN_JPEG_QUALITY = 75


def to_training_domain(image: Image.Image) -> Image.Image:
    small = image.convert("RGB").resize((TRAIN_SIZE, TRAIN_SIZE), Image.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=TRAIN_JPEG_QUALITY)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
''',
    encoding="utf-8",
)
Path("tests/test_preprocess.py").write_text(
    """from PIL import Image

from src.vision.preprocess import TRAIN_SIZE, to_training_domain


def test_large_rgba_upload_becomes_a_small_rgb_image():
    out = to_training_domain(Image.new("RGBA", (1024, 1536), (10, 20, 30, 255)))
    assert out.size == (TRAIN_SIZE, TRAIN_SIZE) and out.mode == "RGB"
""",
    encoding="utf-8",
)
edit(
    "src/api/main.py",
    "from src.vision.onnx_infer import ImageArtifactDetector\n",
    "from src.vision.onnx_infer import ImageArtifactDetector\n"
    "from src.vision.preprocess import to_training_domain\n",
)
edit(
    "src/api/main.py",
    "    probability = detector.predict_ai_probability(_read_image(file))\n",
    "    probability = detector.predict_ai_probability(to_training_domain(_read_image(file)))\n",
)
edit(
    "src/api/main.py",
    "        probability = detector.predict_ai_probability(image)\n",
    "        probability = detector.predict_ai_probability(to_training_domain(image))\n",
)

# ---- FIX 2: cache key must change when thresholds/fusion/config change --------------------
edit("src/api/main.py", "import hashlib\nimport io\n", "import hashlib\nimport io\nimport json\n")
edit(
    "src/api/main.py",
    "MAX_TEXT_CHARS = 20_000\n",
    "MAX_TEXT_CHARS = 20_000\n"
    "MAX_PIXELS = 50_000_000\n"
    'PIPELINE_REV = "1"  # bump when src/agent/fusion.py rules or weights change\n',
)
edit(
    "src/api/main.py",
    "    app.state.config = cfg\n",
    "    app.state.config = cfg\n"
    "    cfg_blob = json.dumps([cfg, load_agent_config()], sort_keys=True, default=str)\n"
    "    app.state.pipeline_version = (f\"{cfg['image_model']['name']}-r{PIPELINE_REV}-\"\n"
    '                                  f"{hashlib.sha1(cfg_blob.encode()).hexdigest()[:8]}")\n',
)
s = Path("src/api/main.py").read_text(encoding="utf-8")
assert s.count('request.app.state.config["image_model"]["name"]') == 2
Path("src/api/main.py").write_text(
    s.replace(
        'request.app.state.config["image_model"]["name"]', "request.app.state.pipeline_version"
    ),
    encoding="utf-8",
)
print("edited src/api/main.py (cache version)")

# ---- FIX 3: cache returned WRONG reports for different images with similar layout ---------
edit("src/database/fingerprint.py", "MAX_DISTANCE = 0.003", "MAX_DISTANCE = 0.0005")
edit(
    "src/database/fingerprint.py",
    "# Cache match threshold (cosine distance): well above the re-save/resize noise (<0.001) and\n"
    "# well below the closest pair of different images (0.0065).\n",
    "# Cache match threshold (cosine distance)."
    "Deliberately strict: a false match returns another\n"
    "# image's verdict. Plain-background / similar-composition images (studio portraits, product\n"
    "# shots) land within 0.003 of each other, so 0.003 was unsafe.\n",
)
edit(
    "README.md",
    "is at most 0.003.",
    "is at most 0.0005 (strict on purpose: similar-composition images can be closer than 0.003).",
)
edit(
    "README.md",
    "Re-saving, recompressing and resizing the same picture stayed under 0.001 in a"
    "\ncheck on 300 CIFAKE images, while the closest pair of different images was 0.0065."
    "That is a small\ncheck, not a guarantee.",
    "On a small check (300 CIFAKE images) re-saving and resizing the same picture moved the\n"
    "fingerprint by under 0.001 & closest different pair was 0.0065, but synthetic images with\n"
    "a similar layout came closer than 0.003, so the threshold was tightened."
    "Treat near-duplicate\nmatching as best-effort.",
)

# ---- FIX 4: pixel-count guard that actually rejects (Pillow only warns up to 2x the limit) -
edit(
    "src/api/main.py",
    "Image.MAX_IMAGE_PIXELS = 50_000_000  # guard against decompression bombs\n",
    "Image.MAX_IMAGE_PIXELS = 50_000_000\n",
)
edit(
    "src/api/main.py",
    "        image = Image.open(io.BytesIO(data))\n        image.load()\n",
    "        image = Image.open(io.BytesIO(data))\n"
    "        if image.width * image.height > MAX_PIXELS:\n"
    '            raise HTTPException(status_code=413, detail="Image has too many pixels.")\n'
    "        image.load()\n",
)

# ---- FIX 5: a half-downloaded weights file was treated as 'already there' -----------------
edit(
    "scripts/download_weights.py",
    "        urllib.request.urlretrieve(url, target)\n",
    '        part = target.with_suffix(target.suffix + ".part")\n'
    "        urllib.request.urlretrieve(url, part)\n"
    "        part.replace(target)  # only a complete download gets the real name\n",
)
print("all fixes applied")
