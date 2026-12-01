"""Run from repo root: python apply_clip_wiring.py
Adds an opt-in CLIP detector to src/api/main.py (VERITAS_DETECTOR=clip). Default stays ONNX CNN."""
from pathlib import Path

P = Path("src/api/main.py")
s = P.read_text(encoding="utf-8")


def edit(old: str, new: str) -> None:
    global s
    assert s.count(old) == 1, f"expected exactly one match for:\n{old[:90]}"
    s = s.replace(old, new)


edit("from src.vision.onnx_infer import ImageArtifactDetector\n",
     "from src.vision.clip_detector import CLIPDetector\n"
     "from src.vision.onnx_infer import ImageArtifactDetector\n")
edit('PIPELINE_REV = "1"', 'PIPELINE_REV = "2"')
edit("    app.state.config = cfg\n",
     "    app.state.config = cfg\n"
     '    detector_kind = os.getenv("VERITAS_DETECTOR", "onnx").lower()\n'
     "    app.state.detector_kind = detector_kind\n"
     "    app.state.preprocess = to_training_domain # CNN was trained on 32x32 JPEG; CLIP is not\n")
edit("""f"{cfg['image_model']['name']}-r{PIPELINE_REV}-\"""",
     """f"{detector_kind}-{cfg['image_model']['name']}-r{PIPELINE_REV}-\"""")
edit('''    model_path = Path(cfg["image_model"]["onnx_path"])
    if model_path.exists():
''', '''    model_path = Path(cfg["image_model"]["onnx_path"])
    clip_head = Path(os.getenv("CLIP_HEAD", "weights/clip_head.npz"))
    if detector_kind == "clip":
        app.state.preprocess = lambda image: image
        if clip_head.exists():
            app.state.detector = CLIPDetector(clip_head)
            logger.info("Loaded CLIP detector from %s", clip_head)
        else:
            app.state.detector = None
            logger.warning("CLIP head not found at %s; image analysis will return 503", clip_head)
    elif model_path.exists():
''')
edit("    probability = detector.predict_ai_probability(to_training_domain(_read_image(file)))\n",
     "    probability = detector.predict_ai_probability(\n"
     "        request.app.state.preprocess(_read_image(file))\n"
     "    )\n")
edit("        probability = detector.predict_ai_probability(to_training_domain(image))\n",
     "        probability = detector.predict_ai_probability(request.app.state.preprocess(image))\n")
edit('        detector=cfg["image_model"]["name"],\n',
     '        detector=(\n'
     '            "clip-vit-l14-probe"\n'
     '            if request.app.state.detector_kind == "clip"\n'
     '            else cfg["image_model"]["name"]\n'
     "        ),\n")
P.write_text(s, encoding="utf-8")
print("CLIP wiring applied. Run: ruff check . ; pytest")