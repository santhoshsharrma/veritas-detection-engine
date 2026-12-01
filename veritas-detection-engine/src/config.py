import os
from pathlib import Path

import yaml


def load_config(path: str | None = None) -> dict:
    """Load configs/model_config.yaml (relative to the working directory).

    Env overrides: VERITAS_CONFIG (config path), IMAGE_MODEL_PATH (ONNX file).
    """
    path = path or os.getenv("VERITAS_CONFIG", "configs/model_config.yaml")
    cfg = yaml.safe_load(Path(path).read_text())
    override = os.getenv("IMAGE_MODEL_PATH")
    if override:
        cfg["image_model"]["onnx_path"] = override
    return cfg


def load_agent_config(path: str = "configs/agent_config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())
