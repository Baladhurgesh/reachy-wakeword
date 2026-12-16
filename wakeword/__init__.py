"""Local training for openWakeWord-compatible detectors."""

import json
import re
import tomllib
from pathlib import Path

ASSETS = Path("assets")
VOICE = ASSETS / "piper/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx"
ACAV = ASSETS / "features/openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
VALIDATION = ASSETS / "features/validation_set_features.npy"
NOISE = ASSETS / "noise/data/bal_train/09.parquet"
FRONTEND = ASSETS / "frontend"
FRONTEND_FILES = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
}
RATE = 16000
SPLITS = ("train", "valid")
LABELS = ("positive", "negative")


def configuration(path, small=False):
    config = tomllib.loads(path.read_text())
    if not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){0,5}", config["phrase"]):
        raise ValueError("Choose one to six English words separated by spaces")
    for label in LABELS:
        texts = config[label]
        if not isinstance(texts, list) or not texts or not all(
            isinstance(text, str) and text.strip() for text in texts
        ):
            raise ValueError(f"Supply a list of nonempty {label} prompts")
    for key in ("train_per_class", "valid_per_class", "steps", "rounds", "seed"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if small:
        config.update(train_per_class=500, valid_per_class=100, rounds=1, steps=500)
    return config


def run_directory(config, small):
    name = config["phrase"].lower().replace(" ", "_")
    root = Path("runs") / (name + ("_small" if small else ""))
    root.mkdir(parents=True, exist_ok=True)
    settings = root / "config.json"
    if settings.exists() and json.loads(settings.read_text()) != config:
        raise ValueError(f"Settings changed. Move {root} aside before a new run.")
    settings.write_text(json.dumps(config, indent=2) + "\n")
    return root
