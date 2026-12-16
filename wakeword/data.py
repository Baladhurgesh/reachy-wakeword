"""Download pinned assets and build openWakeWord feature matrices."""

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download, snapshot_download
from openwakeword.utils import AudioFeatures

from . import (
    ACAV,
    ASSETS,
    FRONTEND,
    FRONTEND_FILES,
    LABELS,
    NOISE,
    RATE,
    SPLITS,
    VALIDATION,
    VOICE,
)
from .tts import Piper, speakers, write_wav

PINS = {
    "features": (
        "davidscripka/openwakeword_features",
        "985bf1b47e7f19c07741af82bfe32d5a9dc56096",
        {"allow_patterns": ["*.npy"]},
    ),
    "rir": (
        "davidscripka/MIT_environmental_impulse_responses",
        "b824a1ef2821f112fda0b9cb26e4278c62b425bb",
        {"allow_patterns": ["16khz/*.wav"]},
    ),
    "piper": (
        "rhasspy/piper-voices",
        "58a8b9408e89ae616f72cdef2df05ebce43aa58d",
        {"allow_patterns": ["en/en_US/libritts_r/medium/*"]},
    ),
}
NOISE_REV = "0c609e8302cf139307f639c57652032af0a88041"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_assets():
    for name, (repo, revision, kwargs) in PINS.items():
        snapshot_download(
            repo_id=repo,
            repo_type="dataset" if name != "piper" else "model",
            revision=revision,
            local_dir=ASSETS / name,
            **kwargs,
        )
    hf_hub_download(
        repo_id="agkphysics/AudioSet",
        repo_type="dataset",
        revision=NOISE_REV,
        filename="data/bal_train/09.parquet",
        local_dir=ASSETS / "noise",
    )
    FRONTEND.mkdir(parents=True, exist_ok=True)
    for name, digest in FRONTEND_FILES.items():
        path = FRONTEND / name
        if not path.exists() or _sha256(path) != digest:
            raise FileNotFoundError(
                f"Place the verified openWakeWord v0.5.1 {name} under {FRONTEND}"
            )
    for path in (VOICE, ACAV, VALIDATION, NOISE):
        if not path.exists():
            raise FileNotFoundError(path)


def _load_noise(limit=512):
    table = pq.read_table(NOISE, columns=["audio"]).slice(0, limit)
    clips = []
    for audio in table.column("audio").to_pylist():
        samples, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if int(rate) != RATE:
            duration = samples.shape[0] / float(rate)
            target = max(1, int(round(duration * RATE)))
            samples = np.interp(
                np.linspace(0, samples.shape[0] - 1, target),
                np.arange(samples.shape[0]),
                samples,
            ).astype(np.float32)
        peak = float(np.max(np.abs(samples))) or 1.0
        clips.append(np.clip(samples / peak, -1, 1).astype(np.float32))
    return clips


def _load_rir():
    clips = []
    for path in sorted((ASSETS / "rir/16khz").glob("*.wav")):
        audio, rate = sf.read(path, dtype="float32", always_2d=False)
        if rate != RATE:
            raise ValueError(f"Unexpected sample rate in {path}")
        clips.append(np.asarray(audio, dtype=np.float32).reshape(-1))
    if not clips:
        raise FileNotFoundError("No room impulse responses found")
    return clips


def _mix(pcm, noise, rir, rng):
    signal = pcm.astype(np.float32) / 32768.0
    if rng.random() < 0.85:
        room = rir[int(rng.integers(0, len(rir)))]
        signal = np.convolve(signal, room / (np.linalg.norm(room) + 1e-8), mode="full")
        signal = signal[: max(len(pcm), RATE)]
    background = noise[int(rng.integers(0, len(noise)))]
    if len(background) < len(signal):
        repeats = math.ceil(len(signal) / len(background))
        background = np.tile(background, repeats)
    start = int(rng.integers(0, max(1, len(background) - len(signal) + 1)))
    background = background[start : start + len(signal)]
    snr = float(rng.uniform(0.0, 18.0))
    scale = math.sqrt((signal @ signal + 1e-9) / (10 ** (snr / 10) * (background @ background) + 1e-9))
    mixed = signal + scale * background
    peak = float(np.max(np.abs(mixed))) or 1.0
    return np.clip(mixed * (30000.0 / peak), -32767, 32767).astype(np.int16)


def _pad(pcm, length, rng):
    if len(pcm) > length:
        start = int(rng.integers(0, len(pcm) - length + 1))
        return pcm[start : start + length]
    left = int(rng.integers(0, length - len(pcm) + 1))
    out = np.zeros(length, dtype=np.int16)
    out[left : left + len(pcm)] = pcm
    return out


def _features(frontend, clips, batch=32):
    arrays = []
    for start in range(0, len(clips), batch):
        chunk = np.stack(clips[start : start + batch])
        # Keep the newest 16 frames so the ONNX graph matches streaming openWakeWord.
        embedded = frontend.embed_clips(chunk, batch_size=batch, ncpu=1)[:, -16:, :]
        arrays.append(embedded)
    return np.concatenate(arrays, axis=0).astype(np.float32)


def generate_dataset(root, config):
    ensure_assets()
    voice = Piper()
    train_speakers, valid_speakers = speakers(voice.speakers, config["seed"])
    noise = _load_noise()
    rooms = _load_rir()
    frontend = AudioFeatures(
        melspec_model_path=str(FRONTEND / "melspectrogram.onnx"),
        embedding_model_path=str(FRONTEND / "embedding_model.onnx"),
        inference_framework="onnx",
        device="cpu",
    )
    lengths = []
    for label in LABELS:
        for text in config[label][:3]:
            lengths.append(len(voice.synthesize(text, train_speakers[0])))
    length = max(RATE * 2, int(round(np.median(lengths) / 1000) * 1000) + 12000)
    counts = {"train": config["train_per_class"], "valid": config["valid_per_class"]}
    pools = {"train": train_speakers, "valid": valid_speakers}
    for split in SPLITS:
        rng = np.random.default_rng(config["seed"] + (0 if split == "train" else 1))
        for label in LABELS:
            target = counts[split]
            feature_path = root / f"{label}_{split}.npy"
            if feature_path.exists() and np.load(feature_path, mmap_mode="r").shape[0] >= target:
                continue
            clips = []
            prompts = config[label]
            while len(clips) < target:
                text = prompts[int(rng.integers(0, len(prompts)))]
                speaker = pools[split][int(rng.integers(0, len(pools[split])))]
                pcm = voice.synthesize(
                    text,
                    speaker,
                    noise=float(rng.uniform(0.55, 0.95)),
                    length=float(rng.choice([0.75, 1.0, 1.25])),
                    noise_w=float(rng.uniform(0.7, 1.0)),
                )
                write_wav(root / "wav" / split / label / f"{len(clips):05d}.wav", pcm)
                for _ in range(config["rounds"]):
                    clips.append(_pad(_mix(pcm, noise, rooms, rng), length, rng))
                    if len(clips) >= target:
                        break
            arrays = []
            for start in range(0, len(clips), 64):
                arrays.append(_features(frontend, clips[start : start + 64]))
            np.save(feature_path, np.concatenate(arrays, axis=0)[:target])
            del clips, arrays
    (root / "meta.json").write_text(
        json.dumps(
            {
                "length": length,
                "train_speakers": len(train_speakers),
                "valid_speakers": len(valid_speakers),
            },
            indent=2,
        )
        + "\n"
    )
