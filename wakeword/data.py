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


def _rms(samples):
    return float(np.sqrt(np.mean(np.square(samples), dtype=np.float64)))


def _restore_rms(signal, target_rms):
    return signal * (target_rms / (_rms(signal) or 1.0))


def _mix(pcm, noise, rir, rng):
    """Add room and noise without changing the take's loudness.

    The voice is returned at the same RMS as the recording. Noise stays 12–24 dB
    under that voice. Only a clip that would clip is turned down.
    """
    signal = pcm.astype(np.float32) / 32768.0
    voice_rms = _rms(signal)
    if rng.random() < 0.85:
        room = rir[int(rng.integers(0, len(rir)))]
        signal = np.convolve(signal, room / (np.linalg.norm(room) + 1e-8), mode="full")
        signal = signal[: max(len(pcm), RATE)]
        signal = _restore_rms(signal, voice_rms)
    background = noise[int(rng.integers(0, len(noise)))]
    if len(background) < len(signal):
        repeats = math.ceil(len(signal) / len(background))
        background = np.tile(background, repeats)
    start = int(rng.integers(0, max(1, len(background) - len(signal) + 1)))
    background = background[start : start + len(signal)]
    snr = float(rng.uniform(12.0, 24.0))
    scale = math.sqrt((signal @ signal + 1e-9) / (10 ** (snr / 10) * (background @ background) + 1e-9))
    mixed = signal + scale * background
    peak = float(np.max(np.abs(mixed))) or 1.0
    limit = 32767.0 / 32768.0
    if peak > limit:
        mixed *= limit / peak
    return np.clip(np.rint(mixed * 32768.0), -32767, 32767).astype(np.int16)


def _pad(pcm, length, rng):
    """Keep the phrase at the end. The detector only sees the latest 1.28 s."""
    if len(pcm) > length:
        return pcm[-length:]
    tail = int(rng.integers(0, min(length - len(pcm), RATE // 5) + 1))
    out = np.zeros(length, dtype=np.int16)
    out[length - tail - len(pcm) : length - tail] = pcm
    return out


def _features(frontend, clips, batch=32):
    """Newest 16 frames, using the robot's 512-sample blocks.

    A short tail of silence flushes the phrase out of the listener's pending
    buffer. The robot does that naturally because audio keeps arriving.
    """
    del batch
    mel_name = frontend.melspec_model.get_inputs()[0].name
    emb_name = frontend.embedding_model.get_inputs()[0].name
    mel, emb = frontend.melspec_model.run, frontend.embedding_model.run
    hop, overlap, block = 1280, 480, 512
    rows = []
    for clip in clips:
        audio = np.concatenate([clip, np.zeros(hop + overlap, np.int16)])
        pending = np.zeros(overlap, np.int16)
        spec = np.full((76, 32), -8, np.float32)
        frames = np.empty((16, 96), np.float32)
        frames[:] = emb(None, {emb_name: spec[None, :, :, None]})[0].reshape(96)
        for start in range(0, len(audio) - block + 1, block):
            pending = np.concatenate([pending, audio[start : start + block]])
            if len(pending) < hop + overlap:
                continue
            window = pending[: hop + overlap].astype(np.float32)[None, :]
            pending = pending[hop:]
            spec = np.vstack([spec[8:], mel(None, {mel_name: window})[0][0, 0] / 10 + 2])[-76:]
            frames = np.vstack(
                [frames[1:], emb(None, {emb_name: spec[None, :, :, None]})[0].reshape(96)]
            )
        rows.append(frames)
    return np.stack(rows).astype(np.float32)


REAL_SHARE = 1  # Positive rows are Reachy takes and augmented copies of those takes.
REAL_HOLDOUT = 8


def _load_real():
    root = Path("real/clips")
    clips = []
    for path in sorted(root.glob("*.wav")):
        audio, rate = sf.read(path, dtype="int16", always_2d=False)
        if int(rate) != RATE:
            raise ValueError(f"Unexpected sample rate in {path}")
        clips.append(np.asarray(audio, dtype=np.int16).reshape(-1))
    return clips


def _split_real(clips, seed):
    if len(clips) <= REAL_HOLDOUT:
        return clips, []
    order = np.random.default_rng(seed).permutation(len(clips))
    held = set(order[:REAL_HOLDOUT].tolist())
    train = [clip for index, clip in enumerate(clips) if index not in held]
    valid = [clip for index, clip in enumerate(clips) if index in held]
    return train, valid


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
    real_train, real_valid = _split_real(_load_real(), config["seed"])
    real_pools = {"train": real_train, "valid": real_valid}
    for split in SPLITS:
        rng = np.random.default_rng(config["seed"] + (0 if split == "train" else 1))
        for label in LABELS:
            target = counts[split]
            feature_path = root / f"{label}_{split}.npy"
            if feature_path.exists() and np.load(feature_path, mmap_mode="r").shape[0] >= target:
                continue
            clips = []
            prompts = config[label]
            real_pool = real_pools[split] if label == "positive" else []
            n_real = int(target * REAL_SHARE) if label == "positive" else 0
            if label == "positive" and (not real_pool or n_real < target):
                raise FileNotFoundError("real/clips has no takes for the positive set")
            n_clean = min(len(real_pool), n_real)
            n_aug = n_real - n_clean
            while len(clips) < target - n_real:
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
                    if len(clips) >= target - n_real:
                        break
            for pcm in real_pool[:n_clean]:
                clips.append(_pad(pcm, length, rng))
            for _ in range(n_aug):
                pcm = real_pool[int(rng.integers(0, len(real_pool)))]
                clips.append(_pad(_mix(pcm, noise, rooms, rng), length, rng))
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
                "real_train_clips": len(real_train),
                "real_valid_clips": len(real_valid),
                "real_share": REAL_SHARE if real_train else 0,
                "loudness": "matched_to_source" if real_train else "synthetic",
            },
            indent=2,
        )
        + "\n"
    )
