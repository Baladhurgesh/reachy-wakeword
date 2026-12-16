"""Generate 16 kHz mono WAV clips with the multi-speaker Piper voice."""

import json
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from piper_phonemize import phonemize_espeak

from . import RATE, VOICE


def _join_piko(phonemes):
    """One word, not “pee” then a break then “koh”.

    Espeak marks that break with a second stress, and the length mark holds
    the first syllable open. Piper then inserts a silence before the k.
    """
    phones = list(phonemes)
    index = 0
    while index <= len(phones) - 6:
        if phones[index : index + 5] == ["p", "ˈ", "i", "ː", "k"] and phones[index + 5] in {"ˈ", "o"}:
            phones[index : index + 5] = ["p", "ˈ", "i", "k"]
            if phones[index + 4] == "ˈ":
                del phones[index + 4]
        index += 1
    return phones


def _ids(config, text):
    phonemes = _join_piko(
        [
            phone
            for sentence in phonemize_espeak(text, config["espeak"]["voice"])
            for phone in sentence
        ]
    )
    table = config["phoneme_id_map"]
    tokens = list(table["^"])
    for phone in phonemes:
        if phone in table:
            tokens.extend(table[phone])
            tokens.extend(table["_"])
    tokens.extend(table["$"])
    return tokens


def _resample(audio, source, target=RATE):
    if source == target:
        return audio.astype(np.float32)
    duration = audio.shape[-1] / source
    samples = max(1, int(round(duration * target)))
    positions = np.linspace(0, audio.shape[-1] - 1, samples)
    return np.interp(positions, np.arange(audio.shape[-1]), audio).astype(np.float32)


def _trim(pcm):
    power = pcm.astype(np.float32) ** 2
    window = RATE // 100
    energy = np.convolve(power, np.ones(window) / window, mode="same")
    keep = np.flatnonzero(energy > 0.0004 * energy.max())
    if keep.size == 0:
        return pcm
    start = max(0, int(keep[0]) - window)
    stop = min(len(pcm), int(keep[-1]) + window)
    return pcm[start:stop]


def _pcm16(audio):
    peak = float(np.max(np.abs(audio))) or 1.0
    return np.clip(audio * (30000.0 / peak), -32767, 32767).astype(np.int16)


class Piper:
    def __init__(self, path=VOICE):
        path = Path(path)
        self.config = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        self.session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self.speakers = int(self.config["num_speakers"])
        self.rate = int(self.config["audio"]["sample_rate"])

    def synthesize(self, text, speaker, *, noise=0.667, length=1.0, noise_w=0.8):
        tokens = np.asarray([_ids(self.config, text)], dtype=np.int64)
        audio = self.session.run(
            None,
            {
                "input": tokens,
                "input_lengths": np.asarray([tokens.shape[1]], dtype=np.int64),
                "scales": np.asarray([noise, length, noise_w], dtype=np.float32),
                "sid": np.asarray([speaker], dtype=np.int64),
            },
        )[0].reshape(-1)
        return _pcm16(_trim(_resample(audio, self.rate)))


def write_wav(path, pcm, rate=RATE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def speakers(total, seed):
    order = np.random.default_rng(seed).permutation(total)
    cut = max(1, total // 5)
    return sorted(order[cut:].tolist()), sorted(order[:cut].tolist())
