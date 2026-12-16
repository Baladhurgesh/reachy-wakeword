# reachy-wakeword

Train a local [openWakeWord](https://github.com/dscripka/openWakeWord) detector
for Reachy Mini and other Linux robots.

This repository is only the trainer. It downloads public speech assets, builds
synthetic “Hey Piko” clips with Piper, trains a small ONNX classifier, and
exports a checksummed bundle your robot app can load offline.

## Why a separate repo?

Keep training heavy, GPU-only, and optional. Applications such as Unar’s Piko
companion can stay lean: they only need the exported ONNX files and a short
manifest.

## Requirements

- Linux x86_64
- Python 3.11
- ~20 GB free disk for the first full download
- A CUDA GPU helps for training; synthesis and feature extraction also run on CPU

## Quickstart

```bash
git clone https://github.com/Baladhurgesh/reachy-wakeword.git
cd reachy-wakeword
uv sync
# Place openWakeWord v0.5.1 melspectrogram.onnx and embedding_model.onnx under
# assets/frontend/ (see docs/ASSETS.md). Then:
uv run python -m wakeword fetch
uv run python -m wakeword --small preview
uv run python -m wakeword --small generate
uv run python -m wakeword --small train
```

The dry-run writes `runs/hey_piko_small/bundle/` with:

```text
manifest.json          # schema, phrase, sha256 only
wakeword.onnx
melspectrogram.onnx
embedding_model.onnx
```

Training metrics stay next to the run as `metrics.json`, not inside the robot
manifest.

For the full “Hey Piko” recipe:

```bash
uv run python -m wakeword generate
uv run python -m wakeword train
```

That produces `runs/hey_piko/bundle/`.

## Use the bundle in Unar / Piko

After training:

```bash
bash integrations/piko/setup.sh \
  --wake-word \
  --wake-model /path/to/runs/hey_piko/bundle

integrations/piko/.venv/bin/python -m integrations.piko \
  --conversation \
  --wake-word "Hey Piko" \
  --wake-engine openwakeword \
  --still
```

Sherpa remains the default engine. The openWakeWord path is opt-in and offline.

## Phrase config

Edit `hey_piko.toml` or copy it:

```toml
phrase = "Hey Piko"
positive = ["hey piko", "hey pee-koh", "hey, pico"]
negative = ["hey people", "hey peter", "hello piko"]
train_per_class = 25000
valid_per_class = 2000
rounds = 2
steps = 50000
seed = 41
```

Piper’s English phonemizer treats `piko` and `pico` as the same “pee-koh”
pronunciation. Keep the displayed phrase (`phrase`) stable so robot apps can
reject mismatched manifests.

## What this project does not ship

- Real microphone recordings
- Generated WAV files or `.npy` feature matrices
- Trained model weights by default

Publish weights separately with a model card and license review. Third-party
datasets used for training keep their own terms.

## Status

Early. The CLI, asset pins, dry-run path, and bundle schema are the supported
surface. Full-scale accuracy numbers will land after the first serious train
and on-robot evaluation.
