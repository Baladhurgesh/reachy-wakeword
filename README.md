# reachy-wakeword

Train a local [openWakeWord](https://github.com/dscripka/openWakeWord) detector
for Reachy Mini and other Linux robots.

This repository is only the trainer. It downloads public speech and noise
assets, mixes them with your own robot-microphone takes, trains a small ONNX
classifier, and exports a checksummed bundle your robot app can load offline.

## Why a separate repo?

Keep training heavy, GPU-only, and optional. Applications such as Unar’s Piko
companion can stay lean: they only need the exported ONNX files and a short
manifest.

## Requirements

- Linux x86_64
- Python 3.11
- ~20 GB free disk for the first full download
- A CUDA GPU helps for training; synthesis and feature extraction also run on CPU
- More than eight of your own 16 kHz mono “Hey Piko” takes in `real/clips/`

Record those takes on the robot microphone, the same mic the listener uses.
Cut each phrase into its own WAV. `real/` stays on your machine and is gitignored.

## Quickstart

```bash
git clone https://github.com/Baladhurgesh/reachy-wakeword.git
cd reachy-wakeword
uv sync
# Place openWakeWord v0.5.1 melspectrogram.onnx and embedding_model.onnx under
# assets/frontend/ (see docs/ASSETS.md). Put your takes in real/clips/. Then:
uv run python -m wakeword fetch
uv run python -m wakeword generate
uv run python -m wakeword train
```

That produces `runs/hey_piko/bundle/` with:

```text
manifest.json          # schema, phrase, sha256 only
wakeword.onnx
melspectrogram.onnx
embedding_model.onnx
```

Training metrics stay next to the run as `metrics.json`, not inside the robot
manifest. `--small` is the same pipeline with a tiny step budget. It still
needs `real/clips/`.

Positive rows are your takes plus room-and-noise copies of those takes. Each
copy keeps the source take’s loudness, and the noise sits 12–24 dB under the
voice. Negative rows stay synthetic Piper phrases. Eight takes are held out
for validation.

## Use the bundle in Unar / Piko

After training, from the Unar checkout:

```bash
bash integrations/piko/setup.sh \
  --wake-word \
  --wake-model /path/to/runs/hey_piko/bundle

integrations/piko/.venv/bin/python -m integrations.piko \
  --conversation \
  --wake-word "Hey Piko" \
  --wake-engine openwakeword \
  --wobble
```

Start with `--still` if you want voice only. Drop it, and add `--wobble`, once
the phrase wakes reliably and the space around the head is clear. Sherpa
remains the default engine. The openWakeWord path is opt-in and offline.

## Phrase config

Edit `hey_piko.toml` or copy it:

```toml
phrase = "Hey Piko"
positive = ["hey piko"]
negative = ["hey people", "hey peter", "hello piko"]
train_per_class = 25000
valid_per_class = 2000
rounds = 2
steps = 50000
seed = 41
```

Keep the displayed phrase (`phrase`) stable so robot apps can reject mismatched
manifests. Piper is only used for the negative phrases. Spellings that make
espeak pause inside the name, such as “pee-koh” or “hey, pico”, are left out
of the positive list.

## What this project does not ship

- Real microphone recordings
- Generated WAV files or `.npy` feature matrices
- Trained model weights by default

Publish weights separately with a model card and license review. Third-party
datasets used for training keep their own terms.

## Status

The CLI, asset pins, and bundle schema are the supported surface. A “Hey Piko”
model trained on one speaker’s Reachy Mini microphone wakes on that robot.
A rough write-up of that run is in [docs/blog-draft.md](docs/blog-draft.md).
