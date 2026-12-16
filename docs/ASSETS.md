# Training assets

All large files stay outside Git. Pin revisions are hard-coded in
`wakeword/data.py`.

## Automatic downloads (`python -m wakeword fetch`)

| Asset | Source | Revision |
|---|---|---|
| Negative speech features (~17.3 GB) | [`davidscripka/openwakeword_features`](https://huggingface.co/datasets/davidscripka/openwakeword_features) | `985bf1b47e7f19c07741af82bfe32d5a9dc56096` |
| False-positive validation features (~185 MB) | same dataset | same |
| MIT room impulse responses | [`davidscripka/MIT_environmental_impulse_responses`](https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses) | `b824a1ef2821f112fda0b9cb26e4278c62b425bb` |
| Piper LibriTTS-R medium voice | [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices) | `58a8b9408e89ae616f72cdef2df05ebce43aa58d` |
| AudioSet balanced shard `09.parquet` | [`agkphysics/AudioSet`](https://huggingface.co/datasets/agkphysics/AudioSet) | `0c609e8302cf139307f639c57652032af0a88041` |

## Manual frontend models

Download the official openWakeWord v0.5.1 ONNX frontends into
`assets/frontend/`:

```bash
gh release download v0.5.1 \
  --repo dscripka/openWakeWord \
  --pattern melspectrogram.onnx \
  --pattern embedding_model.onnx \
  --dir assets/frontend
```

Expected SHA-256 digests:

```text
ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f  melspectrogram.onnx
70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f  embedding_model.onnx
```

These files are also copied into every exported robot bundle.
