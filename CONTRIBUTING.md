# Contributing

## Setup

```bash
uv sync
uv run python -m wakeword fetch
```

Place the verified openWakeWord frontend ONNX files under `assets/frontend/`
as described in [docs/ASSETS.md](docs/ASSETS.md).

## Checks

```bash
uv run python -m unittest discover -s tests -v
uv run python -m wakeword --small preview
```

Use `--small` for local dry runs. Full 25k-clip generation needs a quiet machine
and many gigabytes of disk.

## Pull requests

- Keep source files under 1,000 lines.
- Prefer additive CLI flags and config keys.
- Do not commit recordings, `.npy` features, or trained weights.
- Update `docs/ASSETS.md` when changing pinned revisions.
- Include the command you ran and the observed metrics for training changes.
