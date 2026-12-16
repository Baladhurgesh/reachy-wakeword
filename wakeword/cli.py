"""Command-line entry points for Reachy wake-word training."""

import argparse
from pathlib import Path

from . import configuration, run_directory
from .data import ensure_assets, generate_dataset
from .model import train_model
from .tts import Piper, write_wav


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("hey_piko.toml"),
        help="Phrase and training settings",
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help="Use a tiny dataset to dry-run the pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="Download pinned public assets")
    preview = sub.add_parser("preview", help="Synthesize a few example clips")
    preview.add_argument("--count", type=int, default=8)
    sub.add_parser("generate", help="Build feature matrices from real clips and synthetic negatives")
    sub.add_parser("train", help="Train and export an ONNX detector bundle")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "fetch":
        ensure_assets()
        print("Assets ready under assets/")
        return
    config = configuration(args.config, small=args.small)
    root = run_directory(config, args.small)
    if args.command == "preview":
        ensure_assets()
        voice = Piper()
        for index, text in enumerate(config["positive"] + config["negative"][:3]):
            if index >= args.count:
                break
            pcm = voice.synthesize(text, index % voice.speakers)
            path = root / "preview" / f"{index:02d}_{text.replace(' ', '_')}.wav"
            write_wav(path, pcm)
            print(path)
        return
    if args.command == "generate":
        generate_dataset(root, config)
        print(f"Features ready under {root}")
        return
    if args.command == "train":
        if not (root / "positive_train.npy").exists():
            generate_dataset(root, config)
        export = train_model(root, config)
        print(f"Bundle: {export}")
        return
    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
