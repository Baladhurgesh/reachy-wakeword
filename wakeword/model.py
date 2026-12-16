"""Train and export a tiny openWakeWord classifier."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from . import ACAV, FRONTEND, FRONTEND_FILES, VALIDATION


class Classifier(nn.Module):
    def __init__(self, frames=16, dim=96, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(frames * dim, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, features):
        return torch.sigmoid(self.net(features))


def _loader(path, batch, rng):
    data = np.load(path, mmap_mode="r")

    def sample(n):
        index = rng.integers(0, data.shape[0], size=n)
        return torch.as_tensor(
            np.asarray(data[index], dtype=np.float32).copy(), dtype=torch.float32
        )

    return sample, data.shape[0]


def _false_positive_windows(path, frames=16, stride=1):
    raw = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float32)
    if raw.ndim == 3:
        return raw
    if raw.ndim != 2 or raw.shape[1] != 96:
        raise ValueError(f"Unexpected false-positive feature shape: {raw.shape}")
    windows = np.lib.stride_tricks.sliding_window_view(raw, (frames, raw.shape[1]))[:, 0]
    return np.ascontiguousarray(windows[::stride])


def batch_loss(scores, labels):
    """Class-balanced BCE. A better score on either class lowers this number.

    Positives pull the score up through -log(score). Negatives pull it down
    through -log(1 - score). Each class contributes half, so a large negative
    batch cannot swamp the phrase or inflate the printed loss.
    """
    scores = scores.clamp(1e-6, 1 - 1e-6).view(-1)
    labels = labels.view(-1)
    positive = labels > 0.5
    negative = ~positive
    loss = scores.new_zeros(())
    if positive.any():
        loss = loss - 0.5 * scores[positive].log().mean()
    if negative.any():
        loss = loss - 0.5 * (1 - scores[negative]).log().mean()
    return loss


def _metrics(scores, labels):
    predictions = (scores >= 0.5).astype(np.float32)
    accuracy = float((predictions == labels).mean())
    positives = labels == 1
    recall = float(predictions[positives].mean()) if positives.any() else 0.0
    return accuracy, recall


def train_model(root, config):
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(config["seed"] + 7)
    small = config["train_per_class"] <= 500
    positive, _ = _loader(root / "positive_train.npy", 50, rng)
    adversarial, _ = _loader(root / "negative_train.npy", 50, rng)
    background_path = ACAV if ACAV.exists() else VALIDATION
    background_batch = 256 if small else 1024 if background_path == ACAV else 128
    positive_batch = 128 if small else 50
    adversarial_batch = 128 if small else 50
    background, total_background = _loader(background_path, background_batch, rng)
    hours = total_background * 1.28 / 3600.0
    model = Classifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3 if small else 1e-4)
    history = []
    checkpoints = []
    X_pos = np.load(root / "positive_valid.npy")
    X_neg = np.load(root / "negative_valid.npy")
    # Flat validation features advance one 80 ms embedding frame at a time.
    fp_stride = 8 if small else 1
    X_fp = _false_positive_windows(VALIDATION, stride=fp_stride)
    fp_hours = X_fp.shape[0] * (0.08 * fp_stride) / 3600.0
    best = None
    for step in range(1, config["steps"] + 1):
        if not small and step == config["steps"] // 3:
            for group in optimizer.param_groups:
                group["lr"] = 1e-5
        if not small and step == (2 * config["steps"]) // 3:
            for group in optimizer.param_groups:
                group["lr"] = 1e-6
        x = torch.cat(
            [
                positive(positive_batch).to(device),
                adversarial(adversarial_batch).to(device),
                background(background_batch).to(device),
            ]
        )
        y = torch.cat(
            [
                torch.ones(positive_batch, 1, device=device),
                torch.zeros(adversarial_batch + background_batch, 1, device=device),
            ]
        )
        scores = model(x)
        loss = batch_loss(scores, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == config["steps"]:
            model.eval()
            with torch.no_grad():
                pos = model(torch.as_tensor(X_pos, device=device)).cpu().numpy()[:, 0]
                neg = model(torch.as_tensor(X_neg, device=device)).cpu().numpy()[:, 0]
                fp = []
                for start in range(0, X_fp.shape[0], 4096):
                    chunk = torch.as_tensor(
                        np.asarray(X_fp[start : start + 4096], dtype=np.float32).copy(),
                        device=device,
                    )
                    fp.append(model(chunk).cpu().numpy()[:, 0])
            fp = np.concatenate(fp)
            labels = np.concatenate(
                [np.ones(len(pos), dtype=np.float32), np.zeros(len(neg), dtype=np.float32)]
            )
            accuracy, recall = _metrics(np.concatenate([pos, neg]), labels)
            false_per_hour = float((fp >= 0.5).sum() / fp_hours)
            record = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "accuracy": accuracy,
                "recall": recall,
                "false_per_hour": false_per_hour,
            }
            history.append(record)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            checkpoints.append((record, state))
            rank = recall - 0.02 * false_per_hour
            if best is None or rank >= best[0]["rank"]:
                best = ({**record, "rank": rank}, state)
            print(
                f"step {step} loss={record['loss']:.4f} "
                f"acc={accuracy:.3f} recall={recall:.3f} fp/h={false_per_hour:.2f}",
                flush=True,
            )
            model.train()
    if small or len(checkpoints) < 5:
        model.load_state_dict(best[1])
    else:
        kept = [
            state
            for record, state in checkpoints
            if record["accuracy"] >= np.percentile([h["accuracy"] for h in history], 90)
            and record["recall"] >= np.percentile([h["recall"] for h in history], 90)
            and record["false_per_hour"]
            <= np.percentile([h["false_per_hour"] for h in history], 10)
        ]
        if not kept:
            kept = [best[1]]
        average = {
            key: torch.stack([state[key] for state in kept]).mean(0) for key in kept[0]
        }
        model.load_state_dict(average)
    model.eval()
    export = root / "bundle"
    export.mkdir(parents=True, exist_ok=True)
    onnx_path = export / "wakeword.onnx"
    torch.onnx.export(
        model.cpu(),
        torch.zeros(1, 16, 96),
        str(onnx_path),
        input_names=["features"],
        output_names=["score"],
        opset_version=13,
    )
    onnx.checker.check_model(onnx.load(onnx_path))
    for name in FRONTEND_FILES:
        shutil.copy2(FRONTEND / name, export / name)
    digests = {
        name: hashlib.sha256((export / name).read_bytes()).hexdigest()
        for name in ("wakeword.onnx", "melspectrogram.onnx", "embedding_model.onnx")
    }
    # Robot apps accept only these three top-level keys.
    manifest = {
        "schema": 1,
        "phrase": config["phrase"],
        "sha256": digests,
    }
    (export / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root / "metrics.json").write_text(
        json.dumps(
            {"metrics": best[0], "background_hours": hours, "history": history},
            indent=2,
        )
        + "\n"
    )
    return export
