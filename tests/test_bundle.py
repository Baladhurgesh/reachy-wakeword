import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import torch

from wakeword.data import REAL_SHARE, _pad, _restore_rms
from wakeword.model import Classifier, batch_loss
from wakeword.tts import _join_piko


class BundleTests(unittest.TestCase):
    def test_classifier_exports_openwakeword_shapes(self):
        model = Classifier()
        model.eval()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "wakeword.onnx"
            torch.onnx.export(
                model,
                torch.zeros(1, 16, 96),
                str(path),
                input_names=["features"],
                output_names=["score"],
                opset_version=13,
            )
            graph = onnx.load(path)
            onnx.checker.check_model(graph)
            self.assertEqual(
                [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim[1:]],
                [16, 96],
            )
            score = model(torch.zeros(2, 16, 96)).detach().numpy()
            self.assertEqual(score.shape, (2, 1))
            self.assertTrue(np.all((score >= 0) & (score <= 1)))

    def test_manifest_schema(self):
        manifest = {
            "schema": 1,
            "phrase": "Hey Piko",
            "sha256": {
                "wakeword.onnx": "a" * 64,
                "melspectrogram.onnx": "b" * 64,
                "embedding_model.onnx": "c" * 64,
            },
        }
        self.assertEqual(json.loads(json.dumps(manifest))["schema"], 1)

    def test_piko_phonemes_stay_one_word(self):
        paused = ["h", "ˈ", "e", "ɪ", " ", "p", "ˈ", "i", "ː", "k", "ˈ", "o", "ʊ"]
        self.assertEqual(
            _join_piko(paused),
            ["h", "ˈ", "e", "ɪ", " ", "p", "ˈ", "i", "k", "o", "ʊ"],
        )
        people = ["p", "ˈ", "i", "ː", "p", "ə", "l"]
        self.assertEqual(_join_piko(people), people)

    def test_room_restore_keeps_source_loudness(self):
        signal = np.array([0.1, -0.2, 0.05, 0.0], np.float32)
        target = 0.25
        out = _restore_rms(signal, target)
        self.assertAlmostEqual(float(np.sqrt(np.mean(out * out))), target, places=5)

    def test_positive_set_is_only_real_audio(self):
        target = 25000
        real = int(target * REAL_SHARE)
        self.assertEqual(target - real, 0)

    def test_loss_falls_when_scores_move_toward_labels(self):
        labels = torch.tensor([[1.0], [0.0]])
        worse = torch.tensor([[0.2], [0.8]])
        better = torch.tensor([[0.8], [0.2]])
        self.assertLess(float(batch_loss(better, labels)), float(batch_loss(worse, labels)))
        self.assertLess(
            float(batch_loss(torch.tensor([[0.9]]), torch.ones(1, 1))),
            float(batch_loss(torch.tensor([[0.4]]), torch.ones(1, 1))),
        )
        self.assertLess(
            float(batch_loss(torch.tensor([[0.1]]), torch.zeros(1, 1))),
            float(batch_loss(torch.tensor([[0.6]]), torch.zeros(1, 1))),
        )

    def test_training_clip_ends_on_the_phrase(self):
        pcm = np.ones(8000, np.int16)
        out = _pad(pcm, 32000, np.random.default_rng(0))
        heard = np.flatnonzero(out)
        self.assertLessEqual(32000 - 1 - int(heard[-1]), 3200)
        self.assertGreater(int(heard[0]), 16000)


if __name__ == "__main__":
    unittest.main()
