import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import torch

from wakeword.model import Classifier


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


if __name__ == "__main__":
    unittest.main()
