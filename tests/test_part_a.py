import unittest
from pathlib import Path
import tempfile
import torch
from PIL import Image
from src.data.part_a import prepare, split, Triplets, json
from src.data.compare_mining import select, mine, compare, F


class Checks(unittest.TestCase):
    def test_boundaries(self):
        d = torch.tensor([[0.1, 0.5, 0.625, 0.75, 0.875]])
        valid = torch.tensor([[False, True, True, True, True]])
        for mode, target in zip(("hard", "semi-hard", "easy"), (0.5, 0.625, 0.75)):
            self.assertEqual(
                select(torch.tensor([0.5]), d, valid, mode, 0.25).item(), target
            )

    def test_missing(self):
        z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(
            mine(z, torch.tensor([0]), torch.tensor([1]), "hard", 0.2).numel(), 0
        )

    def test_gradient(self):
        z = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]], requires_grad=True)
        loss = mine(z, torch.tensor([0]), torch.tensor([1]), "hard", 0.2)
        loss.mean().backward()
        self.assertTrue(torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "raw", Path(tmp) / "out"
            for i in range(21):
                folder = root / str(i)
                folder.mkdir(parents=True)
                for k in range(1 if i == 20 else 3):
                    Image.new("RGB", (20, 23), (12 * i, 100 * k, 13)).save(
                        folder / f"{k}.jpg"
                    )
            prepare(root, out)
            spec = json.loads((out / "manifest.json").read_text())
            parts = spec["splits"]
            self.assertEqual(parts, split(spec["people"], 42))
            self.assertEqual(parts["unknown"], ["20"])
            ds = Triplets(root, spec["people"], parts["train"], 10)
            a, p, n, i, j = ds[0]
            self.assertFalse(torch.equal(a, p))
            self.assertTrue(torch.equal(a, ds[0][0]))
            self.assertNotEqual(i, j)
            rows = compare(root, out, epochs=1, steps=2, batch=8)
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["val_auc"], rows[1]["val_auc"])
            self.assertTrue((out / "results.pdf").is_file())
