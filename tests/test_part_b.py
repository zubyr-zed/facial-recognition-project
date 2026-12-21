import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.data.balanced import Balanced, check_manifest
from src.data.part_a import split
from src.models.embedding import FaceEncoder, load_encoder
from src.training.part_b import calibrate, parse, run
from src.training.triplet import hinge, semi_hard


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_shape_and_shared_weights(self):
        net = FaceEncoder().eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 707432)
        x = torch.rand(6, 3, 112, 112)
        with torch.no_grad():
            z = net(x)
            self.assertEqual(z.shape, (6, 128))
            torch.testing.assert_close(z.norm(dim=1), torch.ones(6))
            torch.testing.assert_close(net(x[:1]), z[:1], atol=1e-6, rtol=1e-5)
        with self.assertRaises(ValueError):
            net(torch.rand(1, 112, 112, 3))

    def test_hinge_and_gradient(self):
        dp = torch.tensor([0.6, 0.6, 0.6], requires_grad=True)
        losses = hinge(dp, torch.tensor([1.0, 0.7, 0.4]), 0.2)
        torch.testing.assert_close(losses, torch.tensor([0.0, 0.1, 0.4]))
        losses.sum().backward()
        torch.testing.assert_close(dp.grad, torch.tensor([0.0, 1.0, 1.0]))

    def test_mining(self):
        z = torch.tensor([[0.0], [0.5], [0.75], [1.75]], requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        losses = semi_hard(z, labels, 0.5)
        torch.testing.assert_close(losses, torch.tensor([0.25, 0.25]))
        losses.mean().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad.abs().sum().item(), 0.0)
        self.assertEqual(semi_hard(z, labels, 0.25).numel(), 0)
        with self.assertRaises(ValueError):
            semi_hard(z, torch.arange(4), 0.5)

    def test_calibration(self):
        a, t, acc = calibrate(np.array([0.2, 0.4]), np.array([0.8, 1.0]))
        self.assertAlmostEqual(t, 0.6)
        self.assertEqual((a, acc), (1.0, 1.0))
        self.assertEqual(calibrate(np.ones(2), np.ones(2))[0], 0.5)

    def test_balanced_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            people = {str(i): [f"{i}_{j}.png" for j in range(3)] for i in range(16)}
            spec = dict(people=people, seed=42, splits=split(people, 42))
            rng = np.random.default_rng(42)
            for k in ("train", "validation"):
                for i in spec["splits"][k]:
                    for filename in people[i]:
                        Image.fromarray(
                            rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
                        ).save(root / filename)
            check_manifest(spec, root)
            ds = Balanced(root, spec, 6, 2, 42)
            x, y = ds[0]
            torch.testing.assert_close(x, ds[0][0])
            self.assertEqual(y.tolist(), [i for i in range(6) for _ in range(2)])
            manifest = root / "spec.json"
            manifest.write_text(json.dumps(spec))
            cfg = json.loads(Path("configs/part_b.json").read_text())
            cfg.update(train_probe=4, val_triplets=5, steps=2, epochs=2, identities=6)
            config = root / "config.json"
            config.write_text(json.dumps(cfg))
            args = parse(
                [
                    "--cpu",
                    "--root",
                    tmp,
                    "--manifest",
                    str(manifest),
                    "--out",
                    tmp,
                    "--config",
                    str(config),
                ]
            )
            # Simulate interruption after epoch 1, then finish epoch 2.
            from src.training.part_b import report

            def interrupt(rows, out):
                report(rows, out)
                if len(rows) == 2:
                    raise InterruptedError()

            with patch("src.training.part_b.report", interrupt), self.assertRaises(
                InterruptedError
            ):
                run(args)
            with self.assertRaises(FileExistsError):
                run(args)
            args.resume = True
            result = run(args)
            self.assertTrue(result["reload_checked"])
            net, meta = load_encoder(root / "best.pt")
            self.assertFalse(net.training)
            self.assertEqual(meta["epoch"], result["best_epoch"])
            self.assertEqual(len((root / "history.csv").read_text().splitlines()), 4)
            self.assertTrue((root / "curves.png").is_file())
            spec["splits"]["test"].append(spec["splits"]["train"][0])
            with self.assertRaises(ValueError):
                check_manifest(spec, root)


if __name__ == "__main__":
    unittest.main()
