"""Part A. Run from the repository root. No GPU or torchvision needed for A1–A3."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path("data/raw/lfw/lfw_funneled")
OUT = Path("outputs/part_a")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def explore(root, out):
    """Read each original image before any resizing. Fail loudly on bad data."""
    if not root.is_dir():
        raise FileNotFoundError(
            f"Expected {root} containing one directory per identity"
        )
    people, sizes, modes = {}, Counter(), Counter()
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        files = sorted(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
        )
        if not files:
            raise ValueError(f"Empty identity or wrong directory level: {folder}")
        people[folder.name] = [p.relative_to(root).as_posix() for p in files]
        for path in files:
            with Image.open(path) as im:
                im.load()
                sizes[f"{im.width}x{im.height}"] += 1
                modes[im.mode] += 1
    counts = {name: len(files) for name, files in people.items()}
    n = list(counts.values())
    if not n:
        raise ValueError("No identity directories found")
    stats = dict(
        identities=len(n),
        images=sum(n),
        singletons=n.count(1),
        eligible=len(n) - n.count(1),
        mean=mean(n),
        median=median(n),
        minimum=min(n),
        maximum=max(n),
        top10_share=sum(sorted(n)[-10:]) / sum(n),
        sizes=sizes,
        modes=modes,
    )
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "stats.json", stats)
    with (out / "people.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["identity", "images"])
        w.writerows(counts.items())
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    x, y = zip(*sorted(Counter(n).items()))
    ax[0].scatter(x, y, color="#10796e", s=15)
    ax[0].set(
        xscale="log",
        yscale="log",
        xlabel="Photos per person (log)",
        ylabel="People (log)",
        title=f"{len(n):,} identities • {sum(n):,} images",
    )
    top = sorted(counts, key=counts.get)[-10:]
    ax[1].barh(top, [counts[k] for k in top], color="#20436a")
    ax[1].set(title="Most represented identities", xlabel="Photos")
    bars = ax[2].bar(list(sizes), list(sizes.values()), color="#c96a34")
    ax[2].bar_label(bars)
    ax[2].margins(y=0.15)
    ax[2].set(title="Original dimensions", xlabel="Width × height", ylabel="Photos")
    fig.savefig(out / "exploration.png", dpi=160)
    plt.close(fig)
    print(json.dumps(stats, indent=2))
    return people


def split(people, seed):
    """Keep singleton identities in the inventory and reserve them for unknown probes."""
    rng = random.Random(seed)
    ids = sorted(k for k in people if len(people[k]) >= 2)
    rng.shuffle(ids)
    k = max(2, round(0.15 * len(ids)))
    if len(ids) - 2 * k < 2:
        raise ValueError("Need at least six identities with two distinct pictures each")
    return dict(
        train=sorted(ids[2 * k :]),
        validation=sorted(ids[:k]),
        test=sorted(ids[k : 2 * k]),
        unknown=sorted(set(people) - set(ids)),
    )


def read_face(path, side):
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((side, side), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)


class Triplets(Dataset):
    """A fixed seed and index reproduce a sample even with multiple workers."""

    def __init__(self, root, people, ids, length, seed=42, side=112):
        self.root, self.people, self.ids = root, people, ids
        self.length, self.seed, self.side = length, seed, side
        if (
            len(set(ids)) != len(ids)
            or len(ids) < 2
            or any(len(people[k]) < 2 for k in ids)
        ):
            raise ValueError("Use at least two unique eligible identities")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        rng = random.Random(self.seed + index)
        i, j = rng.sample(range(len(self.ids)), 2)
        a, p = rng.sample(self.people[self.ids[i]], 2)
        n = rng.choice(self.people[self.ids[j]])
        return (*(read_face(self.root / f, self.side) for f in (a, p, n)), i, j)


def loader(ds, batch=32, workers=0):
    return DataLoader(
        ds,
        batch_size=batch,
        num_workers=workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )


def prepare(root=ROOT, out=OUT, seed=42):
    people = explore(root, out)
    sets = split(people, seed)
    all_ids = sum(sets.values(), [])
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(people):
        raise RuntimeError("Split overlaps or omits identities")
    save_json(out / "manifest.json", dict(seed=seed, people=people, splits=sets))
    print("Identities by split:", {k: len(v) for k, v in sets.items()})
    a, p, n, i, j = next(iter(loader(Triplets(root, people, sets["train"], 32, seed))))
    assert (i != j).all() and a.shape == p.shape == n.shape == (32, 3, 112, 112)
    print("Anchor, positive, negative:", a.shape, p.shape, n.shape)
    fig, axes = plt.subplots(3, 3, figsize=(6, 6), layout="constrained")
    for col, (tensor, title) in enumerate(
        zip((a, p, n), ("Anchor", "Positive", "Random negative"))
    ):
        axes[0, col].set_title(title)
        for row in range(3):
            axes[row, col].imshow(tensor[row].permute(1, 2, 0))
            axes[row, col].axis("off")
    fig.savefig(out / "triplets.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=42)
    prepare(**vars(parser.parse_args()))
