"""Each item is an entire reproducible batch, with two photos per identity."""

import random
import torch
from torch.utils.data import Dataset
from .part_a import read_face


def check_manifest(spec, root):
    people, splits = spec["people"], spec["splits"]
    ids = [
        i for name in ("train", "validation", "test", "unknown") for i in splits[name]
    ]
    if len(ids) != len(set(ids)) or set(ids) != set(people):
        raise ValueError("Overlapping or incomplete identity split")
    files = [f for paths in people.values() for f in paths]
    if len(files) != len(set(files)):
        raise ValueError("Repeated photo path")
    for k in ("train", "validation", "test"):
        if len(splits[k]) < 2 or any(len(people[i]) < 2 for i in splits[k]):
            raise ValueError(f"Ineligible identities in {k}")
    for k in ("train", "validation"):
        for i in splits[k]:
            for f in people[i]:
                path = root / f
                if (
                    not path.resolve().is_relative_to(root.resolve())
                    or not path.is_file()
                ):
                    raise FileNotFoundError(path)


class Balanced(Dataset):
    def __init__(self, root, spec, p, steps, seed):
        self.root, self.people = root, spec["people"]
        self.ids = spec["splits"]["train"]
        self.p, self.steps, self.seed = p, steps, seed
        if not 2 <= p <= len(self.ids):
            raise ValueError(
                "Need 2 <= identities per batch <= training identity count"
            )

    def __len__(self):
        return self.steps

    def __getitem__(self, step):
        if not 0 <= step < self.steps:
            raise IndexError(step)
        rng = random.Random(self.seed + step)
        photos = []
        for identity in rng.sample(self.ids, self.p):
            for f in rng.sample(self.people[identity], 2):
                x = read_face(self.root / f, 112)
                if rng.random() < 0.5:
                    x = x.flip(2)
                photos.append((x * rng.uniform(0.9, 1.1)).clamp(0, 1))
        return torch.stack(photos), torch.arange(self.p).repeat_interleave(2)
