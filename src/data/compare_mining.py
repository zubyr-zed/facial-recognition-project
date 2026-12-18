"""Short diagnostic experiment for A4. Run after part_a.py."""

import argparse
import csv
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

if __package__:
    from .part_a import ROOT, OUT, Triplets, loader, plt, save_json
else:
    from part_a import ROOT, OUT, Triplets, loader, plt, save_json

MODES = ("easy", "semi-hard", "hard")


def select(ap, distances, allowed, mode, margin):
    """Choose the nearest qualifying negative per row. Infinity means none."""
    lower = ap[:, None]
    masks = {
        "easy": distances >= lower + margin,
        "semi-hard": (distances > lower) & (distances < lower + margin),
        "hard": distances <= lower,
    }
    return distances.masked_fill(~(allowed & masks[mode]), float("inf")).min(1).values


def mine(z, i, j, mode, margin):
    a, p, n = z.chunk(3)
    ap = (a - p).norm(dim=1)
    # All three groups can supply negatives. Exclude every matching identity.
    allowed = i[:, None] != torch.cat((i, i, j))[None, :]
    an = select(
        ap,
        torch.cdist(a, z, compute_mode="donot_use_mm_for_euclid_dist"),
        allowed,
        mode,
        margin,
    )
    valid = an.isfinite()
    losses = F.relu(ap[valid] - an[valid] + margin)
    return losses


def encoder():
    # No batch normalization or weight decay: zero-loss controls must stay frozen.
    layers = []
    channels = 3
    for width in (16, 32, 64):
        layers.extend([nn.Conv2d(channels, width, 3, stride=2, padding=1), nn.ReLU()])
        channels = width
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(1024, 128)
    )


def embed(model, batch, device):
    x = torch.cat(batch[:3]).to(device)
    return F.normalize(model(x), dim=1)


@torch.no_grad()
def validate(model, batches, device, margin):
    model.eval()
    pairs = []
    for batch in batches:
        a, p, n = embed(model, batch, device).chunk(3)
        pairs.append(torch.stack([(a - p).norm(dim=1), (a - n).norm(dim=1)]))
    same, other = torch.cat(pairs, dim=1).cpu()
    labels = torch.cat([torch.ones_like(same), torch.zeros_like(other)])
    auc = roc_auc_score(labels.numpy(), -torch.cat([same, other]).numpy())
    return float(auc), F.relu(same - other + margin).mean().item()


def compare(root=ROOT, out=OUT, epochs=3, steps=40, batch=32, margin=0.2, workers=0):
    if min(epochs, steps, batch) < 1 or not 0 < margin < 2:
        raise ValueError("Positive epochs, steps, batch and margin in (0,2) required")
    spec = json.loads((out / "manifest.json").read_text())
    people, sets, seed = spec["people"], spec["splits"], spec["seed"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    save_json(
        out / "run.json",
        dict(
            seed=seed,
            epochs=epochs,
            steps=steps,
            batch=batch,
            margin=margin,
            device=device,
            torch=str(torch.__version__),
            lr=0.001,
            side=112,
        ),
    )
    # Cache 256 fixed validation triples in host RAM. Test identities stay untouched.
    val = list(
        loader(Triplets(root, people, sets["validation"], 256, seed + 10**9), batch)
    )
    rows = []
    for mode in MODES:
        torch.manual_seed(seed)
        model = encoder().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        for epoch in range(epochs + 1):
            matches = updates = 0
            total = 0.0
            if epoch:
                model.train()
                count = steps * batch
                train = Triplets(
                    root, people, sets["train"], count, seed + (epoch - 1) * count
                )
                for data in loader(train, batch, workers):
                    z = embed(model, data, device)
                    loss = mine(z, data[3].to(device), data[4].to(device), mode, margin)
                    matches += loss.numel()
                    total += loss.detach().sum().item()
                    if loss.numel() and mode != "easy" and loss.max().item() > 0:
                        optimizer.zero_grad(set_to_none=True)
                        loss.mean().backward()
                        optimizer.step()
                        updates += 1
            auc, fixed_loss = validate(model, val, device, margin)
            row = dict(
                mode=mode,
                epoch=epoch,
                eligible=matches,
                updates=updates,
                coverage=matches / (steps * batch) if epoch else None,
                selected_loss=total / matches if matches else None,
                val_auc=auc,
                val_loss=fixed_loss,
            )
            rows.append(row)
            print(row, flush=True)
            with (out / "mining.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key, title in zip(
        axes,
        ["val_auc", "val_loss", "coverage"],
        ["Verification AUC", "Fixed validation loss", "Eligible anchor fraction"],
    ):
        for mode, colour, mark in zip(MODES, ["#be612d", "#11786b", "#254575"], "os^"):
            curve = [r for r in rows if r["mode"] == mode and r[key] is not None]
            ax.plot(
                [r["epoch"] for r in curve],
                [r[key] for r in curve],
                label=mode,
                color=colour,
                marker=mark,
            )
        ax.set(title=title, xlabel="Epoch", xticks=range(epochs + 1))
        ax.legend()
    fig.savefig(out / "mining.png", dpi=150)
    plt.close(fig)
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(out / "results.pdf") as pdf:
        for image in ("exploration", "triplets", "mining"):
            fig, ax = plt.subplots(figsize=(11.7, 8.3))
            ax.imshow(plt.imread(out / (image + ".png")))
            ax.axis("off")
            ax.set_title("LFW   /   " + image.capitalize(), loc="left", fontsize=17)
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.axis("off")
        stats = json.loads((out / "stats.json").read_text())
        ax.text(
            0.02, 0.95, "Part A   /   Data and mining results", size=22, weight="bold"
        )
        ax.text(
            0.02,
            0.86,
            f"{stats['images']:,} photos   •   {stats['identities']:,} identities   •   {stats['singletons']:,} singletons   •   Median {stats['median']:g} images/person",
            size=13,
        )
        ax.text(
            0.02,
            0.79,
            "     ".join(f"{key} = {len(group)}" for key, group in sets.items()),
            size=12,
        )
        ax.text(
            0.02,
            0.67,
            f"Seed {seed}   /   Margin {margin}   /   {epochs} epochs × {steps} batches × {batch} anchors   /   {device}",
            size=12,
        )
        summary = []
        for mode in MODES:
            run = [r for r in rows if r["mode"] == mode]
            last = run[-1]
            summary.append(
                [
                    mode,
                    sum(r["updates"] for r in run),
                    f"{last['coverage']:.1%}",
                    f"{run[0]['val_auc']:.4f}",
                    f"{last['val_auc']:.4f}",
                    f"{last['val_loss']:.4f}",
                ]
            )
        tab = ax.table(
            cellText=summary,
            colLabels=[
                "Mode",
                "Total updates",
                "Final coverage",
                "Initial AUC",
                "Final AUC",
                "Final val. loss",
            ],
            cellLoc="center",
            bbox=[0.02, 0.34, 0.96, 0.26],
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(11)
        ax.text(
            0.02,
            0.23,
            "Coverage measures the fraction of anchors with a qualifying negative. Missing candidates are skipped.",
            size=11,
        )
        ax.text(
            0.02,
            0.17,
            "AUC and loss use the same 256 validation triples for every run. Easy negatives give zero gradient.",
            size=11,
        )
        ax.text(
            0.02,
            0.11,
            "One seed, short diagnostic training. No test identities used. See mining.csv for every epoch.",
            size=11,
        )
        pdf.savefig(fig)
        plt.close(fig)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    for key, default in dict(epochs=3, steps=40, batch=32, workers=0).items():
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--margin", type=float, default=0.2)
    compare(**vars(p.parse_args()))
