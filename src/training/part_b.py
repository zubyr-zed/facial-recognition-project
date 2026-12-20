"""Train Part B from the repository root. See PART_B.md for commands."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader

from src.data.part_a import ROOT, Triplets, loader, plt
from src.data.balanced import Balanced, check_manifest
from src.models.embedding import ARCH, FaceEncoder, load_encoder
from src.training.triplet import hinge, semi_hard


def calibrate(same, other):
    """Sweep <= decision boundaries on balanced pairs. Prefer the smaller tie."""
    distances = np.concatenate([same, other])
    scores = -distances
    truth = np.repeat([1, 0], [len(same), len(other)])
    auc = roc_auc_score(truth, scores)
    values = np.unique(distances)
    candidates = np.r_[0.0, (values[1:] + values[:-1]) / 2, values[-1]]
    pred = distances[None, :] <= candidates[:, None]
    acc = (pred == truth).mean(axis=1)
    idx = int(acc.argmax())
    return float(auc), float(candidates[idx]), float(acc[idx])


@torch.inference_mode()
def evaluate(model, batches, device, margin):
    model.eval()
    same, other = [], []
    for batch in batches:
        a, p, n = model(torch.cat(batch[:3]).to(device)).chunk(3)
        same.append((a - p).norm(dim=1).cpu())
        other.append((a - n).norm(dim=1).cpu())
    ap, an = torch.cat(same), torch.cat(other)
    loss = hinge(ap, an, margin).mean().item()
    auc, threshold, acc = calibrate(ap.numpy(), an.numpy())
    return dict(
        loss=loss,
        auc=auc,
        threshold=threshold,
        accuracy=acc,
        mean_ap=ap.mean().item(),
        mean_an=an.mean().item(),
    )


def train_epoch(model, batches, opt, scaler, device, cfg):
    model.train()
    seen = used = updates = 0
    total = 0.0
    for x, labels in batches:
        seen += len(x)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=scaler.is_enabled()):
            z = model(x.to(device, non_blocking=True))
        if not torch.isfinite(z).all():
            raise FloatingPointError("Non-finite embedding. Try --no-amp or lower lr.")
        losses = semi_hard(z, labels.to(device), cfg["margin"])
        if losses.numel() == 0:
            continue
        loss = losses.mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0, error_if_nonfinite=not scaler.is_enabled()
        )
        previous = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        updates += int(scaler.get_scale() >= previous)
        total += losses.detach().sum().item()
        used += losses.numel()
    if not updates:
        raise RuntimeError(
            "No optimizer steps. Check margin, batch, distances and AMP."
        )
    return dict(mined_loss=total / used, coverage=used / seen, updates=updates)


def save(obj, dest):
    temp = dest.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(dest)


def report(rows, out):
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    series = [
        ("Fixed triplet loss", ["train_loss", "val_loss"]),
        ("Validation ROC-AUC", ["val_auc"]),
        ("Semi-hard selection", ["coverage", "mined_loss"]),
    ]
    for ax, (title, keys) in zip(axes, series):
        for key, color in zip(keys, ["#006e68", "#be531c"]):
            valid = [r for r in rows if r[key] is not None]
            ax.plot(
                [r["epoch"] for r in valid],
                [r[key] for r in valid],
                ".-",
                label=key,
                color=color,
            )
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.17)
        ax.legend()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)


def run(args):
    cfg = json.loads(args.config.read_text())
    for k in ("epochs", "steps", "identities", "dim", "margin"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.no_amp:
        cfg["amp"] = False
    if (
        min(cfg[k] for k in ("epochs", "steps", "dim", "train_probe", "val_triplets"))
        < 1
    ):
        raise ValueError("All counts must be positive")
    if not 0 < cfg["margin"] < 2 or cfg["lr"] <= 0:
        raise ValueError("Require 0 < margin < 2 and positive learning rate")
    spec = json.loads(args.manifest.read_text())
    check_manifest(spec, args.root)
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    seed = spec["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    last, best = out / "last.pt", out / "best.pt"
    if not args.resume and any(
        (out / name).exists()
        for name in ("last.pt", "best.pt", "history.csv", "settings.json")
    ):
        raise FileExistsError("Run exists. Use --resume or choose a new --out.")
    model = FaceEncoder(cfg["dim"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and cfg["amp"])
    settings = dict(
        config=cfg,
        seed=seed,
        manifest_sha256=fingerprint,
        architecture=ARCH,
        parameters=sum(p.numel() for p in model.parameters()),
        torch=str(torch.__version__),
        device=device,
        mixed_precision=scaler.is_enabled(),
        preprocessing=dict(
            rgb=True,
            side=112,
            resize="PIL bilinear",
            scale="float / 255",
            internal="2*x-1",
            layout="CHW",
        ),
        dim=cfg["dim"],
        normalized=True,
        metric="euclidean",
        decision="distance <= threshold",
        mining="nearest strict semi-hard",
        photos_per_identity=2,
        augmentation="flip p=0.5, gain [0.9,1.1], clamp [0,1]",
        optimizer="AdamW",
        schedule="cosine",
        clip_norm=5.0,
        validation_seed=seed + 10**9,
        train_probe_seed=seed + 10**8,
    )
    rows = []
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["settings"] != settings or not best.exists():
            raise ValueError(
                "Restore the same config, data, runtime and matching best.pt"
            )
        rows = state["history"]
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        saved_meta = torch.load(best, map_location="cpu", weights_only=True)["meta"]
        if (
            saved_meta["manifest_sha256"] != fingerprint
            or saved_meta["config"] != cfg
            or saved_meta["epoch"] != max(rows[1:], key=lambda r: r["val_auc"])["epoch"]
        ):
            raise ValueError(
                "best.pt and last.pt do not match. Restore a consistent pair."
            )
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    print("Running", settings, flush=True)

    def fixed(split, count, offset):
        ds = Triplets(
            args.root, spec["people"], spec["splits"][split], count, seed + offset
        )
        return list(loader(ds, batch=32))

    probe = fixed("train", cfg["train_probe"], 10**8)
    validation = fixed("validation", cfg["val_triplets"], 10**9)
    for epoch in range(len(rows), cfg["epochs"] + 1):
        lr = opt.param_groups[0]["lr"]
        stats = dict(mined_loss=None, coverage=None, updates=0)
        if epoch:
            # Independent epoch seeds also make resuming at a boundary reproducible.
            torch.manual_seed(seed + epoch)
            ds = Balanced(
                args.root,
                spec,
                cfg["identities"],
                cfg["steps"],
                seed + (epoch - 1) * cfg["steps"],
            )
            batches = DataLoader(
                ds,
                batch_size=None,
                num_workers=args.workers,
                pin_memory=device == "cuda",
            )
            stats = train_epoch(model, batches, opt, scaler, device, cfg)
            schedule.step()
        train = evaluate(model, probe, device, cfg["margin"])
        val = evaluate(model, validation, device, cfg["margin"])
        row = dict(
            epoch=epoch,
            lr=lr,
            **stats,
            train_loss=train["loss"],
            **{"val_" + k: v for k, v in val.items()}
        )
        print(row, flush=True)
        if epoch and val["auc"] > max((r["val_auc"] for r in rows[1:]), default=-1):
            meta = dict(
                **settings,
                epoch=epoch,
                threshold=val["threshold"],
                val_auc=val["auc"],
                val_accuracy=val["accuracy"]
            )
            save(dict(meta=meta, weights=model.state_dict()), best)
        rows.append(row)
        if epoch:
            save(
                dict(
                    settings=settings,
                    history=rows,
                    weights=model.state_dict(),
                    optimizer=opt.state_dict(),
                    schedule=schedule.state_dict(),
                    scaler=scaler.state_dict(),
                ),
                last,
            )
        report(rows, out)
    restored, meta = load_encoder(best, device)
    check = evaluate(restored, validation, device, cfg["margin"])
    if not np.isclose(check["auc"], meta["val_auc"], atol=1e-6):
        raise RuntimeError("Reloaded validation AUC mismatch")
    summary = dict(
        best_epoch=meta["epoch"],
        validation=check,
        baseline_auc=rows[0]["val_auc"],
        improved=check["auc"] > rows[0]["val_auc"],
        reload_checked=True,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    return summary


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument(
        "--manifest", type=Path, default=Path("data/splits/lfw_manifest.json")
    )
    p.add_argument("--config", type=Path, default=Path("configs/part_b.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/checkpoints/part_b"))
    for k in ("epochs", "steps", "identities", "dim"):
        p.add_argument("--" + k, type=int)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--margin", type=float)
    for k in ("resume", "cpu", "no-amp"):
        p.add_argument("--" + k, action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
