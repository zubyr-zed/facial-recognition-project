"""Part C. Run from repository root using python -m src.evaluation.part_c."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

from src.models.embedding import load_encoder

ROOT = Path("data/raw/lfw/lfw_funneled")
MODEL = Path("outputs/checkpoints/part_b/best.pt")
MANIFEST = Path("data/splits/lfw_manifest.json")
MODEL_SHA = "eb49999d1e8b3f37e8bbabf9a343b507f41b06e97e879d75a08b530880144c7a"
SEED = 42


def protocol(spec, name):
    """One pair per identity. First half enrolled for the open-set task."""
    rng = random.Random(SEED + (1 if name == "validation" else 2))
    ids = sorted(spec["splits"][name])
    rng.shuffle(ids)
    if len(ids) != 252 or len(set(ids)) != len(ids):
        raise ValueError("Expected 252 distinct identities")
    pairs = [rng.sample(sorted(spec["people"][i]), 2) for i in ids]
    refs, queries = zip(*pairs)
    return list(refs), list(queries)


def read_face(path):
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((112, 112), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255


@torch.inference_mode()
def encode(model, files, device, batch):
    pieces = []
    for i in range(0, len(files), batch):
        x = torch.stack([read_face(ROOT / f) for f in files[i:i+batch]])
        z = model(x.to(device)).cpu().numpy()
        if z.shape != (len(x), 128) or not np.isfinite(z).all():
            raise ValueError("Invalid embeddings")
        if not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4):
            raise ValueError("Expected L2-normalised embeddings")
        pieces.append(z)
    return np.concatenate(pieces)


def verify(refs, queries, threshold):
    same = np.linalg.norm(queries - refs, axis=1)
    other = np.linalg.norm(queries - np.roll(refs, 1, axis=0), axis=1)
    same, other = same.astype(float), other.astype(float)
    d = np.r_[same, other]
    y = np.repeat([1, 0], len(refs))
    accept = d <= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, accept.astype(int), labels=[0, 1]).ravel())
    fpr, tpr, _ = roc_curve(y, -d)
    stats = dict(accuracy=float((accept == y).mean()), auc=float(roc_auc_score(y, -d)),
                 threshold=float(threshold), tp=tp, tn=tn, fp=fp, fn=fn,
                 far=fp/(fp+tn), frr=fn/(fn+tp),
                 mean_same=float(same.mean()), mean_different=float(other.mean()))
    return stats, same, other, fpr, tpr


def nearest(gallery, probes):
    """One reference per person. Process in chunks to limit memory."""
    indices, scores = [], []
    for start in range(0, len(probes), 128):
        q = probes[start:start+128]
        d = np.linalg.norm(q[:, None, :] - gallery[None, :, :], axis=2)
        indices.append(d.argmin(axis=1))
        scores.append(d.min(axis=1))
    return np.concatenate(indices), np.concatenate(scores).astype(float)


def open_metrics(index, distance, n, threshold):
    # First n probes correspond to gallery slots 0..n-1. Others are unknown.
    right = index[:n] == np.arange(n)
    accepted = distance <= threshold
    known = accepted[:n]
    unknown = accepted[n:]
    return dict(gallery_size=n, known_probes=n, unknown_probes=len(unknown),
                threshold=float(threshold), closed_rank1=float(right.mean()),
                correct_accepted=float((right & known).mean()),
                wrong_accepted=float((~right & known).mean()),
                known_rejected=float((~known).mean()),
                unknown_rejected=float((~unknown).mean()),
                unknown_accepted=float(unknown.mean()))


def calibrate(index, dist, n):
    # Validation only. Include a reject-all candidate and retain the smaller tie.
    u = np.unique(dist.astype(float))
    candidates = np.r_[np.nextafter(u[0], -np.inf), (u[1:] + u[:-1])/2, u[-1]]
    scores = []
    for t in candidates:
        s = open_metrics(index, dist.astype(float), n, float(t))
        scores.append((s["correct_accepted"] + s["unknown_rejected"]) / 2)
    return float(candidates[np.argmax(scores)])


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_results(figs, stats, same, other, fpr, tpr, a, b):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, color="#00796b", lw=2, label=f"AUC {stats['auc']:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.scatter(stats["far"], 1-stats["frr"], color="#bc481a", label="Frozen threshold")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out verification ROC")
    ax.legend()
    finish(fig, figs/"roc.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    for values, label, color in [(same,"Same","#00796b"),(other,"Different","#c45819")]:
        ax.hist(values, bins=np.linspace(0, 2, 41), alpha=.62, label=label, color=color)
    ax.axvline(stats["threshold"], color="black", ls="--", label="Verification threshold")
    ax.set(xlabel="Euclidean distance", ylabel="Pairs", title="Held-out pair distances")
    ax.legend()
    finish(fig, figs/"distances.png")
    k = 12
    pca = PCA(n_components=2, svd_solver="full")
    xy = pca.fit_transform(np.vstack([a[:k], b[:k]]))
    fig, ax = plt.subplots(figsize=(7, 5))
    for i in range(k):
        points = xy[[i, i+k]]
        ax.plot(*points.T, "o-", color=plt.cm.tab20(i), alpha=.8)
        ax.annotate(str(i+1), points[0], xytext=(3, 4), textcoords="offset points")
    ax.set(title=f"PCA of 12 test identities | {pca.explained_variance_ratio_.sum():.1%} variance",
           xlabel="PC 1", ylabel="PC 2")
    finish(fig, figs/"pca.png")


def examples(private, refs, queries, same, other, t):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for col, (label, condition, values, shift) in enumerate([
            ("True accept", same <= t, same, 0), ("False reject", same > t, same, 0),
            ("True reject", other > t, other, 1), ("False accept", other <= t, other, 1)]):
        for ax in axes[:, col]:
            ax.axis("off")
        candidates = np.flatnonzero(condition)
        if not len(candidates):
            axes[0,col].set_title(label + "\nNo example")
            continue
        i = int(candidates[np.argmin(abs(values[candidates]-t))])
        axes[0,col].set_title(f"{label}\nd = {values[i]:.4f}")
        for ax, path in zip(axes[:,col], [queries[i], refs[i-shift]]):
            with Image.open(ROOT / path) as im:
                ax.imshow(im.convert("RGB"))
    fig.suptitle("Closest cases to the verification threshold | query above reference")
    finish(fig, private/"examples.png")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--check", action="store_true", help="No held-out images used")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch must be positive")
    spec = json.loads(MANIFEST.read_text())
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if sha != MODEL_SHA:
        raise ValueError("Expected your original Part B best.pt. Verify the ZIP and checkpoint.")
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, meta = load_encoder(MODEL, device)
    if (model.training or meta["epoch"] != 13 or meta["manifest_sha256"] != digest
            or meta["metric"] != "euclidean" or meta["dim"] != 128):
        raise ValueError("Checkpoint or manifest mismatch")
    ids = sum([spec["splits"][s] for s in ["train","validation","test","unknown"]], [])
    all_files = [f for name in ids for f in spec["people"][name]]
    if len(set(ids)) != len(ids) or len(set(all_files)) != len(all_files):
        raise ValueError("Data leakage in manifest")
    vref, vq = protocol(spec, "validation")
    ref, q = protocol(spec, "test")
    for f in vref + vq + ref + q:
        if not (ROOT/f).is_file():
            raise FileNotFoundError(ROOT/f)
    n = len(ref)//2
    t = float(meta["threshold"])
    print("Device", device, "epoch", meta["epoch"], "verification threshold", t)
    if args.check:
        encode(model, vref[:2], device, args.batch)
        print("Validation-only preflight passed")
        return

    figs = Path("outputs/figures/part_c")
    metrics = Path("outputs/metrics/part_c")
    private = Path.home()/"Downloads"/"Part_C_private"
    archive = private.parent/"Part_C_results.zip"
    if archive.exists() or any(d.exists() and any(d.iterdir()) for d in (figs, metrics, private)):
        raise FileExistsError("Archive prior Part C outputs before a fresh run.")
    for d in [figs, metrics, private]:
        d.mkdir(parents=True, exist_ok=True)
    print("Calibrating gallery rejection on validation identities only...")
    vz = encode(model, vref[:n]+vq, device, args.batch)
    vi, vd = nearest(vz[:n], vz[n:])
    tau = calibrate(vi, vd, n)
    print("Frozen identification threshold", tau)
    started = time.perf_counter()
    a, b = np.split(encode(model, ref+q, device, args.batch), 2)
    seconds = time.perf_counter()-started
    stats, same, other, fpr, tpr = verify(a, b, t)
    idx, dist = nearest(a[:n], b)
    opened = open_metrics(idx, dist, n, tau)
    report = dict(verification=stats, identification=opened, seed=SEED,
                  epoch=meta["epoch"], checkpoint_sha256=sha, manifest_sha256=digest,
                  device=device, torch=str(torch.__version__), batch=args.batch,
                  images=len(ref+q), encoding_seconds=seconds,
                  images_per_second=len(ref+q)/seconds,
                  protocol="252 test identities, two photos each, cyclic impostors. First 126 enrolled. One query per identity.")
    with (metrics/"pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query","reference","same","distance","accepted"])
        for i in range(len(q)):
            for j, truth, d in [(i,1,same[i]), ((i-1)%len(q),0,other[i])]:
                w.writerow([i,j,truth,float(d),int(d<=t)])
    with (metrics/"identification.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probe","truth","nearest_slot","distance","prediction"])
        for i, (j,d) in enumerate(zip(idx, dist)):
            w.writerow([i, i if i<n else "Unknown", j, float(d), j if d<=tau else "Unknown"])
    # Only the private mapping relates anonymous slots to LFW names and paths.
    (private/"mapping.json").write_text(json.dumps(list(zip(ref,q)), indent=2))
    plot_results(figs, stats, same, other, fpr, tpr, a, b)
    examples(private, ref, q, same, other, t)
    (metrics/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with ZipFile(archive,"x", ZIP_DEFLATED) as z:
        for d in [metrics, figs]:
            for path in sorted(d.iterdir()):
                if path.is_file() and path.suffix in {".json",".png",".csv"}:
                    z.write(path, path.as_posix())
    print(json.dumps(report, indent=2))
    print("Results:", archive, "Private examples:", private)


if __name__ == "__main__":
    run()
