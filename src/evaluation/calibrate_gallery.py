"""Run from the repo root. This reads validation photos only and never updates weights."""
from pathlib import Path
import csv
import hashlib
import json
import random
import sys
import numpy as np
import torch

root = Path.cwd()
sys.path.insert(0, str(root))
from src.evaluation.part_c import MODEL, MODEL_SHA, MANIFEST, encode, load_encoder

downloads = Path.home() / "Downloads"
audit = downloads / "Part_C_enrolment_comparison.csv"
dest = root / "configs" / "gallery_v1_centroid3.json"
if dest.exists():
    raise SystemExit(f"Existing config preserved: {dest}")
with audit.open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
rate_keys = ("rank1","correct","wrong","rejected","stranger_accepted")
by_key = {}
for row in rows:
    key = int(row["size"]), row["method"], int(row["scored_fold"])
    if key in by_key:
        raise ValueError(f"Duplicate audit row {key}")
    record = {k: float(row[k]) for k in rate_keys}
    if not all(0 <= x <= 1 for x in record.values()):
        raise ValueError(key)
    if not np.isclose(record["correct"] + record["wrong"] + record["rejected"], 1):
        raise ValueError(f"Known decisions do not sum to 1: {key}")
    if record["correct"] > record["rank1"] + 1e-9:
        raise ValueError(f"Inconsistent rank 1: {key}")
    by_key[key] = record
expected = {(s,m,j) for s in (1,5,10) for m in ("one","centroid3","nearest3") for j in (0,1)}
if set(by_key) != expected:
    raise ValueError("Expected the original 18 comparison rows")
print("Scored folds. Gain is correct acceptance minus the one-photo baseline.")
for size in (1,5,10):
    for j in range(2):
        base = by_key[size,"one",j]
        current = by_key[size,"centroid3",j]
        gain = 100*(current["correct"]-base["correct"])
        print(f"size={size:2} fold={j} gain={gain:+.2f} pp  "
              f"correct={current['correct']:.2%} wrong={current['wrong']:.2%} "
              f"unknown accepted={current['stranger_accepted']:.2%}")
        if gain <= 0 or current["stranger_accepted"] > .05:
            print("  Review this fold before claiming consistent improvement or a 5% bound.")

spec = json.loads(MANIFEST.read_text())
fingerprint = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA:
    raise ValueError("Expected the original Part B best.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
model, meta = load_encoder(MODEL, device)
if meta["manifest_sha256"] != fingerprint or meta["epoch"] != 13:
    raise ValueError("Unexpected checkpoint or split")
splits = spec["splits"]
people = spec["people"]
ids = sorted(splits["validation"])
eligible = [i for i in ids if len(people[i]) >= 4]
if len(set(ids)) != 252 or len(eligible) != 86 or set(ids).intersection(
        splits["train"] + splits["test"] + splits["unknown"]):
    raise ValueError("Check validation inventory")
paths = [p for i in ids for p in sorted(people[i])]
z = dict(zip(paths,encode(model,paths,device,32)))


def centroid(three):
    m = np.asarray(three,dtype=np.float32).mean(axis=0)
    norm = np.linalg.norm(m)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Bad centroid")
    return m/norm


def calibration_distances(size, trials):
    # 20 non-enrolled probes per trial. People repeat across trials.
    rng = random.Random(17000 + size)
    scores = []
    for _ in range(trials):
        enrolled = rng.sample(eligible, size)
        strangers = rng.sample([i for i in ids if i not in enrolled], 20)
        gallery = np.stack([centroid([z[p] for p in rng.sample(sorted(people[i]),3)])
                            for i in enrolled])
        q = np.stack([z[rng.choice(sorted(people[i]))] for i in strangers])
        d = np.linalg.norm(q[:,None,:]-gallery[None,:,:],axis=2)
        scores.extend(d.min(axis=1).tolist())
    return np.sort(np.asarray(scores,dtype=np.float64))


config = dict(method="centroid3", enrollment_photos=3, normalized=True, dimension=128,
              checkpoint_sha256=MODEL_SHA, manifest_sha256=fingerprint, epoch=13,
              metric="euclidean", decision="accept if distance < cutoff_exclusive",
              validation_only=True, target_unknown_acceptance=.05, trials_per_size=250,
              unknown_probes_per_trial=20, seed_base=17000, cutoffs={})
print("Refitting on all validation identities. These are calibration values, not test scores.")
for size in range(1,11):
    scores = calibration_distances(size,config["trials_per_size"])
    if not np.isfinite(scores).all():
        raise ValueError("Bad distances")
    # Strict inequality excludes tied values at the first disallowed position.
    cutoff = float(scores[len(scores)//20])
    rate = float((scores < cutoff).mean())
    if rate > .05 + 1e-9:
        raise ValueError("Calibration error")
    config["cutoffs"][str(size)] = dict(cutoff_exclusive=cutoff,
                                       calibration_unknown_accepted=rate)
    print(f"gallery={size:2} cutoff < {cutoff:.6f} calibration stranger acceptance={rate:.2%}")
dest.parent.mkdir(parents=True, exist_ok=True)
with dest.open("x", encoding="utf-8") as f:
    json.dump(config,f,indent=2,allow_nan=False)
    f.write("\n")
print("Saved",dest)
