"""Run from the repository root. Reads validation images and existing test CSVs."""
from pathlib import Path
import csv
import json
import hashlib
import sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path.cwd()))
from src.evaluation.part_c import (MODEL, MODEL_SHA, MANIFEST, load_encoder,
                                   protocol, encode, nearest, calibrate)

base = Path("outputs/metrics/part_c")
report = json.loads((base/"summary.json").read_text())
v = report["verification"]
g = report["identification"]

def read_csv(name):
    with (base/name).open(newline="") as f:
        return list(csv.DictReader(f))

pairs = read_csv("pairs.csv")
y = np.array([int(x["same"]) for x in pairs])
d = np.array([float(x["distance"]) for x in pairs])
accepted = d <= v["threshold"]
assert len(y) == 504 and y.sum() == 252
assert np.isclose(roc_auc_score(y, -d), v["auc"])
assert np.isclose((accepted == y).mean(), v["accuracy"])
for key, truth, decision in [("tp",1,1),("tn",0,0),("fp",0,1),("fn",1,0)]:
    assert ((y == truth) & (accepted == decision)).sum() == v[key]
rows = read_csv("identification.csv")
assert len(rows) == 252 and all(r["prediction"] == "Unknown" for r in rows)
assert sum(r["truth"] == r["nearest_slot"] for r in rows[:126]) == 31
assert min(float(r["distance"]) for r in rows) > g["threshold"]
print("Original held-out CSVs agree with the reported scores. No thresholds fitted on test.")

spec = json.loads(MANIFEST.read_text())
assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == MODEL_SHA
device = "cuda" if torch.cuda.is_available() else "cpu"
model, meta = load_encoder(MODEL, device)
assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest() == meta["manifest_sha256"]
refs, queries = protocol(spec, "validation")
n = 126
z = encode(model, refs[:n]+queries, device, 32)
gallery, known, strangers = np.split(z, 3)
i, dist = nearest(gallery, z[n:])
t = calibrate(i, dist, n)
print("Validation only. Reproduced threshold:", t, "minimum distance:", dist.min())
print("Original threshold:", g["threshold"], "matches:", np.isclose(t, g["threshold"]))
print("Validation accepted at reproduced threshold:", int((dist <= t).sum()), "of 252")
print("Reject-all candidate selected:", bool(t < dist.min()))
print("Validation rank 1:", (i[:n] == np.arange(n)).mean())

def matrix(a,b):
    return np.linalg.norm(a[:,None,:]-b[None,:,:], axis=2).astype(float)

dk, du = matrix(known,gallery), matrix(strangers,gallery)
rng = np.random.default_rng(42)
results = []
for size in [126, 25, 10, 5]:
    # A full permutation is divided into galleries. Keep a balanced set of probes.
    groups = []
    for _ in range(1 if size == 126 else 20):
        order = rng.permutation(n)
        others = rng.permutation(n)
        for j in range(0,n-size+1,size):
            ids = order[j:j+size]
            kg = dk[np.ix_(ids,ids)]
            ug = du[np.ix_(others[j:j+size],ids)]
            groups.append((kg.argmin(1)==np.arange(size),kg.min(1),ug.min(1)))
    hit,k,u = [np.concatenate(x) for x in zip(*groups)]
    print("\nGallery",size,"validation rank 1",round(hit.mean(),4))
    # Largest threshold immediately below the first disallowed unknown distance.
    for budget in [.01,.05,.10]:
        cut = float(np.nextafter(np.sort(u)[int(budget*len(u))], -np.inf))
        ok = k <= cut
        row = dict(gallery=size, unknown_budget=budget, threshold=cut,
                   rank1=float(hit.mean()), known_correct=float((hit & ok).mean()),
                   known_wrong=float((~hit & ok).mean()), known_rejected=float((~ok).mean()),
                   unknown_accepted=float((u <= cut).mean()))
        results.append(row)
        print(" ".join(f"{key}={value:.4f}" for key,value in row.items() if key not in ("rank1","gallery")))

path = Path.home()/"Downloads"/"Part_C_validation_audit.csv"
with path.open("w", newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
print("Saved",path)
