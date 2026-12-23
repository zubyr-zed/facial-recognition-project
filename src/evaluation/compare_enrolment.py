"""Validation-only comparison. Run from the project root."""
from pathlib import Path
import sys
import hashlib
import random
import json
import csv
import torch
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from src.evaluation.part_c import MODEL, MODEL_SHA, MANIFEST, load_encoder, encode

spec = json.loads(MANIFEST.read_text())
if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA:
    raise ValueError("Unexpected weights")
device = "cuda" if torch.cuda.is_available() else "cpu"
model, meta = load_encoder(MODEL, device)
if hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest() != meta["manifest_sha256"]:
    raise ValueError("Unexpected manifest")
people = spec["people"]
ids = sorted(spec["splits"]["validation"])
assert not set(ids).intersection(spec["splits"]["test"] + spec["splits"]["train"])
eligible = [i for i in ids if len(people[i]) >= 4]
others = [i for i in ids if len(people[i]) < 4]
rng = random.Random(4201)
rng.shuffle(eligible)
rng.shuffle(others)
folds = [eligible[j::2] + others[j::2] for j in range(2)]
assert set(folds[0]).isdisjoint(folds[1])
print("Validation identities:",len(ids),"with four or more photos:",len(eligible))
print("Fold sizes:", [len(f) for f in folds], "device:", device)
if len(eligible) < 10:
    raise ValueError("Too few eligible identities for two five-person galleries")
paths = [p for i in ids for p in sorted(people[i])]
vectors = dict(zip(paths, encode(model,paths,device,32)))
methods = ["one", "centroid3", "nearest3"]
budget = .05
trials = 100

def simulate(fold, size, seed):
    r = random.Random(seed)
    allowed = [i for i in fold if len(people[i]) >= 4]
    records = {m: [] for m in methods}
    for _ in range(trials):
        enrolled = r.sample(allowed, size)
        strangers = r.sample([i for i in fold if i not in enrolled], size)
        selected = [r.sample(sorted(people[i]),4) for i in enrolled]
        refs = np.array([[vectors[p] for p in group[:3]] for group in selected])
        known = [vectors[group[3]] for group in selected]
        unknown = [vectors[r.choice(sorted(people[i]))] for i in strangers]
        q = np.stack(known + unknown)
        centers = refs.mean(axis=1)
        lengths = np.linalg.norm(centers,axis=1,keepdims=True)
        if np.any(lengths < 1e-8):
            raise ValueError("Degenerate centroid")
        centers = centers/lengths
        d = np.linalg.norm(q[:,None,None,:]-refs[None,:,:,:],axis=-1)
        dc = np.linalg.norm(q[:,None,:]-centers[None,:,:],axis=-1)
        for method, matrix in zip(methods,[d[:,:,0],dc,d.min(axis=2)]):
            hit = matrix[:size].argmin(axis=1) == np.arange(size)
            dist = matrix.min(axis=1).astype(float)
            records[method].append((hit,dist[:size],dist[size:]))
    return {m:tuple(np.concatenate(v) for v in zip(*records[m])) for m in methods}

def choose(unknown):
    # At most 5% of calibration strangers accepted, with conservative ties.
    return float(np.nextafter(np.sort(unknown)[int(len(unknown)*budget)], -np.inf))

rows = []
for size in (1,5,10):
    if min(len(eligible[j::2]) for j in range(2)) < size:
        continue
    parts = [simulate(folds[j],size,9200+10*size+j) for j in range(2)]
    for method in methods:
        rates = []
        for j in (0,1):
            t = choose(parts[1-j][method][2])
            hit,k,u = parts[j][method]
            accepted = k <= t
            metrics = dict(rank1=float(hit.mean()), correct=float((hit & accepted).mean()),
                           wrong=float((~hit & accepted).mean()), rejected=float((~accepted).mean()),
                           stranger_accepted=float((u<=t).mean()))
            assert np.isclose(metrics["correct"]+metrics["wrong"]+metrics["rejected"],1)
            rates.append(metrics)
            rows.append(dict(size=size,method=method,scored_fold=j,threshold=t,**metrics))
        avg = {k:sum(x[k] for x in rates)/2 for k in rates[0]}
        print(size,method," ".join(f"{k}={v:.2%}" for k,v in avg.items()))
out = Path.home()/"Downloads"/"Part_C_enrolment_comparison.csv"
with out.open("w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("Saved",out)
