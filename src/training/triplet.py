"""Ordinary Euclidean distances throughout. Every row is an anchor."""

import torch


def hinge(d_pos, d_neg, margin):
    return (d_pos - d_neg + margin).clamp_min(0)


def semi_hard(z, labels, margin):
    """Return unreduced losses. Each identity must occur exactly twice."""
    same = labels[:, None] == labels[None, :]
    if not (same.sum(1) == 2).all():
        raise ValueError("Expected two distinct photos per identity")
    d = torch.cdist(z.float(), z.float(), compute_mode="donot_use_mm_for_euclid_dist")
    positive = same & ~torch.eye(len(z), device=z.device, dtype=torch.bool)
    dp = d[positive]
    ok = (~same) & (d > dp[:, None]) & (d < dp[:, None] + margin)
    dn = d.masked_fill(~ok, float("inf")).min(dim=1).values
    keep = torch.isfinite(dn)
    return hinge(dp[keep], dn[keep], margin)
