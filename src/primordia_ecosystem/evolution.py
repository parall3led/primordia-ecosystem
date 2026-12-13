"""Inheritance utilities: mutation and diversity metrics.

The world applies mutation inline during reproduction (hot path). This module
provides the diversity metric used by the experiment loop for logging.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class EvolutionConfig:
    mutation_std: float = 0.08
    mutation_rate: float = 1.0  # fraction of params perturbed per birth


def mutate(gene: np.ndarray, rng: np.random.Generator, std: float, rate: float = 1.0) -> np.ndarray:
    """Return a mutated copy of `gene`. `rate` is the fraction of elements that
    receive Gaussian noise (1.0 = all)."""
    noise = rng.standard_normal(gene.shape).astype(gene.dtype) * np.float32(std)
    if rate >= 1.0:
        return gene + noise
    mask = (rng.random(gene.shape) < rate).astype(gene.dtype)
    return gene + noise * mask


def genetic_diversity(genes_live: np.ndarray, sample: int = 64, rng: np.random.Generator | None = None) -> float:
    """Approximate diversity via mean pairwise L2 distance on a random sample.

    Full pairwise is O(N^2 * D) which is fine for N<=400 and D~130 but we still
    subsample to keep the metric fast and comparable across population sizes.
    """
    n = genes_live.shape[0]
    if n < 2:
        return 0.0
    if rng is None:
        rng = np.random.default_rng(0)
    k = min(sample, n)
    idx = rng.choice(n, size=k, replace=False)
    g = genes_live[idx]
    # Mean pairwise L2 distance.
    diff = g[:, None, :] - g[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(k, k=1)
    return float(dists[iu].mean())
