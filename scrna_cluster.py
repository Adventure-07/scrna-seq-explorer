"""Stage 2: Highly Variable Gene (HVG) selection, pure-Python PCA, and K-Means++ clustering."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HvgStat:
    """Expression mean, variance, and dispersion metrics per gene."""

    gene: str
    mean: float
    variance: float
    dispersion: float
    is_hvg: bool


@dataclass(frozen=True)
class CellEmbedding:
    """Cell coordinates in PCA space and assigned cluster ID."""

    cell_id: str
    pc1: float
    pc2: float
    pc3: float
    cluster: int


def select_hvgs(
    genes: list[str],
    norm_matrix: list[list[float]],
    n_top_hvgs: int = 16,
) -> tuple[list[int], list[HvgStat]]:
    """Rank genes by Fano dispersion (variance / mean) excluding mitochondrial transcripts."""
    n_cells = len(norm_matrix)
    if n_cells < 2:
        raise ValueError("Need at least 2 passing cells for HVG selection")

    raw_stats: list[tuple[int, str, float, float, float]] = []
    for g_idx, gene in enumerate(genes):
        vals = [row[g_idx] for row in norm_matrix]
        mean = sum(vals) / n_cells
        var = sum((v - mean) ** 2 for v in vals) / (n_cells - 1)
        disp = var / max(mean, 1e-6)
        raw_stats.append((g_idx, gene, mean, var, disp))

    eligible = [s for s in raw_stats if not s[1].upper().startswith("MT-")]
    ranked = sorted(eligible, key=lambda s: s[4], reverse=True)
    selected_set = {s[0] for s in ranked[:n_top_hvgs]}
    selected_indices = [s[0] for s in raw_stats if s[0] in selected_set]

    hvg_stats = [
        HvgStat(
            gene=g,
            mean=round(m, 4),
            variance=round(v, 4),
            dispersion=round(d, 4),
            is_hvg=(idx in selected_set),
        )
        for idx, g, m, v, d in sorted(raw_stats, key=lambda s: s[4], reverse=True)
    ]
    return selected_indices, hvg_stats


def _top_k_eigenvectors(cov: list[list[float]], k: int, iters: int = 80) -> list[list[float]]:
    """Extract top-k eigenvectors from a symmetric covariance matrix via power iteration + deflation."""
    dim = len(cov)
    mat = [row[:] for row in cov]
    eigenvectors: list[list[float]] = []

    for comp in range(min(k, dim)):
        vec = [math.sin((i + 1) * (comp + 1.7)) + 0.5 for i in range(dim)]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        vec = [x / norm for x in vec]

        for _ in range(iters):
            nxt = [sum(mat[i][j] * vec[j] for j in range(dim)) for i in range(dim)]
            # Re-orthogonalize against previous components
            for prev in eigenvectors:
                proj = sum(nxt[i] * prev[i] for i in range(dim))
                nxt = [nxt[i] - proj * prev[i] for i in range(dim)]
            nxt_norm = math.sqrt(sum(x * x for x in nxt))
            if nxt_norm < 1e-12:
                break
            vec = [x / nxt_norm for x in nxt]

        eigenvectors.append(vec)
        # Deflate matrix: M = M - lambda * v * v^T
        mv = [sum(mat[i][j] * vec[j] for j in range(dim)) for i in range(dim)]
        lam = sum(vec[i] * mv[i] for i in range(dim))
        for i in range(dim):
            for j in range(dim):
                mat[i][j] -= lam * vec[i] * vec[j]

    return eigenvectors


def compute_pca(
    norm_matrix: list[list[float]],
    hvg_indices: list[int],
    n_components: int = 3,
) -> list[list[float]]:
    """Z-score standardize selected HVGs and project cells onto top principal components."""
    n_cells = len(norm_matrix)
    n_feats = len(hvg_indices)
    if n_feats == 0:
        raise ValueError("No HVGs selected for PCA")

    z_rows: list[list[float]] = [[] for _ in range(n_cells)]
    for g_idx in hvg_indices:
        col = [norm_matrix[c][g_idx] for c in range(n_cells)]
        mean = sum(col) / n_cells
        std = math.sqrt(sum((x - mean) ** 2 for x in col) / max(1, n_cells - 1)) or 1.0
        for c in range(n_cells):
            z_rows[c].append((col[c] - mean) / std)

    # Feature covariance matrix (n_feats x n_feats)
    cov = [[0.0] * n_feats for _ in range(n_feats)]
    denom = max(1, n_cells - 1)
    for r in z_rows:
        for i in range(n_feats):
            ri = r[i]
            for j in range(i, n_feats):
                cov[i][j] += ri * r[j]
    for i in range(n_feats):
        for j in range(i, n_feats):
            cov[i][j] /= denom
            cov[j][i] = cov[i][j]

    pcs = _top_k_eigenvectors(cov, n_components)
    coords: list[list[float]] = []
    for r in z_rows:
        proj = [sum(r[j] * pc[j] for j in range(n_feats)) for pc in pcs]
        while len(proj) < n_components:
            proj.append(0.0)
        coords.append(proj)
    return coords


def kmeans_cluster(coords: list[list[float]], k: int = 4, seed: int = 42, max_iter: int = 50) -> list[int]:
    """Deterministic K-Means++ clustering in PCA embedding space."""
    n = len(coords)
    if n == 0:
        return []
    k = max(1, min(k, n))
    dim = len(coords[0])
    rng = random.Random(seed)

    def dist2(a: list[float], b: list[float]) -> float:
        return sum((a[d] - b[d]) ** 2 for d in range(dim))

    # K-Means++ initialization
    centroids: list[list[float]] = [coords[rng.randrange(n)][:]]
    while len(centroids) < k:
        dists = [min(dist2(pt, c) for c in centroids) for pt in coords]
        total = sum(dists)
        if total == 0:
            centroids.append(coords[rng.randrange(n)][:])
            continue
        r = rng.random() * total
        acc = 0.0
        chosen = 0
        for idx, d in enumerate(dists):
            acc += d
            if acc >= r:
                chosen = idx
                break
        centroids.append(coords[chosen][:])

    labels = [0] * n
    for _ in range(max_iter):
        changed = False
        for i, pt in enumerate(coords):
            best_c = min(range(k), key=lambda c: dist2(pt, centroids[c]))
            if best_c != labels[i]:
                labels[i] = best_c
                changed = True
        if not changed:
            break
        for c in range(k):
            members = [coords[i] for i, lbl in enumerate(labels) if lbl == c]
            if members:
                centroids[c] = [
                    sum(m[d] for m in members) / len(members) for d in range(dim)
                ]

    return labels


def run_clustering(
    cells: list[str],
    genes: list[str],
    norm_matrix: list[list[float]],
    hvg_csv: Path,
    embedding_csv: Path,
    n_hvgs: int = 16,
    n_clusters: int = 4,
) -> tuple[list[CellEmbedding], list[HvgStat]]:
    """Run HVG selection, PCA projection, and K-Means++ clustering, saving CSV artifacts."""
    hvg_indices, hvg_stats = select_hvgs(genes, norm_matrix, n_top_hvgs=n_hvgs)
    coords = compute_pca(norm_matrix, hvg_indices, n_components=3)
    labels = kmeans_cluster(coords, k=n_clusters, seed=42)

    embeddings = [
        CellEmbedding(
            cell_id=cell_id,
            pc1=round(c[0], 4),
            pc2=round(c[1], 4),
            pc3=round(c[2], 4),
            cluster=lbl,
        )
        for cell_id, c, lbl in zip(cells, coords, labels)
    ]

    hvg_csv.parent.mkdir(parents=True, exist_ok=True)
    with hvg_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["gene", "mean_log1p", "variance", "dispersion", "is_hvg"])
        for s in hvg_stats:
            writer.writerow([s.gene, s.mean, s.variance, s.dispersion, s.is_hvg])

    embedding_csv.parent.mkdir(parents=True, exist_ok=True)
    with embedding_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cell_id", "PC1", "PC2", "PC3", "cluster"])
        for emb in embeddings:
            writer.writerow([emb.cell_id, emb.pc1, emb.pc2, emb.pc3, emb.cluster])

    return embeddings, hvg_stats
