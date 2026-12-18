# scRNA-seq Explorer Pipeline

A dependency-free Python 3.10+ single-cell RNA-seq analysis pipeline implementing **cell & mitochondrial QC**, **CP10K + log1p normalization**, **Highly Variable Gene (HVG) selection**, **pure-Python PCA + K-Means++ clustering**, and **one-vs-rest Welch t-test marker-gene ranking** with an interactive SVG/HTML report.

## Stages

1. **Stage 1 — QC & Normalization (`scrna_qc.py`):** Filters low-UMI empty droplets and high-mitochondrial stressed cells (`MT-` genes), removes rare genes, applies `CP10K` + `ln(1 + x)` normalization.
2. **Stage 2 — HVGs, PCA & Clustering (`scrna_cluster.py`):** Ranks genes by Fano dispersion (`variance / mean`), z-score standardizes HVGs, extracts top 3 Principal Components, and clusters cells via deterministic K-Means++.
3. **Stage 3 — Marker Genes & Report (`scrna_markers.py`):** Ranks cluster-specific markers (`CD3D`, `IL7R`, `NKG7`, `GNLY`, `MS4A1`, `CD79A`, `LYZ`, `S100A8`) and writes `results/cluster_markers.csv`, `results/scrna_summary.txt`, and `results/scrna_report.html`.

## How to Run

```bash
python run_pipeline.py --clean
```

Run unit tests:

```bash
python -m unittest discover -s tests -v
```
