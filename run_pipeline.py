"""One-command CLI orchestrator for the scRNA-seq Explorer Pipeline."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from scrna_cluster import run_clustering
from scrna_markers import rank_cluster_markers, write_reports
from scrna_qc import QcThresholds, run_qc_and_normalize

DEFAULT_INPUT = Path("data/pbmc_counts.csv")
WORK_DIR = Path("work")
RESULTS_DIR = Path("results")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end scRNA-seq QC, normalization, HVG/PCA clustering, and marker gene pipeline."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Cells-by-genes count CSV")
    parser.add_argument("--min-genes", type=int, default=8, help="Minimum detected genes per cell")
    parser.add_argument("--min-umis", type=int, default=120, help="Minimum total UMIs per cell")
    parser.add_argument("--max-mito", type=float, default=15.0, help="Maximum mitochondrial %% per cell")
    parser.add_argument("--n-hvgs", type=int, default=16, help="Number of highly variable genes for PCA")
    parser.add_argument("--k", type=int, default=4, help="Number of K-Means clusters")
    parser.add_argument("--clean", action="store_true", help="Clean work/ and results/ before running")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.clean:
        for folder in (WORK_DIR, RESULTS_DIR):
            if folder.exists():
                shutil.rmtree(folder)

    qc_csv = WORK_DIR / "qc_metrics.csv"
    norm_csv = WORK_DIR / "normalized_matrix.csv"
    hvg_csv = WORK_DIR / "hvg_stats.csv"
    emb_csv = WORK_DIR / "cell_embeddings_clusters.csv"
    markers_csv = RESULTS_DIR / "cluster_markers.csv"
    summary_txt = RESULTS_DIR / "scrna_summary.txt"
    html_report = RESULTS_DIR / "scrna_report.html"

    thresholds = QcThresholds(
        min_genes=args.min_genes,
        min_umis=args.min_umis,
        max_pct_mito=args.max_mito,
    )
    cells, genes, norm_matrix, qc_records = run_qc_and_normalize(
        args.input, qc_csv, norm_csv, thresholds
    )
    embeddings, _ = run_clustering(
        cells, genes, norm_matrix, hvg_csv, emb_csv, n_hvgs=args.n_hvgs, n_clusters=args.k
    )
    markers = rank_cluster_markers(genes, norm_matrix, embeddings, markers_csv)
    write_reports(qc_records, embeddings, markers, summary_txt, html_report)

    passed = sum(1 for r in qc_records if r.passed)
    print(
        f"Completed scRNA-seq: {len(qc_records)} cells -> {passed} PASS | "
        f"{len(genes)} genes | {len(markers)} clusters"
    )
    print(f"Summary: {summary_txt} | Visual report: {html_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
