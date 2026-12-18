"""Stage 1: Single-cell RNA-seq QC filtering and CP10K + log1p normalization."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QcThresholds:
    """Quality-control cutoffs for cells and genes."""

    min_genes: int = 8
    min_umis: int = 120
    max_umis: int = 20000
    max_pct_mito: float = 15.0
    min_cells_per_gene: int = 3
    target_sum: float = 10000.0


@dataclass(frozen=True)
class CellQcRecord:
    """Per-cell QC summary metrics."""

    cell_id: str
    total_umis: int
    n_genes: int
    mito_umis: int
    pct_mito: float
    passed: bool
    fail_reason: str


def load_count_matrix(csv_path: Path) -> tuple[list[str], list[str], list[list[int]]]:
    """Load a cells-by-genes UMI count CSV (first column = cell_id)."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        genes = [g.strip() for g in header[1:]]
        cells: list[str] = []
        matrix: list[list[int]] = []
        for row in reader:
            if not row or not row[0].strip():
                continue
            cells.append(row[0].strip())
            matrix.append([int(float(x)) for x in row[1:]])
    return cells, genes, matrix


def run_qc_and_normalize(
    input_csv: Path,
    qc_csv: Path,
    norm_csv: Path,
    thresholds: QcThresholds,
) -> tuple[list[str], list[str], list[list[float]], list[CellQcRecord]]:
    """Filter low-quality cells/genes and write CP10K log1p-normalized expression matrix."""
    cells, genes, counts = load_count_matrix(input_csv)
    mito_indices = [i for i, g in enumerate(genes) if g.upper().startswith("MT-")]

    qc_records: list[CellQcRecord] = []
    kept_indices: list[int] = []

    for row_idx, cell_id in enumerate(cells):
        row = counts[row_idx]
        total_umis = sum(row)
        n_genes = sum(1 for v in row if v > 0)
        mito_umis = sum(row[i] for i in mito_indices)
        pct_mito = (mito_umis / total_umis * 100.0) if total_umis > 0 else 100.0

        reasons: list[str] = []
        if n_genes < thresholds.min_genes:
            reasons.append("LOW_GENES")
        if total_umis < thresholds.min_umis:
            reasons.append("LOW_UMIS")
        if total_umis > thresholds.max_umis:
            reasons.append("HIGH_UMIS")
        if pct_mito > thresholds.max_pct_mito:
            reasons.append("HIGH_MITO")

        passed = len(reasons) == 0
        if passed:
            kept_indices.append(row_idx)

        qc_records.append(
            CellQcRecord(
                cell_id=cell_id,
                total_umis=total_umis,
                n_genes=n_genes,
                mito_umis=mito_umis,
                pct_mito=round(pct_mito, 2),
                passed=passed,
                fail_reason="PASS" if passed else ";".join(reasons),
            )
        )

    # Filter genes detected in fewer than min_cells_per_gene passing cells
    kept_gene_indices: list[int] = []
    for g_idx in range(len(genes)):
        detected_in = sum(1 for c_idx in kept_indices if counts[c_idx][g_idx] > 0)
        if detected_in >= thresholds.min_cells_per_gene:
            kept_gene_indices.append(g_idx)

    kept_cells = [cells[i] for i in kept_indices]
    kept_genes = [genes[i] for i in kept_gene_indices]

    # CP10K + ln(1 + x) normalization
    norm_matrix: list[list[float]] = []
    for c_idx in kept_indices:
        raw_vals = [counts[c_idx][g_idx] for g_idx in kept_gene_indices]
        lib_size = sum(raw_vals)
        scale = thresholds.target_sum / lib_size if lib_size > 0 else 0.0
        norm_matrix.append([round(math.log1p(v * scale), 6) for v in raw_vals])

    qc_csv.parent.mkdir(parents=True, exist_ok=True)
    with qc_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cell_id", "total_umis", "n_genes", "mito_umis", "pct_mito", "status", "fail_reason"])
        for rec in qc_records:
            writer.writerow([
                rec.cell_id,
                rec.total_umis,
                rec.n_genes,
                rec.mito_umis,
                f"{rec.pct_mito:.2f}",
                "PASS" if rec.passed else "FILTERED",
                rec.fail_reason,
            ])

    norm_csv.parent.mkdir(parents=True, exist_ok=True)
    with norm_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cell_id", *kept_genes])
        for cell_id, row in zip(kept_cells, norm_matrix):
            writer.writerow([cell_id, *[f"{x:.6f}" for x in row]])

    return kept_cells, kept_genes, norm_matrix, qc_records
