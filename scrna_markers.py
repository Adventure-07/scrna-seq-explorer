"""Stage 3: Cluster marker-gene differential ranking and interactive HTML/SVG report."""

from __future__ import annotations

import csv
import html
import math
from dataclasses import dataclass
from pathlib import Path

from scrna_cluster import CellEmbedding
from scrna_qc import CellQcRecord


@dataclass(frozen=True)
class MarkerGene:
    """Differential expression statistics for one gene in a cluster vs. rest."""

    cluster: int
    gene: str
    mean_in: float
    mean_out: float
    log2fc: float
    pct_in: float
    pct_out: float
    welch_t: float
    p_value_approx: float


def _norm_cdf_two_sided(z: float) -> float:
    """Two-sided normal survival probability approximation for Welch's t-statistic."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def rank_cluster_markers(
    genes: list[str],
    norm_matrix: list[list[float]],
    embeddings: list[CellEmbedding],
    markers_csv: Path,
    top_per_cluster: int = 5,
) -> dict[int, list[MarkerGene]]:
    """Compute one-vs-rest Welch t-test and log2FC per gene for every cluster."""
    clusters = sorted({e.cluster for e in embeddings})
    results_by_cluster: dict[int, list[MarkerGene]] = {}
    all_rows: list[MarkerGene] = []

    for cl in clusters:
        in_idx = [i for i, e in enumerate(embeddings) if e.cluster == cl]
        out_idx = [i for i, e in enumerate(embeddings) if e.cluster != cl]
        if not in_idx or not out_idx:
            continue

        scored: list[MarkerGene] = []
        for g_idx, gene in enumerate(genes):
            if gene.upper().startswith("MT-"):
                continue
            vals_in = [norm_matrix[i][g_idx] for i in in_idx]
            vals_out = [norm_matrix[i][g_idx] for i in out_idx]

            m_in = sum(vals_in) / len(vals_in)
            m_out = sum(vals_out) / len(vals_out)
            v_in = sum((x - m_in) ** 2 for x in vals_in) / max(1, len(vals_in) - 1)
            v_out = sum((x - m_out) ** 2 for x in vals_out) / max(1, len(vals_out) - 1)

            se = math.sqrt(v_in / len(vals_in) + v_out / len(vals_out))
            t_stat = (m_in - m_out) / se if se > 1e-9 else 0.0
            p_val = _norm_cdf_two_sided(t_stat)

            pct_in = sum(1 for x in vals_in if x > 0.0) / len(vals_in) * 100.0
            pct_out = sum(1 for x in vals_out if x > 0.0) / len(vals_out) * 100.0
            # Approximate log2FC from log1p means
            log2fc = (m_in - m_out) / math.log(2.0)

            scored.append(
                MarkerGene(
                    cluster=cl,
                    gene=gene,
                    mean_in=round(m_in, 4),
                    mean_out=round(m_out, 4),
                    log2fc=round(log2fc, 3),
                    pct_in=round(pct_in, 1),
                    pct_out=round(pct_out, 1),
                    welch_t=round(t_stat, 3),
                    p_value_approx=p_val,
                )
            )

        scored.sort(key=lambda m: (m.welch_t, m.log2fc), reverse=True)
        top_markers = scored[:top_per_cluster]
        results_by_cluster[cl] = top_markers
        all_rows.extend(top_markers)

    markers_csv.parent.mkdir(parents=True, exist_ok=True)
    with markers_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "cluster", "gene", "mean_in", "mean_out", "log2fc",
            "pct_in", "pct_out", "welch_t", "p_value_approx",
        ])
        for m in all_rows:
            writer.writerow([
                m.cluster, m.gene, m.mean_in, m.mean_out, m.log2fc,
                m.pct_in, m.pct_out, m.welch_t, f"{m.p_value_approx:.3e}",
            ])

    return results_by_cluster


def write_reports(
    qc_records: list[CellQcRecord],
    embeddings: list[CellEmbedding],
    markers_by_cluster: dict[int, list[MarkerGene]],
    summary_txt: Path,
    html_report: Path,
) -> None:
    """Write plain-text summary and self-contained interactive SVG PCA + Marker HTML report."""
    total_cells = len(qc_records)
    passed_cells = sum(1 for r in qc_records if r.passed)
    filtered_cells = total_cells - passed_cells

    lines = [
        "SINGLE-CELL RNA-SEQ EXPLORER REPORT",
        "===================================",
        f"Total Input Cells  : {total_cells}",
        f"QC Passing Cells   : {passed_cells}",
        f"QC Filtered Cells  : {filtered_cells}",
        f"Clusters Discovered: {len(markers_by_cluster)}",
        "",
        "Cluster Breakdown & Top Marker Genes:",
    ]

    for cl, markers in sorted(markers_by_cluster.items()):
        count = sum(1 for e in embeddings if e.cluster == cl)
        top_str = ", ".join(f"{m.gene} (log2FC={m.log2fc:+.2f}, t={m.welch_t:.1f})" for m in markers[:3])
        lines.append(f"  - Cluster {cl} ({count} cells): {top_str}")

    summary_txt.parent.mkdir(parents=True, exist_ok=True)
    summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build clean standalone SVG PCA scatter plot + Marker Table
    palette = ["#ea580c", "#0d9488", "#2563eb", "#9333ea", "#ca8a04", "#e11d48"]
    xs = [e.pc1 for e in embeddings] or [0.0]
    ys = [e.pc2 for e in embeddings] or [0.0]
    min_x, max_x = min(xs) - 0.5, max(xs) + 0.5
    min_y, max_y = min(ys) - 0.5, max(ys) + 0.5
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)

    w, h, pad = 620, 380, 44
    circles = []
    for e in embeddings:
        cx = pad + ((e.pc1 - min_x) / span_x) * (w - 2 * pad)
        cy = h - pad - ((e.pc2 - min_y) / span_y) * (h - 2 * pad)
        col = palette[e.cluster % len(palette)]
        circles.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}" fill-opacity="0.85" '
            f'stroke="#ffffff" stroke-width="1.2"><title>{html.escape(e.cell_id)} | Cluster {e.cluster} '
            f'(PC1={e.pc1}, PC2={e.pc2})</title></circle>'
        )

    marker_rows = []
    for cl, markers in sorted(markers_by_cluster.items()):
        col = palette[cl % len(palette)]
        count = sum(1 for e in embeddings if e.cluster == cl)
        top_badges = " ".join(
            f"<code>{html.escape(m.gene)} ({m.log2fc:+.2f})</code>" for m in markers
        )
        marker_rows.append(
            f'<tr><td><span class="dot" style="background:{col}"></span>Cluster {cl}</td>'
            f"<td>{count}</td><td>{top_badges}</td></tr>"
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>scRNA-seq Explorer Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 980px; color: #1c1917; background: #fffaf3; padding: 0 1rem; }}
  h1 {{ margin-bottom: 0.25rem; }}
  .sub {{ color: #57534e; margin-top: 0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin: 1.5rem 0; }}
  .card {{ background: #ffffff; border: 1px solid #fed7aa; border-radius: 12px; padding: 1rem; }}
  .val {{ font-size: 1.5rem; font-weight: 700; color: #c2410c; }}
  .lbl {{ font-size: 0.8rem; color: #57534e; }}
  svg {{ width: 100%; height: auto; background: #ffffff; border: 1px solid #fed7aa; border-radius: 12px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1.25rem; background: #ffffff; border-radius: 12px; overflow: hidden; border: 1px solid #fed7aa; }}
  th, td {{ padding: 0.7rem 0.9rem; border-bottom: 1px solid #ffedd5; text-align: left; font-size: 0.88rem; }}
  th {{ background: #fff7ed; font-weight: 600; }}
  code {{ background: #fff7ed; border: 1px solid #fed7aa; padding: 2px 6px; border-radius: 6px; font-size: 0.8rem; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 999px; margin-right: 6px; }}
</style>
</head>
<body>
  <h1>scRNA-seq Explorer — QC, PCA &amp; Marker Genes</h1>
  <p class="sub">Zero-dependency Python single-cell pipeline output</p>
  <div class="kpis">
    <div class="card"><div class="val">{total_cells}</div><div class="lbl">Input Cells</div></div>
    <div class="card"><div class="val">{passed_cells}</div><div class="lbl">QC Passing Cells</div></div>
    <div class="card"><div class="val">{filtered_cells}</div><div class="lbl">QC Filtered</div></div>
    <div class="card"><div class="val">{len(markers_by_cluster)}</div><div class="lbl">Clusters</div></div>
  </div>
  <svg viewBox="0 0 {w} {h}" role="img" aria-label="PCA Cluster Scatter Plot">
    <rect x="{pad}" y="{pad}" width="{w - 2*pad}" height="{h - 2*pad}" fill="#fffdf9" stroke="#fed7aa" />
    {''.join(circles)}
    <text x="{w/2}" y="{h - 12}" text-anchor="middle" font-size="12" fill="#57534e">PC1</text>
    <text x="16" y="{h/2}" text-anchor="middle" font-size="12" fill="#57534e" transform="rotate(-90 16 {h/2})">PC2</text>
  </svg>
  <table>
    <thead><tr><th>Cluster</th><th>Cells</th><th>Top Marker Genes (log2FC)</th></tr></thead>
    <tbody>{''.join(marker_rows)}</tbody>
  </table>
</body>
</html>
"""
    html_report.parent.mkdir(parents=True, exist_ok=True)
    html_report.write_text(html_doc, encoding="utf-8")
