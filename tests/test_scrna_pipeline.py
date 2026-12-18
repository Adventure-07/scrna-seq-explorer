import tempfile
import unittest
from pathlib import Path

from scrna_cluster import compute_pca, kmeans_cluster, run_clustering, select_hvgs
from scrna_markers import rank_cluster_markers, write_reports
from scrna_qc import QcThresholds, load_count_matrix, run_qc_and_normalize

REPO_ROOT = Path(__file__).resolve().parent.parent
PBMC_CSV = REPO_ROOT / "data" / "pbmc_counts.csv"


class ScrnaPipelineTests(unittest.TestCase):
    def test_qc_filters_empty_and_high_mito_cells(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cells, genes, norm, qc = run_qc_and_normalize(
                PBMC_CSV,
                tmp / "qc.csv",
                tmp / "norm.csv",
                QcThresholds(min_genes=8, min_umis=120, max_pct_mito=15.0, min_cells_per_gene=3),
            )
            self.assertEqual(len(qc), 120)
            self.assertEqual(len(cells), 104)
            self.assertGreaterEqual(len(genes), 20)
            reasons = {r.fail_reason for r in qc if not r.passed}
            self.assertTrue(any("LOW_UMIS" in r or "LOW_GENES" in r for r in reasons))
            self.assertTrue(any("HIGH_MITO" in r for r in reasons))
            self.assertEqual(len(norm), len(cells))

    def test_hvg_excludes_mitochondrial_genes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _, genes, norm, _ = run_qc_and_normalize(
                PBMC_CSV, tmp / "qc.csv", tmp / "norm.csv", QcThresholds()
            )
            hvg_idx, _ = select_hvgs(genes, norm, n_top_hvgs=12)
            self.assertEqual(len(hvg_idx), 12)
            for idx in hvg_idx:
                self.assertFalse(genes[idx].startswith("MT-"))

    def test_pca_clustering_and_markers_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cells, genes, norm, qc = run_qc_and_normalize(
                PBMC_CSV, tmp / "qc.csv", tmp / "norm.csv", QcThresholds()
            )
            embs, _ = run_clustering(
                cells, genes, norm, tmp / "hvg.csv", tmp / "emb.csv", n_hvgs=14, n_clusters=4
            )
            self.assertEqual(len(embs), 104)
            self.assertEqual(len({e.cluster for e in embs}), 4)

            markers = rank_cluster_markers(genes, norm, embs, tmp / "markers.csv", top_per_cluster=4)
            self.assertEqual(len(markers), 4)
            top_genes = {m.gene for ms in markers.values() for m in ms}
            # Canonical PBMC markers should appear among cluster-defining top markers
            self.assertTrue({"CD3D", "NKG7", "MS4A1", "LYZ"}.issubset(top_genes))

            write_reports(qc, embs, markers, tmp / "summary.txt", tmp / "report.html")
            self.assertTrue((tmp / "summary.txt").exists())
            self.assertTrue((tmp / "report.html").exists())
            self.assertIn("<svg", (tmp / "report.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
