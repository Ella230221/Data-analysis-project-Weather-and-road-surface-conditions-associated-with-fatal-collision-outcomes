"""Regression checks for mixing rerun outputs into the fixed report."""
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pymupdf as fitz
from PIL import Image, PngImagePlugin

from report import update_report


class ReportConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.results = self.root / "results"
        self.results.mkdir()
        manifest = json.loads(update_report.MANIFEST.read_text())
        names = set(manifest["artifact_sha256"]) | set(manifest["figure_inputs"])
        for name in names:
            shutil.copy2(update_report.ROOT / "results" / name, self.results / name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_recorded_run_is_accepted(self):
        self.assertFalse(list(self.results.glob("*.pdf")))
        update_report.validate_recorded_results(self.results)

    def test_new_timing_data_is_rejected(self):
        path = self.results / "timing_runs.csv"
        with path.open(newline="") as source:
            rows = list(csv.DictReader(source))
        rows[0]["seconds"] = str(float(rows[0]["seconds"]) + 1)
        with path.open("w", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "timing_runs.csv"):
            update_report.validate_recorded_results(self.results)

    def test_different_runtime_audit_is_rejected(self):
        path = self.results / "audit.json"
        audit = json.loads(path.read_text())
        audit["os"] = "Different runtime environment"
        path.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, "audit.json"):
            update_report.validate_recorded_results(self.results)

    def test_figure_from_another_run_is_rejected(self):
        path = self.results / "spark_timing.png"
        replacement = self.results / "replacement.png"
        with Image.open(path) as image:
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("Description", json.dumps({
                "artifact_sha256": {"timing_runs.csv": "another-run"}
            }))
            image.save(replacement, pnginfo=metadata)
        replacement.replace(path)
        with self.assertRaisesRegex(ValueError, "spark_timing.png"):
            update_report.validate_recorded_results(self.results)

    def test_report_build_works_without_vector_pdfs(self):
        source = self.root / "supplied-template.pdf"
        with fitz.open() as template:
            for _ in range(5):
                template.new_page(width=612, height=792)
            template[0].insert_text((45, 50), "Weather and Road Surface Conditions Associated")
            template[4].insert_text((315, 50), "This report uses commit c89ca66437c6", fontsize=8)
            template.save(source)
        output = self.root / "output" / "report.pdf"
        self.assertFalse(list(self.results.glob("*.pdf")))
        with patch.object(update_report, "ROOT", self.root):
            update_report.update(source, output)
        with fitz.open(output) as report:
            self.assertEqual(len(report), 5)
            for page in [1, 2, 3]:
                self.assertEqual(len(report[page].get_images()), 1)

    def test_failed_validation_preserves_existing_report(self):
        (self.results / "timing_runs.csv").unlink()
        output = self.root / "existing-report.pdf"
        before = b"Existing report must not be overwritten"
        output.write_bytes(before)
        with patch.object(update_report, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "timing_runs.csv"):
                update_report.update(self.root / "source.pdf", output)
        self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
