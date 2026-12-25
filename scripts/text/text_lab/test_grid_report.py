import csv
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

from text_lab.grid_report import analyze, generate


PLAN = dict(profile="team", seeds=[42, 43], vocabularies=[2048, 8192], contexts=[256, 1024],
            baseline=dict(vocab_size=8192, context=1024))


def row(seed, v, c, bpb):
    result = dict(seed=seed, config=dict(vocab_size=v, context=c), training_seconds=100, elapsed_seconds=105,
                  tokens=23920640, steps=730, parameters=123, artifact_bytes=455, gpu="2", model_sha256="test")
    if bpb is None:
        return dict(result, status="oversize", artifact_bytes=16000001)
    return dict(result, status="ok", val_bpb=bpb, peak_vram_mib=5000)


class GridReport(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "report"
        self.panels = [row(*coords, y) for coords, y in zip(
            product(PLAN["seeds"], PLAN["vocabularies"], PLAN["contexts"]), (1, 3, 4, 6, 3, 4, 5, 10))]

    def csv(self, name):
        with (self.out / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_balanced_seedwise_effects(self):
        trials, cells, effects = analyze(PLAN, self.panels[::-1])
        self.assertEqual(len(trials), 8)
        first = cells[2048, 256]
        self.assertEqual(first["mean_bpb"], 2)
        self.assertAlmostEqual(first["sd_bpb"], math.sqrt(2))
        self.assertEqual(first["delta_bpb"], -6)
        self.assertAlmostEqual(first["delta_sd_bpb"], math.sqrt(2))
        self.assertEqual(first["interaction_bpb"], 0.5)
        self.assertAlmostEqual(first["interaction_sd_bpb"], math.sqrt(0.5))
        self.assertEqual(cells[8192, 256]["interaction_bpb"], -0.5)
        self.assertEqual([e["delta_bpb"] for e in effects], [-3.5, 0, -2.5, 0])
        self.assertAlmostEqual(effects[0]["delta_sd_bpb"], math.sqrt(0.5))
        self.out.mkdir()
        (self.out / "search.md").write_text("standalone")
        text = generate(self.root, PLAN, self.panels).read_text(encoding="utf-8")
        self.assertIn("search.md", text)
        self.assertIn("最低平均开发 BPB 为 2.000000", text)
        self.assertEqual(len(self.csv("effects.csv")), 4)
        self.assertEqual(len(self.csv("trials.csv")), 8)
        ET.parse(self.out / "heatmap.svg")

    def test_partial_pairs_and_oversize(self):
        rows = [row(42, 2048, 256, 2), row(43, 2048, 256, 10), row(42, 8192, 1024, 5),
                row(43, 8192, 1024, None), row(43, 8192, 256, 3)]
        text = generate(self.root, PLAN, rows).read_text(encoding="utf-8")
        self.assertIn("完成 5/8", text)
        self.assertNotIn("最低平均开发", text)
        self.assertEqual(self.csv("effects.csv"), [])
        first, empty, unmatched, base = self.csv("cells.csv")
        self.assertEqual(float(first["delta_bpb"]), -3)
        self.assertEqual(first["n_pairs"], "1")
        self.assertEqual(first["delta_sd_bpb"], "")
        self.assertEqual(first["interaction_bpb"], "")
        self.assertEqual(base["n_oversize"], "1")
        self.assertEqual(empty["n_pending"], "2")
        self.assertEqual(unmatched["n_pairs"], "0")
        self.assertEqual(unmatched["delta_bpb"], "")
        self.assertEqual(self.csv("trials.csv")[-1]["val_bpb"], "")
        ET.parse(self.out / "heatmap.svg")

    def test_empty_then_equal_full_grid(self):
        plan = dict(PLAN, profile="smoke", seeds=[42, 43, 44], vocabularies=[288, 320, 352, 384, 416],
                    contexts=[16, 32, 64, 128], baseline=dict(vocab_size=416, context=64))
        self.assertIn("CPU 联调", generate(self.root, plan, []).read_text(encoding="utf-8"))
        ET.parse(self.out / "heatmap.svg")
        self.assertEqual(self.csv("trials.csv"), [])
        rows = [dict(row(s, v, c, 3), tokens=2048, steps=8) for s, v, c in
                product(plan["seeds"], plan["vocabularies"], plan["contexts"])]
        generate(self.root, plan, rows)
        self.assertEqual(len(self.csv("cells.csv")), 20)
        self.assertEqual(len(self.csv("trials.csv")), 60)
        self.assertEqual(len(self.csv("effects.csv")), 9)
        ET.parse(self.out / "heatmap.svg")

    def test_reject_duplicate_bad_values_and_unplanned_seed(self):
        for bad in [self.panels[0], dict(self.panels[0], seed=44), dict(self.panels[0], steps=100)]:
            with self.assertRaises(ValueError):
                analyze(PLAN, self.panels + [bad])
        with self.assertRaises(ValueError):
            analyze(PLAN, [row(42, 2048, 256, math.nan)])


if __name__ == "__main__":
    unittest.main()
