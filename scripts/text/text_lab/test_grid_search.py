import csv
import tempfile
import unittest
from pathlib import Path

from text_lab.grid_search import generate, random_open


class GridSearch(unittest.TestCase):
    def test_random_open_changes_parent_only_on_strict_improvement(self):
        scores = {(1, 1): 3, (1, 2): 3, (2, 1): 2, (2, 2): 1}
        # An initial tie keeps the starting point, so only one branch can win in two turns.
        self.assertEqual(random_open(scores, (1, 1), 2), (1.5, 0.5))
        self.assertEqual(random_open(scores, (1, 1)), (1.0, 1.0))
        scores[2, 1] = 4
        self.assertEqual(random_open(scores, (1, 1)), (3.0, 0.0))

    def test_six_draws_without_replacement(self):
        scores = {(1, j): 3 for j in range(8)}
        scores[1, 0], scores[1, 7] = 2, 1
        expected, hit = random_open(scores, (1, 0))
        self.assertAlmostEqual(expected, 8 / 7)
        self.assertAlmostEqual(hit, 6 / 7)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        configs = [dict(vocab_size=v, context=c) for v in (1, 2) for c in (1, 2)]
        self.rows = [dict(seed=42, status="ok", config=config, val_bpb=bpb)
                     for config, bpb in zip(configs, [4, 3, 3, 1])]
        history = dict(baseline=dict(self.rows[0], round=0),
                       fixed=[dict(self.rows[1], round=1, kept=True),
                              dict(self.rows[3], round=2, kept=False, val_bpb=3.5)],
                       adaptive=[dict(self.rows[1], round=1, kept=False, val_bpb=4.5)])
        for arm in ("fixed", "adaptive"):
            history[arm].extend(dict(round=n, status="invalid", kept=False)
                                for n in range(len(history[arm]) + 1, 7))
        self.plan = dict(baseline=configs[0], seeds=[42], vocabularies=[1, 2],
                         contexts=[1, 2], history={"42": history})

    def table(self):
        with (self.root / "report/search.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_no_reselection_and_same_seed_duplicates(self):
        text = generate(self.root, self.plan, self.rows).read_text(encoding="utf-8")
        fixed, adaptive = self.table()
        self.assertEqual((fixed["winner_round"], fixed["coverage"], fixed["rank"]), ("1", "3", "2"))
        self.assertEqual(float(fixed["gap_bpb"]), 2)
        self.assertEqual((adaptive["winner_round"], adaptive["rank"]), ("0", "4"))
        self.assertIn("| 42 | 3/4 | 1 | 1.5 | 4 | 1 | 2.5 |", text)

    def test_transfer_excludes_selection_seed(self):
        self.plan["seeds"].append(43)
        self.plan["history"]["43"] = self.plan["history"]["42"]
        other = [dict(r, seed=43, val_bpb=bpb) for r, bpb in zip(self.rows, (6, 3, 2, 1))]
        generate(self.root, self.plan, self.rows + other)
        with (self.root / "report/transfer.csv").open(encoding="utf-8-sig") as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 4)
        self.assertTrue(all(r["selection_seed"] != r["evaluation_seed"] for r in records))
        self.assertEqual([float(r["winner_minus_baseline_bpb"]) for r in records], [-3, 0, -1, 0])

    def test_incomplete_or_missing_history(self):
        self.plan["seeds"].append(43)
        self.plan["history"]["43"] = self.plan["history"]["42"]
        text = generate(self.root, self.plan, self.rows).read_text(encoding="utf-8")
        self.assertIn("43 未满足", text)
        self.assertEqual([r["seed"] for r in self.table()], ["42", "42"])
        self.rows[-1] = dict(self.rows[-1], status="oversize")
        generate(self.root, self.plan, self.rows)
        self.assertEqual(self.table(), [])
        self.plan["history"] = {}
        self.assertIn("缺少原搜索记录", generate(self.root, self.plan, []).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
