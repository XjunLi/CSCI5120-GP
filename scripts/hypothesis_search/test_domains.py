import csv
import json
import math
import unittest

if __package__:
    from . import build_domains as db
else:
    import build_domains as db


def load(name):
    return json.loads((db.OUT / f"{name}.json").read_bytes())


class DomainTests(unittest.TestCase):
    def test_published_tables(self):
        for name, count, budget, n in (("optimizer", 1000, 20, 1), ("schedule", 90, 20, 3),
                                       ("text", 20, 10, 3), ("depth", 9, 4, 3)):
            with self.subTest(domain=name):
                d = load(name)
                rows = d["rows"]
                self.assertEqual((d["domain"], len(rows), d["budget"]), (name, count, budget))
                self.assertEqual(len({tuple(row["x"]) for row in rows}), count)
                self.assertEqual(d["provenance"]["revision"], db.REVISIONS[name])
                self.assertEqual(d["provenance"]["runs"], n * count)
                self.assertEqual(d["provenance"]["train_seeds"], list(db.SEEDS[:n]))
                for row in rows:
                    self.assertEqual(set(row), {"x", "y", "n"})
                    self.assertEqual(row["n"], n)
                    self.assertEqual(len(row["x"]), len(d["axes"]))
                    self.assertTrue(all(isinstance(v, str) and v for v in row["x"]))
                    self.assertTrue(math.isfinite(row["y"]) and row["y"] > 0)

    def test_optimizer_alignment(self):
        rows = load("optimizer")["rows"]
        path = db.ROOT / "results" / "optimizer_harness" / "measurements.csv"
        with path.open(encoding="utf8", newline="") as f:
            for r, row in zip(csv.DictReader(f), rows, strict=True):
                self.assertEqual(rows[int(r["index"])], row)
                self.assertEqual(row["x"], [r["optimizer"], r["matrix_lr_scale"], r["recipe"]])
                self.assertEqual(row["y"], float(r["val_bpb"]))

    def test_single_pass_control(self):
        r = dict(unique_layers="8", repeats="1", share_attention="True", share_mlp="True",
                 share_values="True", layout="stack", effective_depth="8")
        self.assertEqual(db.depth_key(r), ("separate", "separate", "separate", "stack"))
        scores = {tuple(row["x"]): row["y"] for row in load("depth")["rows"]}
        self.assertAlmostEqual(scores[db.depth_key(r)], 1.4696914383190076)
        self.assertAlmostEqual(scores["shared", "shared", "shared", "stack"], 1.4678536334304269)

    def test_seed_and_budget_checks(self):
        records = [dict(seed=s, name="foo", status="ok", dev=1.5, steps=730,
                        tokens=23_920_640, artifact_bytes=16_000_000) for s in db.SEEDS]
        def collect(rs):
            return db.collect(rs, lambda r: (r["name"],), "dev", db.SEEDS)
        self.assertEqual(len(collect(records)[("foo",)]), 3)
        with self.assertRaises(ValueError):
            collect(records[:-1])
        with self.assertRaises(ValueError):
            collect(records + records[:1])
        for change in (dict(steps=729), dict(tokens=730), dict(status="failed"), dict(dev=math.nan),
                       dict(artifact_bytes=16_000_001), dict(seed=45)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                collect([records[0] | change, *records[1:]])


if __name__ == "__main__":
    unittest.main()
