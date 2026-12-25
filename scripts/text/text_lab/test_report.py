import csv
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab.protocol import PROFILES, ROUNDS, baseline, identity, write
from research import ARMS, record_trial, summary
from text_lab.report import generate


class TextReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "report"
        self.run = self.root / "seed-42"
        for arm in ARMS:
            (self.run / arm).mkdir(parents=True)
        self.spec = dict(track="text", profile="smoke", model="test", agent="fixture", seed=42,
                         fixed=PROFILES["smoke"], rounds=ROUNDS, baseline=baseline("smoke"))
        self.base = dict(status="ok", spec_id=identity(self.spec), config=self.spec["baseline"],
                         val_bpb=4.0, round=0, steps=8, tokens=2048, training_seconds=1,
                         model_sha256="test")
        write(self.run / "spec.json", self.spec)
        write(self.run / "baseline.json", self.base)
        write(self.run / "input.json", {"mode": "loop"})

    def rows(self):
        with (self.out / "trials.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            return list(csv.DictReader(csv_file))

    def test_partial_does_not_read_early_confirmations(self):
        waiting = self.root / "seed-43"
        waiting.mkdir()
        (self.run / "confirmation.json").write_text("must not read")
        text = generate(self.root).read_text()
        self.assertIn("尚无已完成的基线", text)
        self.assertIn("仅 CPU 联调", text)
        self.assertFalse((self.out / "team.md").exists())
        self.assertEqual(len(self.rows()), 1)
        ET.parse(self.out / "seed-42.svg")

    def test_failures_and_locked_pair(self):
        for arm in ARMS:
            trials = []
            for n in range(1, ROUNDS + 1):
                proposal = dict(round=n, change={"context": 32},
                                hypothesis="context short | test", prediction="lower_bpb")
                result = dict(status="ok", steps=8, tokens=2048, training_seconds=2,
                              val_bpb=3.0, model_sha256="test")
                if n == 2:
                    proposal.update(change={"context": 16},
                                    rule=dict(if_kept="focus:context", if_rejected="broaden"))
                    result.update(status="oversize", artifact_bytes=16_000_001)
                    result.pop("val_bpb")
                if n == 3:
                    proposal.update(change={"vocab_size": 320}, hypothesis="vocab_size small test")
                    result = dict(status="failed", reason="runtime")
                # Subsequent context changes repeat the incumbent and count as invalid.
                with patch("research.measured", return_value=result):
                    trials.append(record_trial(self.run / arm, self.spec, None, self.base, trials,
                                               json.dumps(proposal), agent_seconds=1))
        text = generate(self.root).read_text()
        self.assertIn("回退", text)
        self.assertIn("short \\| test", text)
        self.assertFalse((self.out / "team.md").exists())
        rows = self.rows()
        self.assertEqual(len(rows), 13)
        self.assertEqual([r["status"] for r in rows[1:5]], ["ok", "oversize", "failed", "invalid"])
        self.assertEqual({r["best_bpb"] for r in rows[1:]}, {"3.0"})
        self.assertEqual(rows[1]["tokens_per_second"], "1024.0")
        self.assertEqual(rows[-1]["best_round"], "1")
        ET.parse(self.out / "seed-42.svg")
        winners = summary(self.run, self.spec, None, self.base, False)
        write(self.run / "winners.json", winners)
        write(self.run / "confirmation.json", dict(winner_lock=identity(winners),
              confirm_bpb=dict(fixed=3.25, adaptive=3.0, baseline=4.0), confirm_fixed_minus_adaptive=0.25))
        self.assertIn("team.md", generate(self.root).read_text())
        self.assertIn("+0.250000", (self.out / "team.md").read_text())
        write(self.run / "winners.json", {})
        with self.assertRaisesRegex(ValueError, "locked winners"):
            generate(self.root)

    def test_reject_inconsistent_budget_and_records(self):
        write(self.run / "baseline.json", {**self.base, "tokens": 12})
        with self.assertRaisesRegex(ValueError, "budget"):
            generate(self.root)
        write(self.run / "baseline.json", self.base)
        write(self.run / "fixed" / "trial-02.json", {"checksum": "bad"})
        with self.assertRaisesRegex(ValueError, "Inconsistent trial"):
            generate(self.root)


if __name__ == "__main__":
    unittest.main()
