import csv
import unittest
from argparse import Namespace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from lab.lookup_space import TARGET, plan
from lab.protocol import ROOT, allowed, baseline, read, source_hashes, training_config
from lab.settings import CONFIG_FILES, TRAINING_TRACKS, track_name
from research import configured_run, parse_edits


class TrainingConfigs(unittest.TestCase):
    def test_builtin_configs_and_fingerprints(self):
        hashes = source_hashes()
        for file in CONFIG_FILES:
            self.assertIn(file.relative_to(ROOT).as_posix(), hashes)
        for track in TRAINING_TRACKS:
            self.assertEqual(track_name(str(ROOT / "configs" / "training" / (track + ".json"))), track)
            if track != "optimizer_grid":
                for profile in ("team", "smoke"):
                    sample = training_config(track, profile)
                    base = training_config(track, profile, {})
                    self.assertEqual(base, baseline(profile, track))
                    for k in sample:
                        if sample[k] != base[k]:
                            self.assertIn(sample[k], allowed(track, profile)[k])

    def test_published_optimizer_ids(self):
        with (ROOT / "results/optimizer_harness/design.csv").open(encoding="utf-8", newline="") as f:
            expected = list(csv.DictReader(f))
        rows = plan("team")[:TARGET]
        self.assertEqual(len(expected), len(rows))
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in expected])

    def test_published_architectures(self):
        for track, folder, key in [("blocks", "blocks-lookup", "design"),
                                   ("blocks_wide", "blocks-wide", "configs")]:
            axes = allowed(track, "team")
            configs = [training_config(track, "team", dict(zip(axes, values)))
                       for values in product(*axes.values())]
            expected = read(ROOT / "results/blocks/runs" / folder / "plan.json")[key]
            self.assertEqual(configs, expected)

    def test_invalid_change(self):
        for track, values in [("text", ["context=1024"]), ("text", ["steps=3"]),
                              ("depth_plus", ["repeats=1", "share_mlp=false"]),
                              ("blocks", ["kv_heads=true"]), ("blocks", ["value_gate=output"]),
                              ("depth", ["repeats=1", "repeats=2"])]:
            with self.assertRaises(ValueError):
                training_config(track, "smoke", parse_edits(values))

    def test_wide_cpu_and_fresh_outputs(self):
        with TemporaryDirectory() as folder:
            args = Namespace(action="train", config="blocks_wide", profile="smoke", seed=42,
                             out=Path(folder) / "trial", set=["expansion=2", "value_gate=channel"], limit=1)
            result = configured_run(args)
            self.assertEqual(read(args.out / "result.json"), result)
            self.assertEqual(result["tokens"], 2048)
            self.assertEqual(result["config"]["expansion"], 2)
            self.assertGreater(result["val_bpb"], 0)
            with self.assertRaises(FileExistsError):
                configured_run(args)
