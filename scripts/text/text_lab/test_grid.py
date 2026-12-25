"""No GPU or network required. Synthetic first-search traces mimic the native protocol."""
import itertools
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from lab.protocol import (BYTE_LIMIT, PROFILES, REVISION, ROUNDS, SEEDS, allowed,
                          baseline, digest, identity, read, source_hashes, write)
from text_lab import grid, grid_plan as gp


def metrics():
    return dict(steps=730, tokens=23_920_640, training_seconds=129, elapsed_seconds=135,
                model_bytes=100, code_bytes=50, artifact_bytes=150, status="ok",
                parameters=100, val_bpb=1.5, model_sha256=digest(b"weights"))


def fixture(folder):
    data = folder / "data/research-team"
    data.mkdir(parents=True)
    names = ["bpe.json", "dev.txt", *(f"train-{v}.npy" for v in PROFILES["team"]["vocabularies"])]
    for name in names:
        (data / name).write_bytes(b"test")
    manifest = dict(profile="team", files={name: digest(b"test") for name in names + ["confirm.txt"]})
    # Deliberately do not create confirm.txt or any winner/confirmation file.
    write(data / "manifest.json", manifest)
    source = folder / "runs/text-team"
    source.mkdir(parents=True)
    hashes = source_hashes()
    write(source / "plan.json", dict(seeds=list(SEEDS), sources=hashes, data_id=identity(manifest),
                                    agent="test", model="fixture", profile="team"))
    cfg = baseline("team")
    for seed in SEEDS:
        run = source / f"seed-{seed}"
        run.mkdir()
        spec = dict(seed=seed, profile="team", environment={}, data=manifest, agent="test", model="fixture",
                    track="text", fixed=PROFILES["team"], allowed=allowed("text", "team"), baseline=cfg,
                    byte_limit=BYTE_LIMIT, rounds=ROUNDS, upstream=REVISION, sources=hashes)
        base = dict(metrics(), round=0, spec_id=identity(spec), config=cfg)
        write(run / "spec.json", spec)
        write(run / "baseline.json", base)
        for arm in ("fixed", "adaptive"):
            (run / arm).mkdir()
            prev = identity(base)
            for r, (attr, lvl) in enumerate([("context", 256), ("context", 512), ("context", 2048),
                                             ("vocab_size", 2048), ("vocab_size", 3072), ("vocab_size", 4096)], 1):
                row = dict(metrics(), round=r, previous=prev, arm=arm, kept=False, parent_round=0,
                           config=cfg | {attr: lvl})
                prev = row["checksum"] = identity(row)
                write(run / arm / f"trial-{r:02}.json", row)
    return source


class GridTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = fixture(self.root)
        self.out = self.root / "runs/text-grid"
        (self.out / "cells").mkdir(parents=True)
        self.enterContext(patch.object(gp, "ROOT", self.root))
        self.enterContext(patch.object(grid.queue, "log"))
        self.plan = gp.make_plan(self.source, "team")
        self.addCleanup(grid.queue.STOP.clear)

    def test_full_design_and_nonoverlap_priority(self):
        jobs = self.plan["jobs"]
        expected = list(itertools.product(SEEDS, self.plan["vocabularies"], self.plan["contexts"]))
        self.assertEqual(sorted(map(tuple, jobs)), expected)
        self.assertEqual(jobs[:3], [[s, 8192, 1024] for s in SEEDS])
        self.assertEqual(self.plan, gp.make_plan(self.source, "team"))
        visited = {(r["config"]["vocab_size"], r["config"]["context"])
                   for r in self.plan["history"]["42"]["fixed"]}
        self.assertTrue(all((v, c) not in visited for s, v, c in jobs[3:42]))
        self.assertTrue(all((v, c) in visited for s, v, c in jobs[42:]))
        self.assertEqual(len(grid.pending(self.out, self.plan)), 60)
        self.assertTrue(all(gp.config_for(job, "team") | {"vocab_size": 8192, "context": 1024}
                            == baseline("team") for job in jobs))

    def test_reject_changed_inputs(self):
        data = self.root / "data/research-team/dev.txt"
        data.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Data changed"):
            gp.make_plan(self.source, "team")
        data.write_bytes(b"test")
        path = self.source / "seed-44/adaptive/trial-03.json"
        write(path, dict(read(path), kept=True))
        with self.assertRaisesRegex(ValueError, "Inconsistent trial"):
            gp.make_plan(self.source, "team")
        write(self.out / "plan.json", self.plan)
        with self.assertRaisesRegex(ValueError, "Grid plan changed"):
            with patch.object(grid, "make_plan", return_value=dict(self.plan, data_id="other")):
                grid.preflight(self.out, self.source, "team")

    def test_recovery_requires_matching_weights_and_records(self):
        write(self.out / "plan.json", self.plan)
        stem = self.out / "cells/s42-v8192-c1024"
        stem.with_suffix(".part").write_bytes(b"partial")
        self.assertIn(0, grid.pending(self.out, self.plan))

        def measured(cfg, spec, data, path):
            path.write_bytes(b"weights")
            return metrics()

        with patch.object(grid, "environment", return_value={}), patch.object(grid, "measured", measured):
            grid.train_one(self.out, 0, "2", identity(self.plan))
            with self.assertRaisesRegex(ValueError, "already completed"):
                grid.train_one(self.out, 0, "2", identity(self.plan))
        self.assertEqual(len(grid.pending(self.out, self.plan)), 59)
        self.assertEqual(len(gp.completed(self.out, self.plan, True)), 1)
        stem.with_suffix(".ptz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Changed grid weights"):
            gp.completed(self.out, self.plan, True)
        row = read(stem.with_suffix(".json"))
        write(stem.with_suffix(".json"), dict(row, val_bpb=1.1))
        with self.assertRaisesRegex(ValueError, "Changed grid result"):
            gp.completed(self.out, self.plan)

    def test_dual_gpu_dynamic_assignment(self):
        plan = dict(self.plan, jobs=self.plan["jobs"][:6])
        with (patch.object(grid.subprocess, "Popen") as launch, patch.object(grid.queue.STOP, "wait"),
              patch.object(grid, "checked_row", return_value=metrics())):
            launch.return_value.poll.return_value = 0
            launch.return_value.returncode = 0
            grid.schedule(self.out, plan, {"2": "GPU-a", "3": "GPU-b"}, {}, time.monotonic() + 20)
            calls = launch.call_args_list
            self.assertEqual([c.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for c in calls], ["GPU-a", "GPU-b"] * 3)
            self.assertEqual([int(c.args[0][-3]) for c in calls], list(range(6)))
            self.assertEqual(read(self.out / "state.json")["active"], {})

    def test_deadline_terminates_only_own_children(self):
        with (patch.object(grid.subprocess, "Popen") as launch, patch.object(grid.queue, "terminate") as stop,
              patch.object(grid.queue.STOP, "wait", side_effect=lambda _: grid.queue.STOP.set())):
            grid.queue.STOP.clear()
            with self.assertRaises(InterruptedError):
                grid.schedule(self.out, self.plan, {"2": "GPU-a", "3": "GPU-b"}, {}, time.monotonic() + 20)
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(stop.call_count, 2)
            self.assertEqual(gp.completed(self.out, self.plan), [])
