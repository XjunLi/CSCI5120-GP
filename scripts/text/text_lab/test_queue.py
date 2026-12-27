"""Scheduler tests use no CUDA, network or inference service."""
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from lab.protocol import PROFILES, baseline, write
from text_lab import queue_text as q


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(q, "log"))
        q.STOP.clear()
        self.addCleanup(q.STOP.clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_exact_physical_gpu_mapping(self):
        inventory = ("0, GPU-busy, H200 NVL, 21117, 580.178.04\n"
                     "1, GPU-busy2, H200 NVL, 21117, 580.178.04\n"
                     "2, GPU-a, H200 NVL, 0, 580.178.04\n"
                     "3, GPU-b, H200 NVL, 0, 580.178.04\n")
        with (patch.object(q.subprocess, "check_output", return_value=inventory) as smi,
              patch.object(q.subprocess, "run") as run, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2,3")):
            devices = q.gpu_devices()
            self.assertEqual(devices, {"2": "GPU-a", "3": "GPU-b"})
            self.assertEqual([c.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for c in run.call_args_list],
                             ["GPU-a", "GPU-b"])
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2"):
                with self.assertRaisesRegex(ValueError, "outside"):
                    q.gpu_devices()
            smi.return_value = inventory.replace("GPU-b, H200 NVL, 0", "GPU-b, H200 NVL, 5000")
            with self.assertRaisesRegex(ValueError, "already uses"):
                q.gpu_devices()

    def test_concurrent_seed_dispatch(self):
        barrier = threading.Barrier(2)
        seen = []

        def job(root, plan, seed, gpu, uuid, end, confirm):
            seen.append((seed, gpu))
            if seed != 44:
                barrier.wait(timeout=5)

        with patch.object(q, "pair", side_effect=job):
            q.dispatch(self.root, {"seeds": [42, 43, 44]}, {"2": "a", "3": "b"}, time.monotonic()+20, False)
        self.assertEqual(sorted(s for s, _ in seen), [42, 43, 44])
        self.assertEqual({g for s, g in seen if s in (42, 43)}, {"2", "3"})
        self.assertEqual(q.order(42), ("fixed", "adaptive"))
        self.assertEqual(q.order(43), ("adaptive", "fixed"))

    def test_resume_without_a_new_proposal(self):
        run = self.root / "seed-43"
        for arm in q.ARMS:
            (run / arm).mkdir(parents=True)
        write(run / "baseline.json", dict(elapsed_seconds=10, val_bpb=3.5))
        write(run / "adaptive/pending.json", {"round": 6})
        self.assertTrue(q.has_pending(run / "adaptive", 5))
        self.assertFalse(q.has_pending(run / "adaptive", 6))
        rows = [{"status": "ok"} for _ in range(6)]

        def call(root, seed, gpu, uuid, end, action, *args):
            if action == "resume":
                (run / args[0] / "pending.json").unlink()

        with (patch.object(q, "invoke", side_effect=call) as inv,
              patch.object(q, "records_for", side_effect=[rows[:5], rows, rows, [], rows]),
              patch.object(q, "collect", return_value={})):
            q.pair(self.root, dict(profile="team", agent="a", model="m", command=["propose"]),
                   43, "3", "GPU-b", 1)
        self.assertEqual([x.args[5:] for x in inv.call_args_list[1:]],
                         [("resume", "adaptive"), ("loop", "fixed", "--", "propose")])

    def test_all_seeds_must_finish_before_freeze(self):
        plan = dict(seeds=[42, 43], model="model", profile="smoke", agent="agent")
        for seed in plan["seeds"]:
            run = self.root / f"seed-{seed}"
            run.mkdir()
            write(run / "baseline.json", {})
        outputs = [dict(plan, seed=42, dev_fixed_minus_adaptive=0.0), dict(plan, seed=43)]
        with patch.object(q, "collect", side_effect=outputs):
            with self.assertRaisesRegex(ValueError, "both arms"):
                q.freeze(self.root, plan)
        self.assertFalse(list(self.root.glob("*/winners.json")))

    def test_timeout_stops_only_child(self):
        script = self.root / "research.py"
        script.write_text("import time\ntime.sleep(60)\n")
        with patch.object(q, "ROOT", self.root):
            start = time.monotonic()
            with self.assertRaises(InterruptedError):
                q.invoke(self.root, 42, "cpu", "", start + 0.1, "init")
            self.assertLess(time.monotonic() - start, 5)

    def test_target_counts_across_all_contexts(self):
        import torch
        from lab.trainer import fit

        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.ones(()))
                self.calls = self.targets = 0
                self.shapes = set()

            def forward(self, x, y):
                self.shapes.add(tuple(y.shape))
                self.calls += 1
                self.targets += y.numel()
                return self.value.square()

        spec = PROFILES["team"]
        self.assertEqual(spec["steps"], 730)
        for length, batch in zip(spec["contexts"], (16, 8, 4, 2), strict=True):
            self.assertEqual(spec["micro_tokens"], length * batch)
            self.assertEqual(spec["batch_tokens"], length * batch * 8)
            model = Probe()
            with patch("lab.trainer.optimizer_for") as opt:
                opt.return_value.param_groups = []
                result = fit(model, dict(baseline("team"), context=length), "team",
                             torch.arange(16_384), torch.device("cpu"), 42)
            self.assertEqual(model.shapes, {(batch, length)})
            self.assertEqual(opt.return_value.step.call_count, 730)
            self.assertEqual(model.calls, 5840)
            self.assertEqual(model.targets, 23_920_640)
            self.assertEqual(result["tokens"], model.targets)


if __name__ == "__main__":
    unittest.main()
