import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lab.harness import brief, candidate, incumbent, initial_policy, update_policy
from lab.protocol import PROFILES, ROOT, ROUNDS, TRACKS, baseline, identity, read
from research import record_trial, records_for, summary

RULE = {"if_kept": "focus:matrix_lr_scale", "if_rejected": "broaden"}


def setup(track, profile="smoke"):
    spec = {"profile": profile, "track": track, "seed": 42, "model": "test", "agent": "fixture"}
    base = {"round": 0, "val_bpb": 4.0, "config": baseline(profile, track), "model_sha256": "test"}
    return spec, base


class Controls(unittest.TestCase):
    def test_all_templates_and_locked_fields(self):
        for track in TRACKS:
            for profile in ("smoke", "team"):
                with self.subTest(track=track, profile=profile):
                    spec, base = setup(track, profile)
                    state = brief(spec, base, [])
                    example = "text-smoke" if (track, profile) == ("text", "smoke") else track
                    proposal = read(ROOT / "examples" / (example + ".json"))
                    result = candidate(proposal, state)
                    diff = {k: v for k, v in result.items() if base["config"][k] != v}
                    self.assertEqual(diff, proposal["change"])
                    with self.assertRaises(ValueError):
                        candidate(dict(proposal, hypothesis="Unrelated layer edits"), state)
                    with self.assertRaises(ValueError):
                        candidate(dict(proposal, rule=RULE), state)
                    for change in ({"seed": 43}, {"seconds": 30}, {"steps": 100}, {"batch_tokens": 512},
                                   {"profile": "team"},
                                   {"val_bpb": 0}, {"eval_context": 512}, {"kv_heads": True},
                                   {"optimizer": "adamw", "matrix_lr_scale": 0.5},
                                   {"unique_layers": 6}, {"context": 4096}):
                        with self.assertRaises(ValueError):
                            candidate(dict(proposal, change=change), state)
                    for other in set(TRACKS) - {track}:
                        with self.assertRaises(ValueError):
                            candidate(read(ROOT / "examples" / (other + ".json")), state)

    def test_trial_promotion_and_rollback(self):
        records = [{"round": n, "kept": False} for n in range(1, 5)]
        records[1]["proposal"] = {"rule": RULE}
        fixed = initial_policy()
        self.assertEqual(update_policy(fixed, records[:2], "fixed"), fixed)
        trial = update_policy(fixed, records[:2], "adaptive")
        self.assertEqual((trial["route"], trial["stage"]), ("broaden", "trial"))
        self.assertEqual(update_policy(trial, records, "adaptive")["route"], "open")
        records[-1]["kept"] = True
        self.assertEqual(update_policy(trial, records, "adaptive")["decision"], "promote")
        records[1]["kept"] = True
        self.assertEqual(update_policy(fixed, records[:2], "adaptive")["route"], RULE["if_kept"])

    def test_feedback_changes_the_action_set(self):
        spec, base = setup("optimizer")
        proposal = read(ROOT / "examples" / "optimizer.json")
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("fixed", "adaptive"):
                folder = Path(tmp) / arm
                folder.mkdir()
                runs = []
                for n, value in enumerate((0.75, 1.5), 1):
                    change = dict(proposal, round=n, change={"matrix_lr_scale": value})
                    if n == 2:
                        with self.assertRaises(ValueError):
                            candidate(change, brief(spec, base, runs))
                        with self.assertRaises(ValueError):
                            candidate(dict(change, rule=RULE | {"if_kept": "focus:context"}), brief(spec, base, runs))
                        change["rule"] = RULE
                    raw = json.dumps(change)
                    with patch("research.measured", return_value={"status": "ok", "val_bpb": 4.3}):
                        runs.append(record_trial(folder, spec, None, base, runs, raw))
                choices = brief(spec, base, runs)["allowed_changes"]
                self.assertEqual("matrix_lr_scale" in choices, arm == "fixed")
                self.assertEqual(incumbent(base, runs), base)
                self.assertEqual(records_for(folder, base), runs)
                self.assertNotIn("confirm", json.dumps(brief(spec, base, runs)))
                self.assertNotIn("rule", brief(spec, base, runs)["history"][1]["proposal"])

    def test_budget_failure_and_confirmation_lock(self):
        spec, base = setup("optimizer")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for arm in ("fixed", "adaptive"):
                (run / arm).mkdir()
            with self.assertRaises(ValueError):
                summary(run, spec, None, base, True)
            folder = run / "adaptive"
            records = []
            with patch("research.measured") as measured:
                for _ in range(ROUNDS):
                    records.append(record_trial(folder, spec, None, base, records, '{"round":1,"round":2}'))
                measured.assert_not_called()
                self.assertTrue(all(r["status"] == "invalid" for r in records))
            with self.assertRaises(ValueError):
                brief(spec, base, records)
            self.assertEqual(len(records_for(folder, base)), ROUNDS)
            (folder / "trial-01.json").write_text('{"checksum":"bad"}')
            with self.assertRaises((KeyError, ValueError)):
                records_for(folder, base)

    def test_fixed_team_budget_and_schedule(self):
        import torch
        from lab.trainer import fit

        spec, base = setup("depth", "team")
        budget = brief(spec, base, [])["training_budget"]
        self.assertEqual(budget, {"steps": 730, "batch_tokens": 32768, "tokens": 23_920_640})
        for profile in PROFILES.values():
            self.assertEqual(profile["batch_tokens"] % profile["micro_tokens"], 0)
            for context in profile["contexts"]:
                self.assertEqual(profile["micro_tokens"] % context, 0)

        # Exercise every sampler call and update without running a full GPU model.
        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(()))
                self.targets = 0
                self.starts = []

            def forward(self, x, y):
                self.targets += y.numel()
                self.starts.append(x[:, 0].tolist())
                return self.weight.square()

        def run(repeats, seconds):
            model = Probe()
            group = dict(kind="muon", initial_lr=1.0, weight_decay=0.2)
            updates = []
            with patch("lab.trainer.optimizer_for") as factory, patch("lab.trainer.time") as clock:
                clock.perf_counter.side_effect = [0, seconds]
                factory.return_value.param_groups = [group]
                factory.return_value.step.side_effect = lambda: updates.append(group.copy())
                result = fit(model, dict(base["config"], repeats=repeats), "team",
                             torch.arange(16384), torch.device("cpu"), 42)
            self.assertEqual(len(updates), 730)
            self.assertEqual(len(model.starts), 730 * 8)
            self.assertEqual(model.targets, 23_920_640)
            self.assertEqual(result, dict(steps=730, tokens=model.targets, training_seconds=seconds))
            self.assertEqual(updates[365]["lr"], 1.0)
            self.assertAlmostEqual(updates[-1]["lr"], 2 / 730)
            self.assertAlmostEqual(updates[-1]["weight_decay"], 0.2 / 730)
            self.assertAlmostEqual(updates[300]["momentum"], 0.95)
            return updates, model.starts

        self.assertEqual(run(1, 10), run(3, 910))

    def test_slow_team_run_still_reaches_evaluation(self):
        import numpy as np
        import torch
        from lab.trainer import train

        metrics = dict(steps=730, tokens=23_920_640, training_seconds=910)
        with (
            patch("lab.trainer.training_device", return_value=torch.device("cpu")),
            patch("lab.trainer.np.load", return_value=np.arange(2048)),
            patch("lab.trainer.build_model"),
            patch("lab.trainer.fit", return_value=metrics),
            patch("lab.trainer.export", return_value=dict(artifact_bytes=100, model_sha256="x")),
            patch("lab.trainer.evaluate", return_value=2.0) as evaluate,
        ):
            result = train(baseline("team"), "team", Path("fake-data"), 42, Path("fake.ptz"))
        evaluate.assert_called_once()
        self.assertEqual(result["status"], "ok")

    def test_cpu_training_and_reloaded_bytes(self):
        from lab.corpus import corpus
        from lab.trainer import evaluate, train, training_device

        data, _ = corpus("smoke")
        device = training_device("smoke")
        with tempfile.TemporaryDirectory() as tmp:
            for track in TRACKS:
                with self.subTest(track=track):
                    spec, base = setup(track)
                    name = "text-smoke" if track == "text" else track
                    choice = read(ROOT / "examples" / (name + ".json"))
                    config = candidate(choice, brief(spec, base, []))
                    out = Path(tmp) / (name + ".ptz")
                    result = train(config, "smoke", data, 42, out)
                    self.assertEqual(result["status"], "ok")
                    self.assertEqual(result["steps"], 8)
                    self.assertEqual(result["tokens"], 2048)
                    self.assertGreater(result["val_bpb"], 0)
                    self.assertEqual(result["model_bytes"], out.stat().st_size)
                    self.assertAlmostEqual(result["val_bpb"], evaluate(out, result["model_sha256"], data, "dev", device))
                    with self.assertRaises(ValueError):
                        evaluate(out, identity("wrong"), data, "dev", device)

    def test_team_shapes_and_weight_sharing_on_cpu(self):
        import torch
        from lab.trainer import build_model, optimizer_for, training_device

        device = training_device("smoke")
        for change in ({}, {"unique_layers": 2, "repeats": 3},
                       {"mlp": "swiglu", "kv_heads": 1, "value_gate": "constant"},
                       {"optimizer": "adamw", "context": 256, "vocab_size": 2048}):
            with self.subTest(change=change):
                config = baseline("team") | change
                model = build_model(config, "team", device)
                layers = model.transformer.h
                self.assertEqual(len(layers), 6)
                if config["repeats"] > 1:
                    self.assertIs(layers[0], layers[4])
                    self.assertIs(model.value_embeds["1"], model.value_embeds["5"])
                optimizer = optimizer_for(model, config)
                if config["optimizer"] == "adamw":
                    self.assertTrue(all(g["kind"] == "adamw" for g in optimizer.param_groups))
                with torch.no_grad():
                    length = 1024 if config["context"] == 256 else 16
                    ids = torch.arange(length).unsqueeze(0)
                    self.assertTrue(torch.isfinite(model(ids, ids)))
