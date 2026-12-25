import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import native
from agents.llama import schema
from lab.harness import brief
from lab.protocol import TRACKS, baseline


def events(*rows):
    return "\n".join(json.dumps(row) for row in rows)


class ProposalAdapters(unittest.TestCase):
    def test_constrained_schema_matches_each_track(self):
        for track in TRACKS:
            spec = dict(track=track, profile="team", seed=42, agent="local", model="fixture")
            base = dict(round=0, config=baseline("team", track), val_bpb=3.0)
            first = brief(spec, base, [])
            second = brief(spec, base, [dict(round=1, kept=False, next_policy=first["policy"])])
            for state in [first, second]:
                choices = {}
                for branch in schema(state)["oneOf"]:
                    self.assertEqual("rule" in branch["required"], state["round"] == 2)
                    fields = branch["properties"]["change"]["properties"]
                    for key, values in fields.items():
                        choices[key] = values["enum"]
                self.assertEqual(choices, state["allowed_changes"])

    def test_local_routing_and_isolation(self):
        self.assertEqual(native.cli_version("opencode v2.4.1"), "2.4.1")
        self.assertEqual(native.cli_version("dsh 0.2.1-rc.3"), "0.2.1-rc.3")
        for name in native.HARNESSES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "do-not-pass"}):
                    env = native.local_environment(root)
                self.assertNotIn("ANTHROPIC_API_KEY", env)
                args = native.invocation(name, "cli", "fixture", root, env, "http://127.0.0.1:1234/v1")
                config = [p.read_text() for p in root.rglob("*") if p.is_file()]
                self.assertIn("127.0.0.1:1234", json.dumps([args, env, config]))
                self.assertNotIn("do-not-pass", json.dumps([args, env, config]))
                self.assertEqual(args[0], "cli")

    def test_extracts_only_final_answer(self):
        streams = {
            "codex": events({"type": "turn.completed"}),
            "pi": events({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop",
                          "content": [{"type": "text", "text": "chosen"}]}},
                         {"type": "agent_settled", "aborted": False}),
            "dsh": events({"type": "status", "phase": "turn_end", "reason": {"kind": "completed"}},
                          {"type": "final", "text": "chosen"}),
            "opencode": events({"type": "text", "part": {"type": "text", "messageID": "a", "text": "ignored"}},
                               {"type": "text", "part": {"type": "text", "messageID": "b", "text": "chosen"}},
                               {"type": "step_finish", "part": {"reason": "stop", "messageID": "b"}}),
            "claude": events({"type": "result", "subtype": "success", "is_error": False, "result": "chosen"}),
            "claw": events({"tool_uses": [], "tool_results": [], "iterations": 1, "message": "chosen"}),
        }
        self.assertEqual(set(streams), set(native.HARNESSES))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "last-message.txt").write_text("chosen")
            for name, stream in streams.items():
                with self.subTest(name=name):
                    self.assertEqual(native.final_fields(name, stream, root, "0.2.1-rc.3")[0], "chosen")
            with self.assertRaises(ValueError):
                native.final_fields("codex", events({"type": "item.completed", "item": {"type": "command_execution"}},
                                                   {"type": "turn.completed"}), root)
            with self.assertRaises(ValueError):
                native.final_fields("dsh", events({"type": "tool_call"}, {"type": "final", "text": "ignored"}), root)
