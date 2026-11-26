"""Output-safety regressions; no torch, GPU, checkpoint, or inference needed."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from zpressor.run_state import (RunOutput, read_partial, require_runtime_backend,
                               run_identity, validate_evaluation, validate_mode,
                               write_json_exclusive)


class RunStateTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "results.json"
        self.identity = {"checkpoint": "A", "index": "B", "mode": "exact"}

    def record(self):
        return {"scene_row": {"scene": "scene"},
                "target_rows": [{"scene": "scene", "target_index": 1}],
                "routing_backend": "dense"}

    def test_existing_result_is_never_replaced(self):
        self.path.write_text("original")
        with self.assertRaises(FileExistsError), RunOutput(self.path, self.identity):
            self.fail("Must reject before entering")
        self.assertEqual(self.path.read_text(), "original")
        self.assertFalse(self.path.with_name("results.json.lock").exists())

    def test_default_rejects_legacy_partial(self):
        partial = self.path.with_name("results.json.partial.jsonl")
        partial.write_text(json.dumps(self.record()) + "\n")
        with self.assertRaises(FileExistsError), RunOutput(self.path, self.identity):
            pass
        with self.assertRaises(ValueError), RunOutput(self.path, self.identity, resume=True):
            pass
        with self.assertRaises(FileExistsError):
            read_partial(partial)

    def test_explicit_resume_requires_same_identity(self):
        with RunOutput(self.path, self.identity) as run:
            run.partial.write_text(json.dumps(self.record()) + "\n")
        with self.assertRaises(ValueError), RunOutput(self.path, {**self.identity, "checkpoint": "other"}, resume=True):
            pass
        with RunOutput(self.path, self.identity, resume=True) as run:
            self.assertEqual(read_partial(run.partial, resume=True), [self.record()])
            run.write({"completed": True})
        with self.assertRaises(FileExistsError), RunOutput(self.path, self.identity, resume=True):
            pass

    def test_second_writer_cannot_remove_first_lock(self):
        with RunOutput(self.path, self.identity) as first:
            with self.assertRaises(FileExistsError), RunOutput(self.path, self.identity):
                pass
            self.assertTrue(first.lock.exists())
            first.write({"first": True})
        self.assertEqual(json.loads(self.path.read_text()), {"first": True})

    def test_publish_is_exclusive_and_leaves_no_temporary_files(self):
        write_json_exclusive(self.path, {"first": True})
        with self.assertRaises(FileExistsError):
            write_json_exclusive(self.path, {"second": True})
        self.assertEqual(json.loads(self.path.read_text()), {"first": True})
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["results.json"])

    def test_partial_corruption_and_duplicates_fail_closed(self):
        path = self.root / "partial.jsonl"
        line = json.dumps(self.record())
        for content in (line + "\n" + line + "\n", "{truncated"):
            path.write_text(content)
            with self.assertRaises(ValueError):
                read_partial(path, resume=True)

    def test_identity_hashes_inputs_and_excludes_only_output_controls(self):
        cp, index = self.root / "checkpoint", self.root / "index"
        cp.write_bytes(b"weights"); index.write_text("{}")
        cfg = {"evaluation": {"output": "old", "resume": False}, "beta": 1.5}
        first = run_identity("mvsplat", cp, index, cfg, mode="exact", task="quality")
        cfg["evaluation"] = {"output": "new", "resume": True}
        self.assertEqual(first, run_identity("mvsplat", cp, index, cfg, mode="exact", task="quality"))
        cp.write_bytes(b"other weights")
        self.assertNotEqual(first, run_identity("mvsplat", cp, index, cfg, mode="exact", task="quality"))

    def test_runtime_refuses_fallback_but_allows_dense_and_explicit_reference(self):
        module = SimpleNamespace(kv_compression_enabled=False, kv_routing_backend="triton_pack",
                                 last_effective_routing_backend="reference")
        self.assertEqual(require_runtime_backend(module), "dense")
        module.kv_compression_enabled = True
        with self.assertRaises(RuntimeError):
            require_runtime_backend(module)
        module.kv_routing_backend = "reference"
        self.assertEqual(require_runtime_backend(module), "reference")

    def test_validation_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            validate_mode("excat")
        for change in ({"scene_limit": 0}, {"scene_limit": -2}, {"resume": "false"}):
            values = dict(scene_limit=-1, resume=False)
            values.update(change)
            with self.assertRaises(ValueError):
                validate_evaluation(SimpleNamespace(**values))


if __name__ == "__main__":
    unittest.main()
