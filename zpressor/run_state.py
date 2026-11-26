"""Output ownership, resume identity, and evaluation validation."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_mode(mode):
    if mode not in ("exact", "crosspressor"):
        raise ValueError(f"Unknown evaluation mode {mode!r}; use exact or crosspressor")
    return mode


def validate_evaluation(options):
    if type(options.resume) is not bool:
        raise ValueError("evaluation.resume must be a boolean")
    if type(options.scene_limit) is not int or options.scene_limit == 0 or options.scene_limit < -1:
        raise ValueError("evaluation.scene_limit must be -1 or a positive integer")


def effective_backend(module):
    return module.last_effective_routing_backend if module.kv_compression_enabled else "dense"


def require_runtime_backend(module):
    """Call after warmup, outside CUDA-event boundaries; never time a fallback."""
    actual = effective_backend(module)
    if module.kv_compression_enabled and actual != module.kv_routing_backend:
        raise RuntimeError(
            f"Requested routing backend {module.kv_routing_backend!r}, but used {actual!r}. "
            "Timing aborted; no result will be written. Install/configure the requested "
            "backend or explicitly choose a different backend for a separate run."
        )
    return actual


def run_identity(backbone, checkpoint, index, config, *, mode, task):
    # Output locations and the explicit resume switch do not affect inference.
    # Everything else is compared conservatively, including scene selection.
    if checkpoint is None or index is None:
        raise ValueError("A checkpoint path and evaluation index are required")
    config = json.loads(json.dumps(config))
    for group in ("evaluation", "benchmark"):
        for field in ("output", "resume"):
            config.get(group, {}).pop(field, None)
    return {"backbone": backbone, "mode": mode, "task": task,
            "checkpoint_sha256": file_sha256(checkpoint),
            "index_sha256": file_sha256(index), "config": config}


def write_json_exclusive(path, value):
    """Publish a complete JSON file atomically without replacing any file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        # Unlike replace/rename, link fails atomically if the destination exists.
        os.link(handle.name, path)


class RunOutput:
    """Own one output via an exclusive lock; resume only a matching manifest.

    Locks left by a killed process are intentionally not removed automatically.
    Confirm that no writer is active before manually moving a stale lock aside.
    Completed results are never resumed or overwritten.
    """

    def __init__(self, output, identity, *, resume=False):
        self.output = Path(output)
        self.partial = self.output.with_name(self.output.name + ".partial.jsonl")
        self.manifest = self.output.with_name(self.output.name + ".manifest.json")
        self.lock = self.output.with_name(self.output.name + ".lock")
        self.identity = identity
        self.resume = resume
        self._owned = False

    def __enter__(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.lock.open("x") as handle:
                self._owned = True
                json.dump({"pid": os.getpid()}, handle)
            if os.path.lexists(self.output):
                raise FileExistsError(f"Result already exists; use a new output: {self.output}")
            expected = {"schema": 1, "identity": self.identity}
            if self.resume:
                if not self.manifest.is_file():
                    raise ValueError("Cannot resume without a matching run manifest")
                if json.loads(self.manifest.read_text()) != expected:
                    raise ValueError("Resume identity mismatch (checkpoint/index/mode/config)")
            else:
                if os.path.lexists(self.partial) or os.path.lexists(self.manifest):
                    raise FileExistsError("Partial output/manifest exists; choose a new output or explicit resume")
                write_json_exclusive(self.manifest, expected)
            return self
        except BaseException:
            self._release()
            raise

    def write(self, payload):
        if not self._owned:
            raise RuntimeError("Output must be reserved before writing")
        write_json_exclusive(self.output, payload)

    def _release(self):
        if self._owned:
            self.lock.unlink()
            self._owned = False

    def __exit__(self, *exception):
        self._release()


def read_partial(path, *, resume=False):
    """Fail on legacy/duplicate/truncated rows instead of silently reusing them."""
    path = Path(path)
    if not path.exists():
        return []
    if not resume:
        raise FileExistsError("Existing partial scores require an identity-checked explicit resume")
    records, scenes, targets = [], set(), set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            record = json.loads(line)
            scene = record["scene_row"]["scene"]
            rows = record["target_rows"]
            if scene in scenes or not rows:
                raise ValueError("Duplicate scene or empty target rows")
            scenes.add(scene)
            for row in rows:
                key = (row["scene"], row["target_index"])
                if row["scene"] != scene or key in targets:
                    raise ValueError("Mismatched or duplicate target")
                targets.add(key)
            records.append(record)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid partial score row {number} in {path}") from exc
    return records
