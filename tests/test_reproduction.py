"""No-inference checks for launcher symmetry and the shared configuration switch."""

from pathlib import Path
import tempfile
import unittest

from zpressor.reproduce import REPO, build_commands, parser, repository_root


class ReproductionCommandsTest(unittest.TestCase):
    def test_explicit_checkout_supports_noneditable_install(self):
        args = parser().parse_args(["mvsplat", "--repo-root", str(REPO)])
        folder, *_ = build_commands(args)
        self.assertEqual(folder, REPO / "mvsplat")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                repository_root(temporary)

    def test_render_modes_differ_only_by_switch_and_output(self):
        for backbone in ("mvsplat", "depthsplat"):
            with self.subTest(backbone=backbone):
                args = parser().parse_args([backbone, "--dry-run"])
                _, _, _, _, _, commands = build_commands(args)
                self.assertEqual(len(commands), 2)
                owned = ("crosspressor.enabled=", "wandb.name=", "test.output_path=", "output_dir=")
                common = [[v for v in cmd if not v.startswith(owned)] for cmd in commands]
                self.assertEqual(common[0], common[1])
                self.assertIn("crosspressor.enabled=false", commands[0])
                self.assertIn("crosspressor.enabled=true", commands[1])
                self.assertIn("model.encoder.use_cluster=true", commands[0])

    def test_quality_uses_same_checkpoint_and_index(self):
        args = parser().parse_args(["mvsplat", "--task", "quality", "--views", "256",
                                   "--index", str(REPO / "mvsplat/assets/re10k_evaluation/"
                                                  "long_context/re10k_ctx_256v.json")])
        _, _, index, _, _, commands = build_commands(args)
        self.assertTrue(index.is_file())
        for cmd in commands:
            self.assertIn(f"dataset.view_sampler.index_path={index}", cmd)
            self.assertIn("model.encoder.num_layers=6", cmd)
            self.assertNotIn("model.encoder.num_layers=12", cmd)

    def test_runtime_is_five_fresh_paired_processes(self):
        args = parser().parse_args(["depthsplat", "--task", "runtime"])
        *_, commands = build_commands(args)
        self.assertEqual(len(commands), 5)
        for process, command in enumerate(commands, 1):
            self.assertIn("src.scripts.benchmark", command)
            self.assertIn(f"benchmark.process_id={process}", command)
            self.assertNotIn("crosspressor.enabled=true", command)

    def test_public_commands_use_neutral_names(self):
        for backbone in ("mvsplat", "depthsplat"):
            for task in ("quality", "runtime"):
                args = parser().parse_args([backbone, "--task", task])
                *_, commands = build_commands(args)
                for command in commands:
                    module = "src.scripts.evaluate" if task == "quality" else "src.scripts.benchmark"
                    self.assertEqual(command[2], module)
                    if task == "quality":
                        self.assertTrue(any(item.startswith("evaluation.output=") for item in command))
                    else:
                        self.assertTrue(any(item.startswith("benchmark.output=") for item in command))

    def test_dry_run_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "untouched"
            args = parser().parse_args(["mvsplat", "--dry-run", "--output", str(output)])
            build_commands(args)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
