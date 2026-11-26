"""Launchers around the original backbone commands.

``python -m zpressor.reproduce mvsplat --mode both --dry-run`` prints the two native commands.
"""

import argparse
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
METRICS = ("cross_ms", "zpressor_ms", "encoder_ms", "total_ms", "post_encoder_ms")


def repository_root(explicit=None):
    def valid(path):
        return all((path / name / "config/main.yaml").is_file() for name in ("mvsplat", "depthsplat"))
    if explicit is not None:
        root = Path(explicit).resolve()
        if not valid(root):
            raise ValueError(f"Not a repository checkout with both backbones: {root}")
        return root
    for candidate in (REPO, Path.cwd(), *Path.cwd().parents):
        if valid(candidate):
            return candidate.resolve()
    raise ValueError("Cannot locate backbone sources; run from the checkout or use --repo-root PATH")


def parser(backbone=None, dataset=None):
    result = argparse.ArgumentParser(description=__doc__)
    if backbone is None:
        result.add_argument("backbone", choices=("mvsplat", "depthsplat"))
    else:
        result.set_defaults(backbone=backbone)
    result.add_argument("--dataset", choices=("re10k", "acid", "dl3dv"),
                        default=dataset or "re10k")
    result.add_argument("--mode", choices=("exact", "crosspressor", "both"), default="both")
    result.add_argument("--task", choices=("render", "quality", "runtime"), default="render")
    result.add_argument("--views", type=int, default=36)
    result.add_argument("--checkpoint", type=Path)
    result.add_argument("--repo-root", type=Path, help="Checkout containing mvsplat/ and depthsplat/")
    result.add_argument("--index", type=Path)
    result.add_argument("--data-root", type=Path)
    result.add_argument("--output", type=Path, help="New run directory; existing paths are refused")
    result.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    result.add_argument("--dry-run", action="store_true")
    return result


def build_commands(args):
    """Only mode and output paths differ between the two quality/render runs."""
    root = repository_root(getattr(args, "repo_root", None))
    folder = root / args.backbone
    checkpoint_name = (
        "mvsplat-re10k-zpressor-n200-256x256.ckpt" if args.backbone == "mvsplat"
        else "depthsplat-dl3dv-zpressor-n50-256x448.ckpt"
    )
    checkpoint = (args.checkpoint or folder / "pretrained" / checkpoint_name).resolve()
    count = 50 if args.dataset == "dl3dv" else 200
    index = (args.index or folder / "assets" / f"{args.dataset}_evaluation" /
             f"{args.dataset}_ctx_{args.views}v_tgt_8v_n{count}.json").resolve()
    data_root = (args.data_root or folder / "datasets" / args.dataset).resolve()
    output = (args.output or root / "reproduction" / args.backbone /
              args.dataset / f"{args.views}v_{args.task}").resolve()
    common = [
        f"+experiment={args.dataset}", "mode=test", "wandb.mode=disabled",
        "dataset/view_sampler=evaluation", f"dataset.roots={json.dumps([str(data_root)])}",
        f"dataset.view_sampler.index_path={index}",
        f"dataset.view_sampler.num_context_views={args.views}",
        "model.encoder.use_cluster=true", "model.encoder.cluster_num=6",
        "data_loader.test.num_workers=0", "data_loader.test.persistent_workers=false",
    ]
    if args.backbone == "mvsplat":
        common += [f"checkpointing.load={checkpoint}", "model.encoder.num_layers=6",
                   "model.encoder.unimatch_weights_path=null"]
    else:
        # These are the released ZPressor DepthSplat checkpoint's architecture
        # settings, not CrossPressor hyperparameters. Keep them in both modes.
        common += [
            f"checkpointing.pretrained_model={checkpoint}", "checkpointing.no_strict_load=false",
            "model.encoder.upsample_factor=8", "model.encoder.lowest_feature_resolution=8",
            "model.encoder.monodepth_vit_type=vitb", "model.encoder.gaussian_regressor_channels=32",
            "model.encoder.color_large_unet=true", "model.encoder.feature_upsampler_channels=128",
            "model.encoder.multiview_trans_nearest_n_views=3", "model.encoder.costvolume_nearest_n_views=3",
            "model.encoder.return_depth=true", "model.encoder.num_zpressor_layers=6",
        ]
        if args.dataset == "dl3dv":
            common += ["dataset.image_shape=[256,448]"]
    commands = []
    if args.task == "runtime":
        # Run five fresh paired processes,
        # 10 warmups/mode, 20 alternating cycles, unchanged CUDA boundaries.
        for process in range(1, 6):
            commands.append([
                sys.executable, "-m", "src.scripts.benchmark", *common,
                f"benchmark.process_id={process}",
                f"benchmark.output={output / ('process_' + str(process) + '.json')}",
            ])
    else:
        modes = ("exact", "crosspressor") if args.mode == "both" else (args.mode,)
        for mode in modes:
            enabled = "true" if mode == "crosspressor" else "false"
            switches = [f"crosspressor.enabled={enabled}"]
            if args.task == "quality":
                switches += [f"evaluation.mode={mode}",
                             "evaluation.scene_limit=-1",
                             f"evaluation.output={output / mode / 'quality.json'}"]
                module = "src.scripts.evaluate"
            else:
                switches += ["test.compute_scores=true", "test.save_image=true",
                             "test.save_gt_image=true", "test.save_video=false",
                             "test.stablize_camera=false", f"wandb.name={mode}",
                             f"test.output_path={output / mode}",
                             f"output_dir={output / mode / 'run'}"]
                if args.backbone == "mvsplat":
                    switches += ["test.dec_chunk_size=8", "test.save_input_images=false"]
                module = "src.main"
            commands.append([sys.executable, "-m", module, *common, *switches])
    return folder, checkpoint, index, data_root, output, commands


def print_runtime_summary(output):
    """Aggregate by the median of each process's within-mode median."""
    processes = [json.loads((output / f"process_{p}.json").read_text()) for p in range(1, 6)]
    identity = None
    for process in processes:
        current = tuple(json.dumps(process[k], sort_keys=True) for k in
                        ("scene", "context_indices", "target_indices", "checkpoint_sha256"))
        if identity is not None and current != identity:
            raise ValueError("Processes used different checkpoint/input identities")
        identity = current
        if (process["protocol"] != "paired_cuda_events" or
                process["warmups_per_mode"] != 10 or process["paired_cycles"] != 20):
            raise ValueError("Unexpected runtime protocol")
        if len(process["repeats"]) != 40:
            raise ValueError("Expected 20 paired repeats per process")
        for mode in ("exact", "crosspressor"):
            rows = [r for r in process["repeats"] if r["mode"] == mode]
            if len(rows) != 20:
                raise ValueError("Expected 20 repeats per mode")
            total = [r["total_ms"] for r in rows]
            median = statistics.median(total)
            # Report stability warnings without selecting or discarding runs.
            shift = abs(statistics.median(total[10:]) - statistics.median(total[:10])) / median
            order = abs(statistics.median(r["total_ms"] for r in rows if r["order_in_cycle"] == 1)
                        - statistics.median(r["total_ms"] for r in rows if r["order_in_cycle"] == 2)) / median
            if shift > 0.10 or order > 0.02:
                print(f"WARNING p{process['process_id']} {mode}: first/last shift={shift:.2%}, "
                      f"order effect={order:.2%}")
    print("Stage (ms)        Exact       CrossPressor    Exact/Cross")
    for key in METRICS:
        medians = {}
        for mode in ("exact", "crosspressor"):
            medians[mode] = statistics.median(
                statistics.median(r[key] for r in proc["repeats"] if r["mode"] == mode)
                for proc in processes
            )
        exact, cross = medians["exact"], medians["crosspressor"]
        print(f"{key:<17}{exact:>10.3f}{cross:>16.3f}{exact / cross:>15.3f}x")


def main(backbone=None, dataset=None):
    cli = parser(backbone, dataset)
    args = cli.parse_args()
    if args.views < 6:
        cli.error("The released checkpoints use six anchors; --views must be >= 6")
    if args.dataset == "acid" and args.backbone == "depthsplat":
        cli.error("DepthSplat supports re10k and dl3dv dataset configurations")
    if args.dataset == "dl3dv" and args.backbone == "mvsplat":
        cli.error("MVSplat supports the original re10k/acid experiment configs")
    if args.task == "runtime" and args.mode != "both":
        cli.error("Runtime measurement is paired; use --task runtime --mode both")
    folder, checkpoint, index, data_root, output, commands = build_commands(args)
    for command in commands:
        print(f"(cd {shlex.quote(str(folder))} && CUDA_VISIBLE_DEVICES={shlex.quote(args.gpu)} "
              f"{shlex.join(command)})", flush=True)
    if args.dry_run:
        return
    # Fail before launching either mode, rather than accidentally reusing old
    # partial results or mixing outputs from different checkpoints/index files.
    for path in (checkpoint, index):
        if not path.is_file():
            cli.error(f"Required file not found: {path}")
    entries = [entry for entry in json.loads(index.read_text()).values() if entry is not None]
    if not entries or any(len(entry["context"]) != args.views for entry in entries):
        cli.error("Index entries do not match --views; supply a matching --index")
    if not data_root.is_dir():
        cli.error(f"Dataset root not found: {data_root}")
    if output.exists():
        cli.error(f"Output already exists; choose a new --output: {output}")
    output.mkdir(parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(folder.parent), env.get("PYTHONPATH"))))
    for number, command in enumerate(commands, 1):
        if args.task == "runtime":
            active = subprocess.check_output([
                "nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"
            ], text=True).strip()
            if active:
                raise RuntimeError(f"Other GPU compute processes are active: {active}")
        # Separate logs/processes avoid hidden persistent model or allocator
        # state across modes. Render/quality runs are not latency measurements.
        with (output / f"command_{number}.log").open("x") as log:
            subprocess.run(command, cwd=folder, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        print(f"Completed command {number}; log: {log.name}", flush=True)
    if args.task == "runtime":
        print_runtime_summary(output)


if __name__ == "__main__":
    main()
