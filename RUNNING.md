# Running CrossPressor

Activate the ZPressor environment described in [README.md](README.md). Run the commands below from the repository root unless stated otherwise.

## Modes

- `--mode exact`: dense ZPressor.
- `--mode crosspressor`: CrossPressor.
- `--mode both`: sequential runs using identical inputs/checkpoint (default).

The shared Hydra option is `crosspressor.enabled=false/true`; it works with both backbones' original `python -m src.main` commands. Keep `model.encoder.use_cluster=true` in both modes. The separate `*_base.py` scripts disable ZPressor entirely and are not the Exact comparison.

## Render and quality

```bash
python -m zpressor.reproduce mvsplat --mode both --data-root /data/re10k --output runs/mvsplat_render
python -m zpressor.reproduce depthsplat --mode both --data-root /data/re10k --output runs/depthsplat_render
```

The default render task saves images and computes the backbone's native scores. For full-precision per-target/per-scene PSNR, SSIM, and LPIPS, use `--task quality`:

```bash
python -m zpressor.reproduce mvsplat --task quality --views 256 \
  --index mvsplat/assets/re10k_evaluation/long_context/re10k_ctx_256v.json \
  --data-root /data/re10k --output runs/mvsplat_quality
```

Replace `mvsplat` with `depthsplat` to use the same RE10K index with DepthSplat. MVSplat ACID uses `--dataset acid` and `mvsplat/assets/acid_evaluation/long_context/acid_ctx_256v.json`. DepthSplat also supports `--dataset dl3dv`.

Options shared by all launchers: `--checkpoint`, `--index`, `--views`, `--data-root`, `--output`, `--gpu`, `--repo-root`, and `--dry-run`. Relative paths supplied on the command line are resolved from the caller's working directory. The launcher refuses existing output paths. Use `--dry-run` to print complete commands without inference, CUDA initialization, or output writes.

### Output protection and interrupted quality runs

The lower-level evaluation/timing entries also refuse completed result files. They create an identity manifest and an exclusive lock next to each result. Partial scores are not reused automatically. To resume an interrupted quality run, reuse its printed `python -m src.scripts.evaluate` command with the same checkpoint, index, mode and configuration, and append `evaluation.resume=true`.  Completed runs and timing runs cannot be resumed or overwritten.

The default index is the original 36-view index. Long-context RE10K indices for 36, 64, 128, 192, and 256 views are in `mvsplat/assets/re10k_evaluation/long_context/`. Always use a matching `--views` value; scene/context/target selection is read directly from the index.

Original short entry points are also available:

```bash
# From mvsplat/
python test_re10k.py --mode both --data-root /data/re10k --output ../runs/mvsplat
python test_acid.py --mode both --data-root /data/acid --output ../runs/acid

# From depthsplat/
python test.py --mode both --data-root /data/dl3dv --output ../runs/dl3dv
python test.py --dataset re10k --mode both --data-root /data/re10k --output ../runs/depthsplat
```

## Stage timing

```bash
python -m zpressor.reproduce mvsplat --task runtime --mode both --views 256 \
  --index mvsplat/assets/re10k_evaluation/long_context/re10k_ctx_256v.json \
  --data-root /data/re10k --output runs/mvsplat_runtime
```

Timing uses 5 fresh paired processes, GPU-preloaded inputs, 10 warmups per mode, and 20 alternating paired cycles. Aggregation is the median of each process's within-mode median. Outputs include every repeat, GPU telemetry, and Cross / ZPressor / Encoder / Total / Total-minus-Encoder latency.

Cross measures attention components and excludes packing; Encoder/Total include packing. DepthSplat retains its encoder/renderer sub-stage synchronizations. Timing uses the first indexed scene, not a multi-scene average. Do not compare the native render command's convenience timings with these paired measurements.


## Checks

```bash
python -m pytest tests -v
```

These are CPU-only command/configuration and checkpoint-layout checks, not inference or runtime measurements.
