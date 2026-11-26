# DepthSplat: Connecting Gaussian Splatting and Depth

## Test

The original [test.py](./test.py) entry point accepts `--mode exact`,
`--mode crosspressor`, or `--mode both` (default). Both modes use the same
released ZPressor checkpoint and index. All checkpoint-specific architecture
flags are applied identically. Use `--help` for paths and `--dry-run` to inspect
commands without inference. The default dataset remains DL3DV.

```python
python test.py --mode both --data-root /data/dl3dv --output ../reproduction/depthsplat_render
python test.py --dataset re10k --mode both --data-root /data/re10k --output ../reproduction/depthsplat_re10k_render
```

Use `--task quality` for full floating-point quality evaluation or
`--task runtime --mode both` for five-process paired timing. The same
`crosspressor.enabled=false/true` switch also works in original
`python -m src.main ...` commands and defaults to dense ZPressor. The separate
`test_base.py` disables ZPressor entirely and is not the Exact comparison.

To generate additional test files in a standardized manner, use the original metadata generation script:

```python
python -m src.scripts.generate_evaluation_index --data_dir=datasets/dl3dv/test --num_context_views=36 --num_target_views=8 --view_selection_num=50 --type dl3dv
python -m src.scripts.generate_evaluation_index --data_dir=datasets/re10k/test --num_context_views=36 --num_target_views=8 --view_selection_num=200 --type re10k
```

## Train

Before training, you need to download the pre-trained [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [UniMatch](https://github.com/autonomousvision/unimatch) weights and set up your [wandb account](https://github.com/lhmd/depthSplat/blob/rebuttal/config/main.yaml) for logging.

```bash
wget https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth -P pretrained
wget https://s3.eu-central-1.amazonaws.com/avg-projects/unimatch/pretrained/gmflow-scale1-things-e9887eda.pth -P pretrained
```

Once your dataset and pretrained model are ready, you can use the commands in [train.sh](./train.sh) to train `DepthSplat+ZPressor`.

