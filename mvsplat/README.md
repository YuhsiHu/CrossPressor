# MVSplat: Efficient 3D Gaussian Splatting from Sparse Multi-View Images

## Test

Use the original entry scripts with `--mode exact`, `--mode crosspressor`, or
`--mode both` (default). Both modes use the released 6-layer ZPressor checkpoint,
the same context/target index, and separate output directories. Use `--help` to
set checkpoint/data/index paths and `--dry-run` to inspect without inference.

```python
python test_re10k.py --mode both --data-root /data/re10k --output ../reproduction/mvsplat_render
python test_acid.py --mode both --data-root /data/acid --output ../reproduction/mvsplat_acid_render
```

For full floating-point quality evaluation use `--task quality`; for paired
five-process paired timing use `--task runtime --mode both`. See
[the running guide](../RUNNING.md) for long-context indices.

Direct `python -m src.main ...` commands also accept the shared
`crosspressor.enabled=false/true` switch; the default is dense ZPressor.
The separate `test_re10k_base.py`/`test_acid_base.py` scripts use a backbone-only
checkpoint with `use_cluster=false`; they are **not** the Exact comparison.

You can use the original scripts in the `DepthSplat` folder to generate more test files:

```python
cd ../depthsplat
python -m src.scripts.generate_evaluation_index --data_dir=datasets/re10k/test --num_context_views=36 --num_target_views=8 --view_selection_num=200 --type re10k
python -m src.scripts.generate_evaluation_index --data_dir=datasets/acid/test --num_context_views=36 --num_target_views=8 --view_selection_num=50 --type acid
```

## Train

```bash
# download the backbone pretrained weight from unimatch and save to 'checkpoints/'
wget 'https://s3.eu-central-1.amazonaws.com/avg-projects/unimatch/pretrained/gmdepth-scale1-resumeflowthings-scannet-5d9d7964.pth' -P checkpoints
# train on re10k
python -m src.main +experiment=re10k data_loader.train.batch_size=1 dataset.view_sampler.num_context_views=12 dataset.view_sampler.num_target_views=8 model.encoder.cluster_num=6 model.encoder.use_cluster=true
```
