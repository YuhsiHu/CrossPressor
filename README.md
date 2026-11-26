# CrossPressor

<div align="center">
    <a href="https://yuhsihu.github.io" target='_blank'>Yuxi Hu</a>, 
    <a href="https://scholar.google.com/citations?user=eQus3RgAAAAJ" target='_blank'>Wenhao Dong</a>, 
    <a href="https://halajun.github.io/" target='_blank'>Jun Zhang</a>, 
    <a href="https://scholar.google.com/citations?user=M0boL5kAAAAJ&hl=en" target='_blank'>Friedrich Fraundorfer</a>*
</div>

<br />

<div align="center">

![Publication](https://img.shields.io/badge/2027-WACV-F5822E)
[![Project Page](https://img.shields.io/badge/Project-Page-4c8eda?logo=githubpages&logoColor=white)](https://yuhsihu.github.io/CrossPressor/)
![Pytorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)

</div>

<td><img src="assets/crosspressor.gif" width="960"/></td>

## 📌 Introduction
This repository contains the official implementation of our WACV 2027 paper: CrossPressor: Scalable Cross-View Fusion for Feed-Forward 3D Gaussian Splatting.


This is a training-free cross-view compression strategy for MVSplat-ZPressor and DepthSplat-ZPressor, so both backbones use the same original checkpoint. The original `python -m src.main` entry points remain available:

```bash
crosspressor.enabled=false  # Exact, default ZPressor
crosspressor.enabled=true   # CrossPressor
```

Keep `model.encoder.use_cluster=true` in both modes.

## 🔧 Setup
### Requirements
Use the ZPressor environment:

```bash
conda create -n zpressor python=3.10
conda activate zpressor
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e ./zpressor
```

### Checkpoints and Datasets

Download the released [ZPressor checkpoints](https://huggingface.co/lhmd/ZPressor):

- MVSplat: `mvsplat/pretrained/mvsplat-re10k-zpressor-n200-256x256.ckpt`
- DepthSplat: `depthsplat/pretrained/depthsplat-dl3dv-zpressor-n50-256x448.ckpt`

Prepare the dataset in the backbone's chunked `.torch` format, including `train/index.json` and `test/index.json`. Preprocessed [RE10K](https://huggingface.co/datasets/lhmd/re10k_torch) and [ACID](https://huggingface.co/datasets/lhmd/acid_torch) are available. Dataset roots and checkpoint paths can be overridden.

## 📊 Run

From the repository root:

```bash
# Render and score both modes.
python -m zpressor.reproduce mvsplat --mode both --data-root /data/re10k --output runs/mvsplat
python -m zpressor.reproduce depthsplat --mode both --data-root /data/re10k --output runs/depthsplat
```

Use `--mode exact` or `--mode crosspressor` for a single mode. Use `--task quality` for full-precision metrics or `--task runtime` for paired stage timing.

See [RUNNING.md](RUNNING.md) for long-context inputs and timing details. Backbone-specific commands are in [MVSplat](mvsplat/README.md) and [DepthSplat](depthsplat/README.md).

### Key Components

- `zpressor/crosspressor.py`: shared checkpoint-compatible model
- `zpressor/compression/`: routing and evidence packing
- `zpressor/reproduce.py`: command-line launcher
- `{mvsplat,depthsplat}/src/scripts/evaluate.py`: quality evaluation
- `{mvsplat,depthsplat}/src/scripts/benchmark.py`: paired CUDA-event timing

## 📜 Citation
If you find this work useful, please consider citing us:
```bibtex
@inproceedings{hu2027cross,
  title     = {CrossPressor: Scalable Cross-View Fusion for Feed-Forward 3D Gaussian Splatting},
  author    = {Hu, Yuxi and Dong, Wenhao and Zhang, Jun and Fraundorfer, Friedrich},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## ❤️ Acknowledgements
This repository builds on the excellent works of [MVSplat](https://github.com/donydchen/mvsplat), [DepthSplat](https://github.com/cvg/depthsplat) and [ZPressor](https://github.com/ziplab/ZPressor). We sincerely thank the authors for their contributions to the community.