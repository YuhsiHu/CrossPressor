"""Shared helpers for CrossPressor evaluation scripts."""

import torch
from lightning_fabric.utilities.apply_func import apply_to_collection
from torch import Tensor

from ..model.decoder import get_decoder
from ..model.encoder import get_encoder
from ..model.model_wrapper import ModelWrapper
from ..model.types import Gaussians


def move_to_cuda(batch):
    return apply_to_collection(batch, Tensor, lambda value: value.cuda())


def load_model(cfg, checkpoint_path):
    encoder, visualizer = get_encoder(cfg.model.encoder)
    return ModelWrapper.load_from_checkpoint(
        checkpoint_path,
        optimizer_cfg=cfg.optimizer,
        test_cfg=cfg.test,
        train_cfg=cfg.train,
        encoder=encoder,
        encoder_visualizer=visualizer,
        decoder=get_decoder(cfg.model.decoder, cfg.dataset),
        losses=[],
        step_tracker=None,
        strict=True,
    ).eval().cuda()


def render(model, gaussians, target):
    gaussians = Gaussians(
        means=gaussians.means.float(),
        covariances=gaussians.covariances.float(),
        harmonics=gaussians.harmonics.float(),
        opacities=gaussians.opacities.float(),
    )
    with torch.autocast("cuda", enabled=False):
        return model.decoder(
            gaussians,
            target["extrinsics"].float(),
            target["intrinsics"].float(),
            target["near"].float(),
            target["far"].float(),
            tuple(target["image"].shape[-2:]),
            depth_mode=None,
        ).color
