"""Quality evaluation for MVSplat-ZPressor and CrossPressor.

Runtime measurement is handled by the paired benchmark entry point.
"""
import json
import statistics

import hydra
import torch
from einops import rearrange
from omegaconf import DictConfig, OmegaConf
from zpressor.run_state import (RunOutput, effective_backend, read_partial,
                               run_identity, validate_evaluation, validate_mode)

from ..config import load_typed_root_config
from ..dataset.data_module import DataModule
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import set_cfg
from ..misc.step_tracker import StepTracker
from ..misc.wandb_tools import update_checkpoint_path
from .crosspressor_timing import _accounting, _set_mode
from .crosspressor_runtime_helpers import (
    load_model as _load_model,
    move_to_cuda as _cuda,
    render as _render,
)


@torch.inference_mode()
def _quality(model, loader, mode, limit, partial_path, kv_beta=1.5,
             routing_mode=None, routing_backend=None, resume=False):
    z = model.encoder.backbone.zipmatch; _set_mode(z, mode)
    z.kv_beta = float(kv_beta)
    if routing_mode is not None: z.kv_routing_mode = str(routing_mode)
    if routing_backend is not None: z.kv_routing_backend = str(routing_backend)
    targets, scenes = [], []
    completed = set()
    backends = set()
    last_accounting = []
    for item in read_partial(partial_path, resume=resume):
        scenes.append(item["scene_row"]); targets.extend(item["target_rows"])
        completed.add(item["scene_row"]["scene"])
        backends.add(item.get("routing_backend", "unknown"))
        last_accounting = item.get("accounting_raw", [])
    for scene_i, raw in enumerate(loader):
        if 0 <= limit <= scene_i: break
        raw_scene=str(raw["scene"][0])
        if raw_scene in completed: continue
        batch = model.data_shim(_cuda(raw))
        g = model.encoder(batch["context"], 300000, deterministic=True)
        pred = _render(model, g, batch["target"])
        gt = batch["target"]["image"]
        gt_f = rearrange(gt, "b v c h w -> (b v) c h w")
        pr_f = rearrange(pred, "b v c h w -> (b v) c h w")
        psnr = compute_psnr(gt_f, pr_f).detach().cpu().tolist()
        ssim = compute_ssim(gt_f, pr_f).detach().cpu().tolist()
        lpips = compute_lpips(gt_f, pr_f).detach().cpu().tolist()
        scene = str(batch["scene"][0]); indices = batch["target"]["index"][0].detach().cpu().tolist()
        rows = [{"scene": scene, "target_index": int(idx), "psnr": float(p),
                 "ssim": float(s), "lpips": float(l)}
                for idx, p, s, l in zip(indices, psnr, ssim, lpips)]
        scene_row={"scene": scene, "psnr": statistics.fmean(psnr),
                       "ssim": statistics.fmean(ssim), "lpips": statistics.fmean(lpips),
                       "gaussians": int(g.means.shape[1])}
        targets.extend(rows);scenes.append(scene_row)
        backend = effective_backend(z); backends.add(backend)
        last_accounting = list(z.last_compression_accounting)
        record={"scene_row":scene_row,"target_rows":rows,"routing_backend":backend,
                "accounting_raw":last_accounting}
        with partial_path.open("a") as f:f.write(json.dumps(record)+"\n")
    result = {"per_target": targets, "per_scene": scenes,
            "aggregate": {k: statistics.fmean(x[k] for x in scenes) for k in ("psnr","ssim","lpips")},
            "scene_count": len(scenes), "target_count": len(targets),
            "accounting": _accounting(last_accounting),
            "accounting_raw": last_accounting,
            "routing_backends": sorted(backends)}
    return result


@hydra.main(version_base=None, config_path="../../config", config_name="main")
def main(cfg_dict: DictConfig):
    validate_evaluation(cfg_dict.evaluation)
    mode = validate_mode(cfg_dict.evaluation.mode or
                         ("crosspressor" if cfg_dict.model.encoder.crosspressor.enabled else "exact"))
    cfg_dict.data_loader.test.num_workers = 0
    cfg_dict.data_loader.test.persistent_workers = False
    cfg_dict.model.encoder.unimatch_weights_path = None
    cfg = load_typed_root_config(cfg_dict); set_cfg(cfg_dict)
    checkpoint = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)
    identity = run_identity("mvsplat", checkpoint, cfg.dataset.view_sampler.index_path,
                            OmegaConf.to_container(cfg_dict, resolve=True), mode=mode, task="quality")
    with RunOutput(cfg_dict.evaluation.output, identity, resume=bool(cfg_dict.evaluation.resume)) as output:
        model = _load_model(cfg, checkpoint)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        z = model.encoder.backbone.zipmatch
        kv_beta, routing_mode, routing_backend = z.kv_beta, z.kv_routing_mode, z.kv_routing_backend
        loader = DataModule(cfg.dataset, cfg.data_loader, StepTracker()).test_dataloader()
        payload = {"backbone": "mvsplat", "mode": mode, "task": "quality",
                   "views": int(cfg_dict.dataset.view_sampler.num_context_views),
                   "index_path": str(cfg_dict.dataset.view_sampler.index_path),
                   "index_sha256": identity["index_sha256"],
                   "checkpoint": str(checkpoint), "checkpoint_sha256": identity["checkpoint_sha256"],
                   "strict_load": True, "kv_beta": kv_beta, "routing_mode": routing_mode,
                   "routing_backend_requested": routing_backend,
                   "phase_increment": z.kv_phase_increment}
        payload["quality"] = _quality(
            model, loader, mode, int(cfg_dict.evaluation.scene_limit),
            output.partial, kv_beta, routing_mode, routing_backend,
            resume=output.resume,
        )
        backends = payload["quality"]["routing_backends"]
        payload["effective_routing_backends"] = backends
        payload["routing_backend"] = backends[0] if len(backends) == 1 else "mixed"
        output.write(payload)
        print(json.dumps({"output": str(output.output), "mode": mode,
                          "task": "quality", "result": payload["quality"]["aggregate"]}, indent=2))


if __name__ == "__main__": main()
