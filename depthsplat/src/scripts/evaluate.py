"""Quality evaluation for DepthSplat-ZPressor and CrossPressor."""
import json
import statistics
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.utilities import move_data_to_device

from ..config import load_typed_root_config
from ..dataset.data_module import DataModule
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import set_cfg
from ..loss import get_losses
from ..misc.step_tracker import StepTracker
from ..model.decoder import get_decoder
from ..model.encoder import get_encoder
from ..model.model_wrapper import ModelWrapper
from .crosspressor_timing import encode, render
from zpressor.run_state import (RunOutput, effective_backend, read_partial,
                               run_identity, validate_evaluation, validate_mode)


def set_mode(z,mode):
    if mode != "view_layer_staggered":
        validate_mode(mode)
    z.kv_compression_enabled=mode!="exact"


@torch.inference_mode()
def quality(model,loader,limit,partial,resume=False):
    targets=[];scenes=[];completed=set()
    backends=set()
    for item in read_partial(partial,resume=resume):
        scenes.append(item["scene_row"]);targets.extend(item["target_rows"]);completed.add(item["scene_row"]["scene"])
        backends.add(item.get("routing_backend","unknown"))
    for i,raw in enumerate(loader):
        if 0<=limit<=i:break
        if str(raw["scene"][0]) in completed:continue
        batch=model.data_shim(move_data_to_device(raw,torch.device("cuda")))
        g=encode(model,batch);pred=render(model,g,batch);gt=batch["target"]["image"]
        gt=gt.reshape(-1,*gt.shape[2:]);pred=pred.reshape(-1,*pred.shape[2:])
        ps=compute_psnr(gt,pred).cpu().tolist();ss=compute_ssim(gt,pred).cpu().tolist();lp=compute_lpips(gt,pred).cpu().tolist()
        scene=str(batch["scene"][0]);ids=batch["target"]["index"][0].cpu().tolist()
        targets += [{"scene":scene,"target_index":int(j),"psnr":float(p),"ssim":float(s),"lpips":float(l)} for j,p,s,l in zip(ids,ps,ss,lp)]
        scene_row={"scene":scene,"psnr":statistics.fmean(ps),"ssim":statistics.fmean(ss),"lpips":statistics.fmean(lp),"gaussians":int(g.means.shape[1])}
        scenes.append(scene_row)
        backend=effective_backend(model.encoder.depth_predictor.zipmatch);backends.add(backend)
        with partial.open("a") as f:f.write(json.dumps({"scene_row":scene_row,"target_rows":targets[-len(ps):],"routing_backend":backend})+"\n")
    return {"per_target":targets,"per_scene":scenes,"scene_count":len(scenes),"target_count":len(targets),
      "aggregate":{k:statistics.fmean(x[k] for x in scenes) for k in ("psnr","ssim","lpips")},
      "routing_backends":sorted(backends)}


@hydra.main(version_base=None, config_path="../../config", config_name="main")
def main(cfg_dict: DictConfig):
    validate_evaluation(cfg_dict.evaluation)
    mode = validate_mode(cfg_dict.evaluation.mode or
                         ("crosspressor" if cfg_dict.model.encoder.kv_compression_enabled else "exact"))
    cfg_dict.data_loader.test.num_workers = 0
    cfg_dict.data_loader.test.persistent_workers = False
    cfg = load_typed_root_config(cfg_dict); set_cfg(cfg_dict)
    checkpoint = Path(cfg.checkpointing.pretrained_model)
    identity = run_identity("depthsplat", checkpoint, cfg.dataset.view_sampler.index_path,
                            OmegaConf.to_container(cfg_dict, resolve=True), mode=mode, task="quality")
    with RunOutput(cfg_dict.evaluation.output, identity, resume=bool(cfg_dict.evaluation.resume)) as output:
        tracker = StepTracker(); encoder, visualizer = get_encoder(cfg.model.encoder)
        model = ModelWrapper(cfg.optimizer, cfg.test, cfg.train, encoder, visualizer,
                             get_decoder(cfg.model.decoder, cfg.dataset), get_losses(cfg.loss), tracker).cuda().eval()
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state["state_dict"], strict=True)
        z = model.encoder.depth_predictor.zipmatch; set_mode(z, mode)
        loader = DataModule(cfg.dataset, cfg.data_loader, tracker).test_dataloader()
        payload = {"backbone": "depthsplat", "mode": mode, "task": "quality",
                   "views": int(cfg_dict.dataset.view_sampler.num_context_views),
                   "index_path": str(cfg.dataset.view_sampler.index_path), "index_sha256": identity["index_sha256"],
                   "checkpoint": str(checkpoint), "checkpoint_sha256": identity["checkpoint_sha256"],
                   "strict_load": True, "kv_beta": z.kv_beta,
                   "routing_mode": z.kv_routing_mode, "routing_backend_requested": z.kv_routing_backend}
        payload["quality"] = quality(
            model, loader, int(cfg_dict.evaluation.scene_limit),
            output.partial, resume=output.resume,
        )
        backends = payload["quality"]["routing_backends"]
        payload["effective_routing_backends"] = backends
        payload["routing_backend"] = backends[0] if len(backends) == 1 else "mixed"
        output.write(payload)
        print(json.dumps({"output": str(output.output),
                          "result": payload["quality"]["aggregate"]}, indent=2))


if __name__=="__main__":main()
