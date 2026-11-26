"""Paired CUDA-event timing for MVSplat-ZPressor and CrossPressor."""
import subprocess
import hydra, torch
from omegaconf import DictConfig, OmegaConf
from zpressor.run_state import RunOutput, require_runtime_backend, run_identity
from ..config import load_typed_root_config
from ..dataset.data_module import DataModule
from ..global_cfg import set_cfg
from ..misc.step_tracker import StepTracker
from ..misc.wandb_tools import update_checkpoint_path
from .crosspressor_timing import _elapsed, _set_mode
from .crosspressor_runtime_helpers import (
    load_model as _load_model,
    move_to_cuda as _cuda,
    render as _render,
)

def gpu_state(stage):
    query="timestamp,name,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total"
    try:
        value=subprocess.check_output(["nvidia-smi",f"--query-gpu={query}","--format=csv,noheader,nounits"],text=True,timeout=5).strip().split(",")
        state=dict(zip(query.split(","),[x.strip() for x in value]))
        state["compute_processes"]=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader,nounits"],text=True,timeout=5).strip()
    except Exception as exc: state={"error":repr(exc)}
    return {"stage":stage,**state}

@torch.inference_mode()
def run_once(model,batch,mode,record,cycle=0,order=0):
    # Timing boundaries: encoder+render in Total; Cross sums attention component
    # events and excludes prepacking. Keep synchronization/event order unchanged.
    z=model.encoder.backbone.zipmatch;_set_mode(z,mode);z.kv_beta=1.5
    z.kv_routing_mode="view_layer_staggered";z.kv_routing_backend="triton_pack"
    torch.cuda.synchronize();start=torch.cuda.Event(True);enc_end=torch.cuda.Event(True);end=torch.cuda.Event(True)
    start.record();g=model.encoder(batch["context"],300000,deterministic=True);enc_end.record();_render(model,g,batch["target"]);end.record();torch.cuda.synchronize()
    if not record:return None
    events=[e for layers in z.cross_attn_layers for a in layers for e in a.component_events]
    cross=sum(_elapsed(events,k) for k in ("q_proj","kv_proj","sdpa","out_proj","residual_ffn"))
    enc=start.elapsed_time(enc_end);total=start.elapsed_time(end)
    return {"cycle_id":cycle,"mode":"exact" if mode=="exact" else "crosspressor","order_in_cycle":order,
      "cross_ms":cross,"zpressor_ms":z.last_zpressor_event[0].elapsed_time(z.last_zpressor_event[1]),
      "encoder_ms":enc,"total_ms":total,"post_encoder_ms":total-enc,"gaussians":int(g.means.shape[1])}

@hydra.main(version_base=None,config_path="../../config",config_name="main")
def main(c:DictConfig):
    pid=c.benchmark.process_id
    if type(pid) is not int or not 1 <= pid <= 5:
        raise ValueError("benchmark.process_id must be an integer from 1 to 5")
    c.data_loader.test.num_workers=0;c.data_loader.test.persistent_workers=False;c.model.encoder.unimatch_weights_path=None
    cfg=load_typed_root_config(c);set_cfg(c);cp=update_checkpoint_path(cfg.checkpointing.load,cfg.wandb)
    identity=run_identity("mvsplat",cp,cfg.dataset.view_sampler.index_path,
                          OmegaConf.to_container(c,resolve=True),mode="paired",task="runtime")
    with RunOutput(c.benchmark.output,identity) as output:
        model=_load_model(cfg,cp)
        for p in model.parameters():p.requires_grad_(False)
        raw=next(iter(DataModule(cfg.dataset,cfg.data_loader,StepTracker()).test_dataloader()))

        batch=model.data_shim(_cuda(raw))
        z=model.encoder.backbone.zipmatch;z.profile_components=True
        tele=[gpu_state("before_warmup")];actual_backends={}
        warm=("exact","view_layer_staggered") if pid%2 else ("view_layer_staggered","exact")
        for mode in warm:
            for _ in range(10):run_once(model,batch,mode,False)
            label="exact" if mode=="exact" else "crosspressor"
            actual_backends[label]=require_runtime_backend(z)
        tele.append(gpu_state("after_warmup"));rows=[]
        for cycle in range(1,21):
            order=("exact","view_layer_staggered") if cycle%2 else ("view_layer_staggered","exact")
            for pos,mode in enumerate(order,1):rows.append(run_once(model,batch,mode,True,cycle,pos))
        tele.append(gpu_state("after_timed_cycles"));z.profile_components=False
        payload={"protocol":"paired_cuda_events","backbone":"mvsplat","views":int(c.dataset.view_sampler.num_context_views),
          "process_id":pid,"scene":str(batch["scene"][0]),
          "context_indices":batch["context"]["index"][0].cpu().tolist(),
          "target_indices":batch["target"]["index"][0].cpu().tolist(),
          "checkpoint":str(cp),"checkpoint_sha256":identity["checkpoint_sha256"],
          "index_path":str(c.dataset.view_sampler.index_path),"index_sha256":identity["index_sha256"],
          "strict_load":True,"kv_beta":1.5,"routing_mode":"view_layer_staggered",
          "routing_backend_requested":"triton_pack","routing_backend":actual_backends["crosspressor"],
          "actual_backends":actual_backends,"warmups_per_mode":10,"paired_cycles":20,
          "warmup_order":["exact" if x=="exact" else "crosspressor" for x in warm],
          "telemetry":tele,"repeats":rows}
        output.write(payload);print(output.output)
if __name__=="__main__":main()
