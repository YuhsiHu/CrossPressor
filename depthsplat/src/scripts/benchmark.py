"""Paired CUDA-event timing for DepthSplat-ZPressor and CrossPressor."""
import subprocess
from pathlib import Path
import hydra, torch
from omegaconf import DictConfig, OmegaConf
from zpressor.run_state import RunOutput, require_runtime_backend, run_identity
from pytorch_lightning.utilities import move_data_to_device
from ..config import load_typed_root_config
from ..dataset.data_module import DataModule
from ..global_cfg import set_cfg
from ..loss import get_losses
from ..misc.step_tracker import StepTracker
from ..model.decoder import get_decoder
from ..model.encoder import get_encoder
from ..model.model_wrapper import ModelWrapper
from .crosspressor_timing import encode,render,sum_events
from .evaluate import set_mode

def gpu_state(stage):
    query="timestamp,name,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total"
    try:
        value=subprocess.check_output(["nvidia-smi",f"--query-gpu={query}","--format=csv,noheader,nounits"],text=True,timeout=5).strip().split(",")
        state=dict(zip(query.split(","),[x.strip() for x in value]));state["compute_processes"]=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader,nounits"],text=True,timeout=5).strip()
    except Exception as exc:state={"error":repr(exc)}
    return {"stage":stage,**state}

@torch.inference_mode()
def run_once(model,batch,mode,record,cycle=0,order=0):
    # DepthSplat synchronizes encoder and renderer sub-events.
    z=model.encoder.depth_predictor.zipmatch;set_mode(z,mode)
    z.kv_beta=1.5;z.kv_routing_mode="view_layer_staggered";z.kv_routing_backend="triton_pack"
    z.profile_components=True
    torch.cuda.synchronize();total_start=torch.cuda.Event(True);total_end=torch.cuda.Event(True);enc_start=torch.cuda.Event(True);enc_end=torch.cuda.Event(True);dec_start=torch.cuda.Event(True);dec_end=torch.cuda.Event(True)
    total_start.record();enc_start.record();g=encode(model,batch);enc_end.record();torch.cuda.synchronize();dec_start.record();render(model,g,batch);dec_end.record();torch.cuda.synchronize();total_end.record();torch.cuda.synchronize()
    if not record:return None
    events=[e for layers in z.cross_attn_layers for a in layers for e in a.component_events]
    cross=sum(sum_events(events,k) for k in ("q_proj","kv_proj","sdpa","out_proj","residual_ffn"));enc=enc_start.elapsed_time(enc_end);total=total_start.elapsed_time(total_end)
    return {"cycle_id":cycle,"mode":"exact" if mode=="exact" else "crosspressor","order_in_cycle":order,"cross_ms":cross,
      "zpressor_ms":z.last_zpressor_event[0].elapsed_time(z.last_zpressor_event[1]),"encoder_ms":enc,"total_ms":total,"post_encoder_ms":total-enc,"gaussians":int(g.means.shape[1])}

@hydra.main(version_base=None,config_path="../../config",config_name="main")
def main(c:DictConfig):
    pid=c.benchmark.process_id
    if type(pid) is not int or not 1 <= pid <= 5:
        raise ValueError("benchmark.process_id must be an integer from 1 to 5")
    c.data_loader.test.num_workers=0;c.data_loader.test.persistent_workers=False
    cfg=load_typed_root_config(c);set_cfg(c);cp=Path(cfg.checkpointing.pretrained_model)
    identity=run_identity("depthsplat",cp,cfg.dataset.view_sampler.index_path,
                          OmegaConf.to_container(c,resolve=True),mode="paired",task="runtime")
    with RunOutput(c.benchmark.output,identity) as output:
        tracker=StepTracker();encoder,visualizer=get_encoder(cfg.model.encoder)
        model=ModelWrapper(cfg.optimizer,cfg.test,cfg.train,encoder,visualizer,get_decoder(cfg.model.decoder,cfg.dataset),get_losses(cfg.loss),tracker).cuda().eval()
        state=torch.load(cp,map_location="cpu");model.load_state_dict(state["state_dict"],strict=True)
        raw=next(iter(DataModule(cfg.dataset,cfg.data_loader,tracker).test_dataloader()))

        batch=model.data_shim(move_data_to_device(raw,torch.device("cuda")))
        z=model.encoder.depth_predictor.zipmatch;z.profile_components=True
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
        payload={"protocol":"paired_cuda_events","backbone":"depthsplat","views":int(c.dataset.view_sampler.num_context_views),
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
