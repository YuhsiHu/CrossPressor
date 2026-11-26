"""DepthSplat helpers for the paired benchmark.

The encoder can return either Gaussians or a depth-supervision dictionary.
"""
def unwrap(result):
    return result["gaussians"] if isinstance(result, dict) else result


def encode(model, batch):
    return unwrap(model.encoder(
        batch["context"], model.global_step, False, scene_names=batch["scene"]
    ))


def render(model, gaussians, batch):
    shape = batch["target"]["image"].shape[-2:]
    return model.decoder.forward(
        gaussians, batch["target"]["extrinsics"],
        batch["target"]["intrinsics"], batch["target"]["near"],
        batch["target"]["far"], shape,
    ).color


def sum_events(events, key):
    # Optimized routing backends fuse or omit individual adapter stages.  A
    # missing event therefore means zero standalone time, not a failed run.
    return sum(item[key][0].elapsed_time(item[key][1])
               for item in events if key in item)

