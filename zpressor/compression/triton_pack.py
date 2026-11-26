"""Optional Triton backend for routed token packing."""
import torch

# CrossPressor: GPU packing for routed support tokens.
try:
    import triton
    import triton.language as tl
except ImportError:  # Triton backend is optional.
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _pack_kernel(source, indices, output, total_elements: tl.constexpr,
                     channels: tl.constexpr, spatial: tl.constexpr,
                     stride_view: tl.constexpr, stride_spatial: tl.constexpr,
                     stride_channel: tl.constexpr, BLOCK: tl.constexpr):
        # Pack one block of token-channel elements.
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total_elements
        # Decode the packed token and channel.
        packed_token = offsets // channels
        channel = offsets % channels
        # Map the routed token back to [view, spatial].
        source_token = tl.load(indices + packed_token, mask=mask, other=0)
        view = source_token // spatial
        position = source_token % spatial
        values = tl.load(
            source + view * stride_view + position * stride_spatial
            + channel * stride_channel,
            mask=mask,
        )
        tl.store(output + offsets, values, mask=mask)


def triton_pack(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather routed tokens into [layers, selected, channels]."""
    if triton is None:
        raise RuntimeError("Triton is not available; use routing_backend=reference")
    if not source.is_cuda or not indices.is_cuda:
        raise ValueError("triton_pack requires CUDA tensors")
    if indices.dtype != torch.int64:
        indices = indices.to(torch.int64)
    layers, selected = indices.shape
    channels = source.shape[-1]
    output = torch.empty(
        (layers, selected, channels), device=source.device, dtype=source.dtype
    )
    total = output.numel()
    # Flatten the output and pack 256 elements per program.
    _pack_kernel[(triton.cdiv(total, 256),)](
        source, indices, output, total_elements=total, channels=channels,
        spatial=source.shape[1], stride_view=source.stride(0),
        stride_spatial=source.stride(1), stride_channel=source.stride(2),
        BLOCK=256,
    )
    return output


def triton_available() -> bool:
    return triton is not None
