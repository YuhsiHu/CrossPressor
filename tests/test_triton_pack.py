import torch

from zpressor.compression.triton_pack import triton_available, triton_pack


def test_triton_pack_matches_reference_on_channel_major_storage():
    if not torch.cuda.is_available() or not triton_available():
        return
    source = torch.randn(128, 7, 4096, device="cuda").permute(1, 2, 0)
    indices = torch.tensor(
        [[0, 3, 4095, 4096, 8197], [1, 4094, 8192, 12291, 24575]],
        device="cuda", dtype=torch.long,
    )
    expected = source.reshape(-1, 128)[indices]
    actual = triton_pack(source, indices)
    torch.cuda.synchronize()
    assert source.stride() == (4096, 1, 28672)
    assert torch.equal(actual, expected)
