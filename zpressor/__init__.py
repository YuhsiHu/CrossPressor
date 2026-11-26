"""
ZPressor: Bottleneck-Aware Compression for Scalable Feed-Forward 3DGS

This package provides the ZPressor module for compressing multi-view inputs
in feed-forward 3D Gaussian Splatting applications.
"""

__version__ = "0.1.0"
__author__ = "Weijie Wang, Donny Y. Chen, Zeyu Zhang, Duochao Shi, Akide Liu, Bohan Zhuang"
__email__ = "wangweijie@zju.edu.cn"

__all__ = [
    "CrossPressor",
    "CrossAttention",
    "Attention",
    "center_filter",
]


def __getattr__(name):
    """Lazily import the model while keeping routing helpers lightweight."""
    if name in {"CrossPressor"}:
        from .crosspressor import CrossPressor
        return CrossPressor
    if name in {"CrossAttention", "Attention"}:
        from .attention import Attention, CrossAttention
        return {"CrossAttention": CrossAttention, "Attention": Attention}[name]
    if name == "center_filter":
        from .utils import center_filter
        return center_filter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
