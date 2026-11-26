from dataclasses import dataclass
import math
import torch

from .config import KVCompressionConfig
from .layout import TokenLayout


# CrossPressor: budget-to-stride routing and index generation.
@dataclass(frozen=True)
class BudgetDecision:
    """Selected KV stride, token count, and budget."""

    kv_stride: int
    kv_spatial_tokens: int
    kv_budget: float

    @property
    def kv_utilization(self) -> float:
        return self.kv_spatial_tokens / self.kv_budget

    @property
    def kv_violation(self) -> bool:
        return self.kv_spatial_tokens > self.kv_budget


class KVCompressionPolicy:
    """Convert KV budgets to routing strides and token indices."""

    def __init__(self, config: KVCompressionConfig):
        self.config = config
        self._routing_index_cache = {}

    @staticmethod
    def sampled_per_view(layout: TokenLayout, stride: int) -> int:
        return math.ceil(layout.height / stride) * math.ceil(
            layout.width / stride
        )

    def _smallest_stride(self, count_fn, budget: float) -> tuple[int, int]:
        for stride in self.config.stride_candidates:
            count = count_fn(stride)
            if count <= budget:
                return stride, count
        stride = self.config.stride_candidates[-1]
        return stride, count_fn(stride)

    def decide(self, layout: TokenLayout) -> BudgetDecision:
        # Budgets use one H x W feature map as the unit.
        # Pick the smallest supported stride that fits each budget.
        spatial = layout.spatial_tokens_per_view
        kv_budget = self.config.kv_beta * spatial
        # Sample K/V from every view.
        kv_stride, kv_count = self._smallest_stride(
            lambda stride: layout.num_views
            * self.sampled_per_view(layout, stride),
            kv_budget,
        )
        return BudgetDecision(
            kv_stride=kv_stride,
            kv_spatial_tokens=kv_count,
            kv_budget=kv_budget,
        )

    @staticmethod
    def routing_offset(support_rank: int, layer_idx: int, stride: int,
                       routing_mode: str,
                       phase_increment: int = 5) -> tuple[int, int]:
        if stride == 1 or routing_mode == "fixed":
            phase = 0
        elif routing_mode == "view_staggered":
            # Shift by support-view order.
            phase = support_rank % (stride * stride)
        elif routing_mode == "layer_staggered":
            # Shift by attention layer.
            phase = (phase_increment * layer_idx) % (stride * stride)
        elif routing_mode == "view_layer_staggered":
            # Shift across both support views and layers.
            phase = (
                support_rank + phase_increment * layer_idx
            ) % (stride * stride)
        else:
            raise ValueError(f"Unknown routing_mode: {routing_mode}")
        return phase // stride, phase % stride

    @staticmethod
    def _offset_grid(height: int, width: int, stride: int,
                     offset: tuple[int, int], device=None):
        row, col = offset
        rows = torch.arange(row, height, stride, device=device)
        cols = torch.arange(col, width, stride, device=device)
        return (rows[:, None] * width + cols[None, :]).reshape(-1)

    def support_spatial_indices(self, *, support_count: int, height: int,
                                width: int, stride: int, layer_idx: int,
                                routing_mode: str | None = None,
                                budget: float | None = None, device=None):
        """Build cached view-major indices for support feature maps."""
        mode = routing_mode or self.config.routing_mode
        if budget is not None and (not math.isfinite(budget) or budget < 0):
            raise ValueError("budget must be finite and non-negative, or None")
        if mode not in (
            "fixed", "view_staggered", "layer_staggered",
            "view_layer_staggered",
        ):
            raise ValueError(f"Unknown routing_mode: {mode}")
        device_key = (device.type, device.index) if device is not None else None
        key = (
            height, width, stride, support_count, layer_idx, mode,
            self.config.phase_increment, device_key, budget,
        )
        cached = self._routing_index_cache.get(key)
        if cached is not None:
            return cached
        parts = []
        total = 0
        for rank in range(support_count):
            preferred = self.routing_offset(
                rank, layer_idx, stride, mode,
                self.config.phase_increment,
            )
            phases = [preferred]
            if height % stride or width % stride:
                # Uneven grids can change token counts across phases.
                start = preferred[0] * stride + preferred[1]
                phases.extend(
                    ((start + delta) % (stride * stride) // stride,
                     (start + delta) % (stride * stride) % stride)
                    for delta in range(1, stride * stride)
                )
            chosen = None
            # Use the first phase that fits the remaining K/V budget.
            for offset in phases:
                grid = self._offset_grid(height, width, stride, offset, device)
                if budget is None or total + grid.numel() <= budget:
                    chosen = grid
                    break
            if chosen is None:
                raise RuntimeError("No staggered phase fits the K/V budget")
            grid = chosen
            # Flatten [support, H*W] into one index space.
            parts.append(rank * height * width + grid)
            total += grid.numel()
        indices = torch.cat(parts) if parts else torch.empty(0, dtype=torch.long, device=device)
        self._routing_index_cache[key] = indices
        return indices

    def multilayer_support_indices(self, *, support_count: int, height: int,
                                   width: int, stride: int, layers: int,
                                   routing_mode: str, budget: float,
                                   device=None):
        """Stack support indices for all attention layers."""
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("budget must be finite and non-negative")
        device_key = (device.type, device.index) if device is not None else None
        key = (
            "multilayer", height, width, stride, support_count, layers,
            routing_mode, self.config.phase_increment,
            device_key, budget,
        )
        cached = self._routing_index_cache.get(key)
        if cached is not None:
            return cached
        indices = []
        # Each layer uses its own staggered phase.
        for layer_idx in range(layers):
            layer_indices = self.support_spatial_indices(
                support_count=support_count, height=height, width=width,
                stride=stride, layer_idx=layer_idx,
                routing_mode=routing_mode, budget=budget, device=device,
            )
            indices.append(layer_indices)
        # Prepacking needs a rectangular [layers, selected] tensor.
        lengths = {item.numel() for item in indices}
        if len(lengths) != 1:
            raise RuntimeError("Multi-layer prepack requires equal per-layer counts")
        result = torch.stack(indices)
        self._routing_index_cache[key] = result
        return result
