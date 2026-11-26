from dataclasses import dataclass
import math


# CrossPressor: routing modes and token-budget configuration.
ROUTING_MODES = (
    "fixed", "view_staggered", "layer_staggered",
    "view_layer_staggered",
)
ROUTING_BACKENDS = (
    "reference", "triton_pack",
)


@dataclass(frozen=True)
class KVCompressionConfig:
    """KV budgets measured in units of one feature map."""

    kv_beta: float = 1.5
    # Power-of-two strides produce discrete routing patterns.
    stride_candidates: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    routing_mode: str = "view_layer_staggered"
    phase_increment: int = 5

    def __post_init__(self):
        if not math.isfinite(self.kv_beta) or self.kv_beta <= 0:
            raise ValueError("kv_beta must be finite and positive")
        if self.routing_mode not in ROUTING_MODES:
            raise ValueError(f"Unknown routing_mode: {self.routing_mode}")
        if type(self.phase_increment) is not int or self.phase_increment < 0:
            raise ValueError("phase_increment must be a non-negative integer")
        if (not self.stride_candidates or self.stride_candidates[0] != 1
                or any(type(s) is not int or s < 1 or s & (s - 1) for s in self.stride_candidates)
                or any(a >= b for a, b in zip(self.stride_candidates, self.stride_candidates[1:]))):
            raise ValueError("stride_candidates must be increasing powers of two starting with 1")
