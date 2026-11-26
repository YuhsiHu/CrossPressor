from dataclasses import dataclass


# CrossPressor: view-aware token layout for routing.
@dataclass(frozen=True)
class TokenLayout:
    """Feature-map layout used by the KV routing policy."""

    num_views: int
    height: int
    width: int

    def __post_init__(self):
        if self.num_views < 0 or self.height < 1 or self.width < 1:
            raise ValueError(
                "num_views must be non-negative and spatial dimensions positive"
            )

    @property
    def spatial_tokens_per_view(self) -> int:
        return self.height * self.width
