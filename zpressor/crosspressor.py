"""CrossPressor routing built on ZPressor."""

import torch
import warnings
from einops import rearrange
from torch import nn

from .attention import Attention, CrossAttention
from .compression import (
    KVCompressionConfig,
    KVCompressionPolicy,
    ROUTING_BACKENDS,
    TokenLayout,
)
from .compression.triton_pack import triton_available, triton_pack


class CrossPressor(nn.Module):
    """ZPressor with optional training-free support-token routing."""

    def __init__(self, embed_dim=1024, num_heads=1, num_layers=6,
                 no_self_attn=False):
        super().__init__()
        self.no_self_attn = no_self_attn
        self.num_layers = num_layers
        # CrossPressor: runtime routing options add no checkpoint parameters.
        self.kv_compression_enabled = False
        self.kv_beta = 1.5
        self.kv_routing_mode = "view_layer_staggered"
        self.kv_routing_backend = "triton_pack"
        self.kv_phase_increment = 5
        # CrossPressor: routing statistics and profiling state.
        self.last_compression_accounting = []
        self.profile_components = False
        self.last_zpressor_event = None
        self.last_effective_routing_backend = "reference"
        self._warned_triton_fallback = False
        # CrossPressor: reuse routing policies and cached indices.
        self._compression_policy_cache = {}
        if isinstance(embed_dim, int):
            self.embed_dim = [embed_dim]
        else:
            self.embed_dim = embed_dim

        cross_ffn = True
        # Keep the original ZPressor attention parameterization.
        if not no_self_attn:
            self.self_attn_layers = nn.ModuleList([
                nn.ModuleList([
                    Attention(
                        dim=dim,
                        dim_head=dim // num_heads,
                        heads=num_heads,
                        ffn=True,
                    )
                    for _ in range(num_layers)
                ])
                for dim in self.embed_dim
            ])
            cross_ffn = False
        self.cross_attn_layers = nn.ModuleList([
            nn.ModuleList([
                CrossAttention(
                    dim=dim,
                    num_heads=num_heads,
                    ffn=cross_ffn,
                )
                for _ in range(num_layers)
            ])
            for dim in self.embed_dim
        ])

    @staticmethod
    def farthest_point_sample(xyz, npoint):
        """Select anchor views with pose-based FPS."""
        device = xyz.device
        batch, views, _ = xyz.shape
        centroids = torch.zeros(batch, npoint, dtype=torch.long, device=device)
        distance = torch.full((batch, views), 1e10, device=device)
        batch_indices = torch.arange(batch, dtype=torch.long, device=device)
        barycenter = xyz.mean(dim=1, keepdim=True)
        farthest = ((xyz - barycenter) ** 2).sum(-1).max(1).indices
        selected = torch.zeros(batch, views, dtype=torch.bool, device=device)
        for index in range(npoint):
            centroids[:, index] = farthest
            selected[batch_indices, farthest] = True
            centroid = xyz[batch_indices, farthest].view(batch, 1, 3)
            dist = ((xyz - centroid) ** 2).sum(-1)
            dist[selected] = 0
            mask = dist < distance
            distance[mask] = dist[mask]
            farthest = distance.max(-1).indices
        return centroids

    @staticmethod
    def assign_points_to_clusters(xyz, centroids):
        """Assign each view to its nearest anchor."""
        clusters = torch.zeros(
            xyz.shape[:2], dtype=torch.long, device=xyz.device
        )
        for batch_index in range(xyz.shape[0]):
            points = xyz[batch_index]
            centers = points[centroids[batch_index]]
            clusters[batch_index] = (
                (points[:, None] - centers[None]) ** 2
            ).sum(-1).argmin(1)
        return clusters

    def _cross_matching(self, x, centroids, layer_idx, previous,
                        feature_layer_idx, cluster_num):
        # CrossPressor: keep anchor Q dense and route only support K/V.
        batches = []
        for batch_index in range(x.shape[0]):
            anchors = []
            for cluster_index in range(cluster_num):
                center_idx = centroids[batch_index, cluster_index]
                center = (
                    previous[batch_index, cluster_index].unsqueeze(0)
                    if previous is not None
                    else x[batch_index, center_idx].unsqueeze(0)
                )
                support_indices = self._support_indices[
                    batch_index][cluster_index]
                support_views = int(support_indices.numel())
                spatial_height, spatial_width = self.spatial_shape
                decision = self._layout_decisions[(
                    support_views, spatial_height, spatial_width
                )]
                # active_stride=1 keeps dense ZPressor.
                active_stride = (
                    decision.kv_stride if self.kv_compression_enabled else 1
                )
                prepacked = (
                    self._prepacked_contexts.get((batch_index, cluster_index))
                    if self._prepacked_contexts is not None else None
                )
                if prepacked is not None:
                    # Pack before K/V projection to skip dropped tokens.
                    context = prepacked[layer_idx].unsqueeze(0)
                else:
                    # Reference path: route each cluster and layer separately.
                    support = x[batch_index].index_select(0, support_indices)
                    # CrossPressor: sample support tokens with the chosen mode.
                    if self.kv_compression_enabled and support_views > 0:
                        if active_stride > 1:
                            if self.kv_routing_mode == "fixed":
                                support = support.reshape(
                                    support_views, spatial_height, spatial_width,
                                    x.shape[-1],
                                )[:, ::active_stride, ::active_stride]
                            else:
                                selected = self._compression_policy.support_spatial_indices(
                                    support_count=support_views,
                                    height=spatial_height, width=spatial_width,
                                    stride=active_stride, layer_idx=layer_idx,
                                    routing_mode=self.kv_routing_mode,
                                    budget=decision.kv_budget, device=support.device,
                                )
                                support = support.reshape(
                                    support_views * spatial_height * spatial_width,
                                    x.shape[-1],
                                ).index_select(0, selected)
                    context = support.contiguous().reshape(1, -1, x.shape[-1])
                # CrossPressor: record token counts.
                self.last_compression_accounting.append({
                    "layer": layer_idx,
                    "cluster": cluster_index,
                    "support_views": support_views,
                    "q_tokens": spatial_height * spatial_width,
                    "kv_tokens": int(context.shape[1]),
                    "kv_stride": active_stride,
                    "kv_beta": self.kv_beta if self.kv_compression_enabled else None,
                    "routing_mode": self.kv_routing_mode,
                })
                if context.shape[1] > 0:
                    attention = self.cross_attn_layers[feature_layer_idx][layer_idx]
                    attention.profile_components = self.profile_components
                    center = attention(center, context)
                anchors.append(center)
            batches.append(torch.cat(anchors, dim=0))
        return torch.stack(batches, dim=0)

    # CrossPressor: Triton prepack backend.
    def _prepare_triton_contexts(self, x):
        """Pack routed contexts for all layers with Triton."""
        packed = {}
        height, width = self.spatial_shape
        spatial = height * width
        for batch_index, batch_support in enumerate(self._support_indices):
            source = x[batch_index]
            for cluster_index, support_indices in enumerate(batch_support):
                support_views = int(support_indices.numel())
                if support_views == 0:
                    continue
                decision = self._layout_decisions[(support_views, height, width)]
                relative = self._compression_policy.multilayer_support_indices(
                    support_count=support_views, height=height, width=width,
                    stride=decision.kv_stride, layers=self.num_layers,
                    routing_mode=self.kv_routing_mode,
                    budget=decision.kv_budget, device=x.device,
                )
                support_rank = torch.div(relative, spatial, rounding_mode="floor")
                local = relative.remainder(spatial)
                global_indices = support_indices[support_rank] * spatial + local
                packed[(batch_index, cluster_index)] = triton_pack(
                    source, global_indices
                )
        return packed

    def _self_matching(self, x, layer_idx, feature_layer_idx):
        return torch.stack([
            self.self_attn_layers[feature_layer_idx][layer_idx](item)
            for item in x
        ], dim=0)

    def forward(self, x, extrinsics=None, cls_token=None, cluster_num=8):
        """Run dense ZPressor or CrossPressor with the same weights."""
        # CrossPressor supports pose-based clustering only.
        if cls_token is not None:
            raise NotImplementedError(
                "Official checkpoint uses pose-based clustering. cls_token clustering is not supported."
            )
        # Reset per-forward routing statistics.
        self.last_compression_accounting = []
        zpressor_start = None
        if self.profile_components:
            zpressor_start = torch.cuda.Event(enable_timing=True)
            zpressor_start.record()
        for layers in self.cross_attn_layers:
            for attention in layers:
                attention.component_events = []
        features = x if isinstance(x, list) else [x]
        if self.kv_routing_backend not in ROUTING_BACKENDS:
            raise ValueError(
                f"Unknown routing backend: {self.kv_routing_backend}"
            )
        # ZPressor: choose anchors and assign views from camera poses.
        positions = extrinsics[:, :, :3, -1]
        centroids = self.farthest_point_sample(positions, cluster_num)
        clusters = self.assign_points_to_clusters(positions, centroids)
        self._support_indices = []
        layout_keys = set()
        # CrossPressor: remove each anchor from its support set.
        for batch_index in range(clusters.shape[0]):
            batch_support = []
            for cluster_index in range(cluster_num):
                members = torch.where(
                    clusters[batch_index] == cluster_index
                )[0]
                center = centroids[batch_index, cluster_index]
                members = members[members != center]
                batch_support.append(members)
                layout_keys.add(int(members.numel()))
            self._support_indices.append(batch_support)
        results = []
        for feature_layer_idx, feature in enumerate(features):
            _, _, _, height, width = feature.shape
            self.spatial_shape = (height, width)
            # CrossPressor: configure routing for this feature scale.
            policy_config = KVCompressionConfig(
                kv_beta=self.kv_beta,
                routing_mode=self.kv_routing_mode,
                phase_increment=self.kv_phase_increment,
            )
            policy_key = (
                policy_config.kv_beta, policy_config.routing_mode,
                policy_config.phase_increment,
            )
            # Reuse policies with identical routing settings.
            policy = self._compression_policy_cache.get(policy_key)
            if policy is None:
                policy = KVCompressionPolicy(policy_config)
                self._compression_policy_cache[policy_key] = policy
            self._compression_policy = policy
            self._layout_decisions = {
                (support_views, height, width): policy.decide(TokenLayout(
                    num_views=support_views,
                    height=height,
                    width=width,
                ))
                for support_views in layout_keys
            }
            tokens = rearrange(feature, "b v c h w -> b v (h w) c")
            # Prepack backends need equal token counts across layers.
            prepack_shapes_compatible = all(
                height % decision.kv_stride == 0
                and width % decision.kv_stride == 0
                for decision in self._layout_decisions.values()
            )
            # CrossPressor: select a compatible packing backend.
            use_triton = (
                self.kv_compression_enabled
                and self.kv_routing_backend == "triton_pack"
                and triton_available()
                and prepack_shapes_compatible
            )
            if (self.kv_compression_enabled
                    and self.kv_routing_backend == "triton_pack"
                    and (not triton_available() or not prepack_shapes_compatible)
                    and not self._warned_triton_fallback):
                warnings.warn(
                    "Triton is unavailable or the non-divisible layout has unequal "
                    "per-layer token counts; falling back to reference packing "
                    f"for routing_mode={self.kv_routing_mode}.",
                    RuntimeWarning,
                )
                self._warned_triton_fallback = True
            # Record the backend used after fallback.
            self.last_effective_routing_backend = (
                "triton_pack" if use_triton else "reference"
            )
            # Precompute routed contexts when the backend supports it.
            self._prepacked_contexts = (
                self._prepare_triton_contexts(tokens)
                if use_triton else None
            )
            output = None
            # ZPressor: alternate cross- and self-attention layers.
            for layer_idx in range(self.num_layers):
                output = self._cross_matching(
                    tokens, centroids, layer_idx, output,
                    feature_layer_idx, cluster_num,
                )
                if not self.no_self_attn:
                    output = self._self_matching(
                        output, layer_idx, feature_layer_idx
                    )
            results.append(rearrange(
                output, "b v (h w) c -> b v c h w",
                v=cluster_num, h=height, w=width,
            ))
            self._prepacked_contexts = None
        final = results if len(results) > 1 else results[0]
        if self.profile_components:
            zpressor_end = torch.cuda.Event(enable_timing=True)
            zpressor_end.record()
            self.last_zpressor_event = (zpressor_start, zpressor_end)
        return final, centroids
