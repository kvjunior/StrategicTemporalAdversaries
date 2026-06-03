"""
================================================================================
models.py — Graph Neural Network Architectures
================================================================================

This module contains the GNN architectures used in the paper. The privacy
mechanism was previously embedded in this file (as ``TemporalNeighborhoodPrivacy``)
but has been promoted to its own module (``privacy.py``) for testability and
swappability — the same model can now be trained under any of the four
mechanisms defined there (Standard Gaussian, TNP, RandomizedTNP, BoundedTNP)
by passing a ``PrivacyMechanism`` instance to the model constructor.

Contents
--------
  * Utility functions (`get_activation`, `count_parameters`)
  * ``TemporalPositionalEncoding`` — multi-frequency time embedding
  * ``SequenceEncoder``           — GRU over per-node edge sequences
  * ``MultiScaleTemporalAttention``— attention across temporal scales
  * ``DiscrepancyAwareMessagePassing``— message passing with anomaly weighting
  * ``ATDLLayer``                  — one block of the encoder
  * ``STADPGraph``                    — full model; accepts a PrivacyMechanism
  * Baseline models: ``TGNBaseline``, ``TGATBaseline``, ``StandardGNNBaseline``
  * Factory: ``build_model`` / ``ModelFactory.create_model``

Privacy integration
-------------------
``STADPGraph`` accepts an optional ``privacy_mechanism`` constructor argument
(any subclass of ``privacy.PrivacyMechanism``). If provided, the model
invokes it during ``forward()`` to perturb the final node embeddings; if
``None``, no DP noise is added. Federated trainers should construct the
mechanism once and pass it in, then drive its lifecycle (``start_round`` /
``step_accounting``) from the outer training loop.

For backward compatibility, if ``privacy_mechanism`` is None *and* the
config has ``privacy.tnp.enabled = True``, a default TNP instance is
constructed from the config so legacy experiments continue to run unchanged.

Author: Anonymous (triple-blind review)
================================================================================
"""

import math
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax as pyg_softmax
from torch_scatter import scatter

# Privacy mechanisms live in their own module (post-refactor). We import them
# here so the model constructor can accept and use them. The import is at
# module-load time (not inside __init__) so that any errors surface
# immediately rather than at first model construction.
from privacy import (
    PrivacyMechanism,
    PrivacyBudget,
    TemporalNeighborhoodPrivacy as _DefaultTNPMechanism,
    build_mechanism as build_privacy_mechanism,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Utility Functions
# ============================================================================

def get_activation(name: str) -> nn.Module:
    """Return activation module by name."""
    activations = {
        "relu": nn.ReLU(inplace=True),
        "gelu": nn.GELU(),
        "elu": nn.ELU(inplace=True),
        "leaky_relu": nn.LeakyReLU(0.2, inplace=True),
        "silu": nn.SiLU(inplace=True),
        "tanh": nn.Tanh(),
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}. Choose from {list(activations)}")
    return activations[name]


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# Temporal Positional Encoding
# ============================================================================

class TemporalPositionalEncoding(nn.Module):
    """
    Learnable sinusoidal encoding for continuous timestamps.

    Extends the discrete positional encoding of Vaswani et al. (2017) to
    continuous time values using learnable frequency bands. Each frequency
    band captures periodic patterns at a different temporal resolution.

    Given timestamp t, the encoding is:
        PE(t) = [sin(ω_1 t), cos(ω_1 t), ..., sin(ω_B t), cos(ω_B t)]
    where ω_i are learnable frequency parameters initialized log-uniformly
    between 2π/max_period and 2π/min_period.

    Args:
        dim: Output encoding dimension (must be even).
        num_frequency_bands: Number of learnable frequency bands (dim = 2 * bands + linear_dim).
        learnable: If True, frequencies are trainable parameters.
        max_period: Maximum temporal period in seconds (lowest frequency).
        min_period: Minimum temporal period in seconds (highest frequency).
    """

    def __init__(
        self,
        dim: int = 64,
        num_frequency_bands: int = 16,
        learnable: bool = True,
        max_period: float = 86400.0,
        min_period: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_frequency_bands = num_frequency_bands
        self.sinusoidal_dim = 2 * num_frequency_bands
        self.linear_dim = dim - self.sinusoidal_dim

        # --- Numerical-stability reference (CRITICAL) ---------------------
        # Blockchain timestamps are epoch seconds (~1.5e9). Multiplying such a
        # large value by a frequency and taking sin/cos is meaningless in
        # float32: the argument (~1e10) loses all sub-cycle precision, so the
        # encoding becomes noise. We therefore subtract a reference origin
        # before encoding. The origin is set on the first forward pass (to the
        # minimum timestamp seen) and stored as a buffer so it persists across
        # save/load and is identical for train and eval. Relative deltas
        # (already small) are unaffected. See set_reference_time() to pin it
        # explicitly (e.g. to the dataset's t_lo) for full reproducibility.
        self.register_buffer("_time_origin", torch.tensor(float("nan")))

        # Initialize frequencies log-uniformly between min and max
        freq_min = 2 * math.pi / max_period
        freq_max = 2 * math.pi / min_period
        log_freqs = torch.linspace(
            math.log(freq_min), math.log(freq_max), num_frequency_bands
        )
        freqs = torch.exp(log_freqs)

        if learnable:
            self.frequencies = nn.Parameter(freqs)
        else:
            self.register_buffer("frequencies", freqs)

        # Linear projection for remaining dimensions
        if self.linear_dim > 0:
            self.linear_proj = nn.Linear(self.sinusoidal_dim, self.linear_dim)
        else:
            self.linear_proj = None

        self.output_norm = nn.LayerNorm(dim)

    def set_reference_time(self, t0: float) -> None:
        """Pin the temporal origin explicitly (e.g. to the dataset's t_lo).

        Recommended for full reproducibility: call once after constructing the
        model with the dataset's ``meta['time_window'][0]``. If never called,
        the origin is lazily set to the minimum timestamp seen on the first
        forward pass.
        """
        self._time_origin = torch.tensor(float(t0))

    def forward(self, timestamps: Tensor) -> Tensor:
        """
        Encode continuous timestamps.

        Args:
            timestamps: [B] or [B, 1] tensor of timestamps (seconds).

        Returns:
            encodings: [B, dim] temporal positional encodings.
        """
        if timestamps.dim() == 1:
            timestamps = timestamps.unsqueeze(-1)  # [B, 1]

        # Subtract the temporal origin so sin/cos sees a well-scaled argument
        # (see __init__ for why this is essential with epoch-second inputs).
        # Lazily initialise the origin on first use if not pinned.
        if torch.isnan(self._time_origin):
            origin = timestamps.detach().min()
            # Store as a plain buffer value (no grad, correct device/dtype).
            self._time_origin = origin.to(self._time_origin.dtype).reshape(())
        rel_t = timestamps - self._time_origin.to(timestamps.dtype)

        # Compute sinusoidal features: [B, num_bands]
        phases = rel_t * self.frequencies.unsqueeze(0)  # [B, num_bands]
        sin_enc = torch.sin(phases)  # [B, num_bands]
        cos_enc = torch.cos(phases)  # [B, num_bands]
        sinusoidal = torch.cat([sin_enc, cos_enc], dim=-1)  # [B, 2*num_bands]

        if self.linear_proj is not None:
            linear_part = self.linear_proj(sinusoidal)  # [B, linear_dim]
            encoding = torch.cat([sinusoidal, linear_part], dim=-1)  # [B, dim]
        else:
            encoding = sinusoidal

        return self.output_norm(encoding)


# ============================================================================
# Sequence Encoder (GRU for edge attribute sequences)
# ============================================================================

class SequenceEncoder(nn.Module):
    """
    GRU-based encoder for variable-length edge attribute sequences.

    For each node v, encodes its recent transaction history (sequence of edge
    attributes sorted by timestamp) into a fixed-dimensional embedding.

    Uses pack_padded_sequence for efficient handling of variable-length sequences
    and an LRU cache for hidden states in streaming scenarios.

    Args:
        input_dim: Dimension of per-edge features.
        hidden_dim: GRU hidden state dimension.
        num_layers: Number of stacked GRU layers.
        dropout: Dropout between GRU layers (applied if num_layers > 1).
        bidirectional: If True, use bidirectional GRU.
        max_seq_length: Maximum sequence length (longer sequences truncated).
        cache_size: LRU cache capacity for hidden states (0 = disabled).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        max_seq_length: int = 50,
        cache_size: int = 0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.max_seq_length = max_seq_length
        self.num_directions = 2 if bidirectional else 1
        self.output_dim = hidden_dim * self.num_directions

        # Input projection to standardize dimension
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            get_activation("gelu"),
        )

        # GRU encoder
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim),
            nn.LayerNorm(self.output_dim),
        )

        # LRU cache for streaming hidden states
        self.cache_size = cache_size
        if cache_size > 0:
            self._cache = OrderedDict()  # node_id -> hidden_state
        else:
            self._cache = None

    def forward(
        self,
        sequences: Tensor,
        sequence_lengths: Tensor,
        node_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode edge attribute sequences.

        Args:
            sequences: [B, max_len, input_dim] padded sequences.
            sequence_lengths: [B] actual lengths per sequence.
            node_ids: [B] optional node identifiers for cache lookup.

        Returns:
            embeddings: [B, output_dim] sequence embeddings.
        """
        B = sequences.size(0)

        # Clamp lengths and handle empty sequences
        sequence_lengths = sequence_lengths.clamp(min=1, max=self.max_seq_length)
        sequences = sequences[:, : self.max_seq_length, :]

        # Project input features
        projected = self.input_proj(sequences)  # [B, max_len, hidden_dim]

        # Pack for efficient GRU processing
        packed = nn.utils.rnn.pack_padded_sequence(
            projected,
            sequence_lengths.cpu().clamp(max=projected.size(1)),
            batch_first=True,
            enforce_sorted=False,
        )

        # Retrieve cached hidden states if available
        h_0 = None
        if self._cache is not None and node_ids is not None:
            h_0 = self._get_cached_states(node_ids)

        # Run GRU
        _, h_n = self.gru(packed, h_0)  # h_n: [num_layers*dirs, B, hidden_dim]

        # Take final layer hidden state
        if self.num_directions == 2:
            # Concatenate forward and backward final states
            h_final = torch.cat(
                [h_n[-2, :, :], h_n[-1, :, :]], dim=-1
            )  # [B, 2*hidden_dim]
        else:
            h_final = h_n[-1, :, :]  # [B, hidden_dim]

        # Update cache
        if self._cache is not None and node_ids is not None:
            self._update_cache(node_ids, h_n.detach())

        return self.output_proj(h_final)  # [B, output_dim]

    def _get_cached_states(self, node_ids: Tensor) -> Optional[Tensor]:
        """Retrieve cached hidden states for given node IDs."""
        B = node_ids.size(0)
        h_shape = (self.num_layers * self.num_directions, B, self.hidden_dim)
        h_0 = torch.zeros(h_shape, device=node_ids.device)
        found = False
        for i, nid in enumerate(node_ids.tolist()):
            if nid in self._cache:
                h_0[:, i, :] = self._cache[nid].to(node_ids.device)
                self._cache.move_to_end(nid)  # LRU update
                found = True
        return h_0 if found else None

    def _update_cache(self, node_ids: Tensor, h_n: Tensor) -> None:
        """Update LRU cache with new hidden states."""
        for i, nid in enumerate(node_ids.tolist()):
            self._cache[nid] = h_n[:, i, :].cpu()
            self._cache.move_to_end(nid)
        # Evict oldest entries if cache is full
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        """Clear the hidden state cache."""
        if self._cache is not None:
            self._cache.clear()


# ============================================================================
# (The Temporal Neighborhood Privacy mechanism formerly defined here has been
#  moved to privacy.py. This model now accepts any PrivacyMechanism — see the
#  STADPGraph.__init__ docstring for usage. The model code below is unchanged.)
# ============================================================================


# ============================================================================
# CONTRIBUTION 3: Adaptive Temporal Discrepancy Learning (ATDL)
# ============================================================================

# ---------- Multi-Scale Temporal Attention ----------

class MultiScaleTemporalAttention(nn.Module):
    """
    Novel multi-scale temporal attention mechanism (Contribution 3, Part A).

    Key Innovation:
        Unlike standard multi-head attention where all heads operate at the same
        temporal granularity, each head group in MSTA operates on a DIFFERENT
        temporal scale. This captures fraud patterns across multiple timescales:
          - Flash loans / sandwich attacks: seconds (scale = 60s)
          - Pump-and-dump coordination: minutes (scale = 300s)
          - Layering / structuring: hours (scale = 3600s)
          - Long-term money laundering: days (scale = 86400s)

    Architecture:
        For each temporal scale s_k:
          1. Filter edges within temporal window [t - s_k, t]
          2. Compute temporal-biased attention weights:
             attn_{uv} = softmax_v( (Q_v · K_u) / √d + b_temporal(|t_v - t_u|, s_k) )
          3. Aggregate neighbor messages weighted by attention

        Scale Fusion via learned gates:
          g_k = σ(W_gate · [h_scale_k ; h_global])
          h_fused = Σ_k g_k · h_scale_k  (normalized: Σ g_k = 1 via softmax)

    Args:
        hidden_dim: Feature dimension (must be divisible by num_heads).
        num_heads: Total attention heads (divided among scales).
        temporal_scales: List of temporal window sizes in seconds.
        heads_per_scale: Attention heads per temporal scale.
        dropout: General dropout rate.
        attention_dropout: Dropout on attention weights.
        use_relative_encoding: Use relative temporal encoding in attention.
        temperature: Attention score temperature scaling.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        temporal_scales: Optional[List[int]] = None,
        heads_per_scale: int = 2,
        dropout: float = 0.1,
        attention_dropout: float = 0.05,
        use_relative_encoding: bool = True,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temporal_scales = temporal_scales or [60, 300, 3600, 86400]
        self.num_scales = len(self.temporal_scales)
        self.heads_per_scale = heads_per_scale
        self.num_heads = self.num_scales * heads_per_scale
        self.head_dim = hidden_dim // self.num_heads
        self.temperature = temperature
        self.use_relative_encoding = use_relative_encoding

        assert hidden_dim % self.num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by "
            f"num_heads ({self.num_heads} = {self.num_scales} scales × "
            f"{heads_per_scale} heads/scale)"
        )

        # Per-scale query/key/value projections
        self.q_projs = nn.ModuleList([
            nn.Linear(hidden_dim, self.head_dim * heads_per_scale, bias=False)
            for _ in range(self.num_scales)
        ])
        self.k_projs = nn.ModuleList([
            nn.Linear(hidden_dim, self.head_dim * heads_per_scale, bias=False)
            for _ in range(self.num_scales)
        ])
        self.v_projs = nn.ModuleList([
            nn.Linear(hidden_dim, self.head_dim * heads_per_scale, bias=False)
            for _ in range(self.num_scales)
        ])

        # Temporal bias: learnable function of temporal distance per scale
        if use_relative_encoding:
            self.temporal_bias_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(1, self.head_dim),
                    nn.Tanh(),
                    nn.Linear(self.head_dim, heads_per_scale),
                )
                for _ in range(self.num_scales)
            ])
        else:
            self.temporal_bias_projs = None

        # Scale fusion gate: g_k = σ(W · [h_k; h_global])
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, self.num_scales),
        )

        # Output projection (concatenate all scale outputs → hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Normalization and dropout
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(attention_dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor],
        timestamps: Tensor,
        node_timestamps: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Multi-scale temporal attention forward pass.

        Args:
            x: [N, hidden_dim] node features.
            edge_index: [2, E] directed edges (src → dst).
            edge_features: [E, edge_dim] or None.
            timestamps: [E] edge timestamps in seconds.
            node_timestamps: [N] optional per-node reference timestamps.
                If None, uses max incoming edge timestamp per node.

        Returns:
            out: [N, hidden_dim] updated node representations.
        """
        N = x.size(0)
        src, dst = edge_index  # [E], [E]
        residual = x

        # Infer per-node reference time (latest incident-edge time). Use a
        # proper "has incoming edge" mask rather than the ``> 0`` proxy, which
        # would misfire when legitimate timestamps are zero or negative.
        if node_timestamps is None:
            node_timestamps = scatter(
                timestamps, dst, dim=0, dim_size=N, reduce="max"
            )
            has_in = scatter(
                torch.ones_like(timestamps), dst, dim=0, dim_size=N, reduce="sum"
            ) > 0
            global_ref = timestamps.max() if timestamps.numel() > 0 else timestamps.new_zeros(())
            node_timestamps = torch.where(has_in, node_timestamps, global_ref)

        # Compute temporal distances: |t_node - t_edge|
        temporal_dist = (node_timestamps[dst] - timestamps).abs()  # [E]

        # Process each temporal scale
        scale_outputs = []
        for s_idx, scale in enumerate(self.temporal_scales):
            # Filter edges within this temporal window
            scale_mask = temporal_dist <= scale  # [E] boolean
            if scale_mask.sum() == 0:
                # No edges in this window — use zero (match x dtype/device).
                scale_outputs.append(torch.zeros(
                    N, self.head_dim * self.heads_per_scale,
                    device=x.device, dtype=x.dtype,
                ))
                continue

            s_edge_index = edge_index[:, scale_mask]  # [2, E_s]
            s_src, s_dst = s_edge_index
            s_temporal_dist = temporal_dist[scale_mask]  # [E_s]

            # Query (destination) / Key (source) / Value (source)
            Q = self.q_projs[s_idx](x)  # [N, heads_per_scale * head_dim]
            K = self.k_projs[s_idx](x)  # [N, heads_per_scale * head_dim]
            V = self.v_projs[s_idx](x)  # [N, heads_per_scale * head_dim]

            # Reshape for multi-head: [N, heads_per_scale, head_dim]
            hps = self.heads_per_scale
            Q = Q.view(N, hps, self.head_dim)
            K = K.view(N, hps, self.head_dim)
            V = V.view(N, hps, self.head_dim)

            # Compute attention scores: (Q_dst · K_src) / √d
            q_dst = Q[s_dst]  # [E_s, hps, head_dim]
            k_src = K[s_src]  # [E_s, hps, head_dim]
            v_src = V[s_src]  # [E_s, hps, head_dim]

            # Dot-product attention
            attn_scores = (q_dst * k_src).sum(dim=-1)  # [E_s, hps]
            attn_scores = attn_scores / (math.sqrt(self.head_dim) * self.temperature)

            # Add temporal bias
            if self.temporal_bias_projs is not None:
                # Normalize temporal distance by scale for stable input
                norm_dist = (s_temporal_dist / scale).unsqueeze(-1)  # [E_s, 1]
                t_bias = self.temporal_bias_projs[s_idx](norm_dist)  # [E_s, hps]
                attn_scores = attn_scores + t_bias

            # Softmax over incoming edges per destination node, per head
            E_s = s_edge_index.size(1)
            flat_dst = s_dst.unsqueeze(1).expand(-1, hps).reshape(-1)  # [E_s*hps]
            flat_scores = attn_scores.reshape(-1)  # [E_s*hps]
            flat_attn = pyg_softmax(flat_scores, flat_dst, num_nodes=N)  # [E_s*hps]
            attn_weights = flat_attn.view(E_s, hps)  # [E_s, hps]

            attn_weights = self.attn_dropout(attn_weights)

            # Weighted aggregation
            weighted_v = v_src * attn_weights.unsqueeze(-1)  # [E_s, hps, head_dim]
            weighted_v_flat = weighted_v.view(E_s, hps * self.head_dim)  # [E_s, hps*hd]

            agg = scatter(
                weighted_v_flat, s_dst, dim=0, dim_size=N, reduce="sum"
            )  # [N, hps * head_dim]

            scale_outputs.append(agg)

        # Stack scale outputs: [N, num_scales, hps * head_dim]
        scale_stack = torch.stack(scale_outputs, dim=1)  # [N, num_scales, hps*hd]

        # Compute global representation (mean across scales)
        # Each scale output is [N, hps * head_dim]
        # Concatenate all scales = [N, num_scales * hps * head_dim] = [N, hidden_dim]
        h_cat_all = scale_stack.view(N, -1)  # [N, hidden_dim]
        h_global_full = h_cat_all

        # Fusion gating
        gate_logits = []
        for s_idx in range(self.num_scales):
            h_s = scale_stack[:, s_idx, :]  # [N, hps * head_dim]
            # Pad to hidden_dim if needed
            if h_s.size(1) < self.hidden_dim:
                h_s_pad = F.pad(h_s, (0, self.hidden_dim - h_s.size(1)))
            else:
                h_s_pad = h_s
            gate_input = torch.cat([h_s_pad, h_global_full], dim=-1)  # [N, 2*hidden_dim]
            gate_logits.append(self.fusion_gate(gate_input)[:, s_idx])  # [N]

        gate_weights = torch.softmax(
            torch.stack(gate_logits, dim=-1), dim=-1
        )  # [N, num_scales]

        # Weighted sum of scale representations
        fused = (scale_stack * gate_weights.unsqueeze(-1)).sum(dim=1)  # [N, hps*hd]

        # If fused dim != hidden_dim, project
        if fused.size(1) != self.hidden_dim:
            fused = F.pad(fused, (0, self.hidden_dim - fused.size(1)))

        # Output projection + residual + norm
        out = self.output_proj(fused)
        out = self.dropout(out)
        out = self.layer_norm(out + residual)

        return out


# ---------- Discrepancy-Aware Message Passing ----------

class DiscrepancyAwareMessagePassing(MessagePassing):
    """
    Novel discrepancy-aware message passing mechanism (Contribution 3, Part B).

    Key Innovation:
        Standard message passing aggregates neighbor features via sum/mean,
        losing directional information about HOW source and destination differ.
        In fraud detection, these discrepancies are highly informative:
        fraudulent nodes exhibit anomalous difference patterns with neighbors
        (e.g., sending much more than receiving, sudden behavior changes).

    Message Construction:
        m_{u→v} = MLP([h_u; h_v; h_u - h_v; h_u ⊙ h_v; |h_u - h_v|; e_{uv}])

        The discrepancy features (h_u - h_v, h_u ⊙ h_v, |h_u - h_v|) explicitly
        encode the relationship asymmetry between connected nodes.

    Bidirectional Mode:
        Computes both forward (src→dst) and backward (dst→src) messages,
        capturing that sender and receiver behaviors differ (e.g., a money
        laundering source sends many small transactions while the sink receives
        large aggregated ones).

    Aggregation:
        Attention-weighted aggregation where attention scores are derived from
        message content, allowing the model to focus on the most anomalous
        neighbor relationships.

    Args:
        hidden_dim: Node feature dimension.
        edge_dim: Edge feature dimension.
        num_heads: Number of attention heads for aggregation.
        discrepancy_features: List of discrepancy operations to use.
        bidirectional: Compute both forward and backward discrepancies.
        residual: Use residual connections.
        layer_norm: Use layer normalization.
        dropout: Feature dropout rate.
        message_dropout: Message-specific dropout rate.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        edge_dim: int = 0,
        num_heads: int = 4,
        discrepancy_features: Optional[List[str]] = None,
        bidirectional: bool = True,
        residual: bool = True,
        layer_norm: bool = True,
        dropout: float = 0.15,
        message_dropout: float = 0.1,
    ):
        super().__init__(aggr=None, flow="source_to_target")  # Custom aggregation
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.bidirectional = bidirectional
        self.residual = residual
        self.use_layer_norm = layer_norm
        self.discrepancy_ops = discrepancy_features or [
            "subtract", "element_multiply", "absolute_diff"
        ]

        assert hidden_dim % num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        )

        # Compute message input dimension
        # Base: h_src + h_dst = 2 * hidden_dim
        msg_input_dim = 2 * hidden_dim
        # Discrepancy features
        for op in self.discrepancy_ops:
            if op in ("subtract", "element_multiply", "absolute_diff"):
                msg_input_dim += hidden_dim
            else:
                raise ValueError(f"Unknown discrepancy operation: {op}")
        # Edge features
        msg_input_dim += edge_dim

        # Message MLP: projects enriched messages to hidden_dim
        self.message_mlp = nn.Sequential(
            nn.Linear(msg_input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(message_dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Attention mechanism for weighted aggregation
        self.attn_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_scale = math.sqrt(self.head_dim)

        # Backward message MLP (for bidirectional mode)
        if bidirectional:
            self.message_mlp_backward = nn.Sequential(
                nn.Linear(msg_input_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(message_dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            # Fusion of forward and backward
            self.direction_fusion = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
            )

        # Output
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        if layer_norm:
            self.norm = nn.LayerNorm(hidden_dim)
        else:
            self.norm = nn.Identity()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Discrepancy-aware message passing forward.

        Args:
            x: [N, hidden_dim] node features.
            edge_index: [2, E] directed edges.
            edge_features: [E, edge_dim] edge attributes (optional).

        Returns:
            out: [N, hidden_dim] updated node features.
        """
        residual = x

        # Forward direction: src → dst
        out_fwd = self._message_and_aggregate(x, edge_index, edge_features, "forward")

        if self.bidirectional:
            # Backward direction: dst → src (reverse edges)
            rev_edge_index = edge_index.flip(0)
            out_bwd = self._message_and_aggregate(
                x, rev_edge_index, edge_features, "backward"
            )
            # Fuse forward and backward
            out = self.direction_fusion(torch.cat([out_fwd, out_bwd], dim=-1))
        else:
            out = out_fwd

        # Output projection + residual + norm
        out = self.output_proj(out)
        out = self.dropout(out)

        if self.residual:
            out = out + residual
        out = self.norm(out)

        return out

    def _message_and_aggregate(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor],
        direction: str,
    ) -> Tensor:
        """Compute messages, attention weights, and aggregate."""
        N = x.size(0)
        src, dst = edge_index  # [E]

        h_src = x[src]  # [E, hidden_dim]
        h_dst = x[dst]  # [E, hidden_dim]

        # Construct enriched message input
        msg_parts = [h_src, h_dst]
        for op in self.discrepancy_ops:
            if op == "subtract":
                msg_parts.append(h_src - h_dst)
            elif op == "element_multiply":
                msg_parts.append(h_src * h_dst)
            elif op == "absolute_diff":
                msg_parts.append((h_src - h_dst).abs())
        # Edge features: the message MLP's input width includes ``edge_dim``,
        # so the edge block must ALWAYS be present with the right width. If the
        # caller passes None (or a mismatched width) while edge_dim > 0, we
        # supply zeros rather than letting the Linear throw a cryptic shape
        # error three frames down. If edge_dim == 0 we add nothing.
        if self.edge_dim > 0:
            E = h_src.size(0)
            if edge_features is None:
                edge_features = h_src.new_zeros(E, self.edge_dim)
            elif edge_features.size(-1) != self.edge_dim:
                raise ValueError(
                    f"edge_features width {edge_features.size(-1)} != configured "
                    f"edge_dim {self.edge_dim}."
                )
            msg_parts.append(edge_features)

        msg_input = torch.cat(msg_parts, dim=-1)  # [E, msg_input_dim]

        # Compute messages via MLP
        mlp = self.message_mlp if direction == "forward" else self.message_mlp_backward
        messages = mlp(msg_input)  # [E, hidden_dim]

        # Attention-weighted aggregation
        # Query from destination, Key from message
        Q = self.attn_query(x[dst])  # [E, hidden_dim]
        K = self.attn_key(messages)   # [E, hidden_dim]

        # Reshape for multi-head: [E, num_heads, head_dim]
        E_count = edge_index.size(1)
        Q = Q.view(E_count, self.num_heads, self.head_dim)
        K = K.view(E_count, self.num_heads, self.head_dim)
        messages_mh = messages.view(E_count, self.num_heads, self.head_dim)

        # Attention scores
        attn_scores = (Q * K).sum(dim=-1) / self.attn_scale  # [E, num_heads]

        # Softmax per destination node, per head
        flat_dst = dst.unsqueeze(1).expand(-1, self.num_heads).reshape(-1)
        flat_scores = attn_scores.reshape(-1)
        flat_attn = pyg_softmax(flat_scores, flat_dst, num_nodes=N)
        attn_weights = flat_attn.view(E_count, self.num_heads)  # [E, num_heads]

        # Weighted messages
        weighted_msgs = messages_mh * attn_weights.unsqueeze(-1)  # [E, nh, hd]
        weighted_msgs = weighted_msgs.view(E_count, self.hidden_dim)  # [E, hidden_dim]

        # Scatter-add to destination nodes
        out = scatter(
            weighted_msgs, dst, dim=0, dim_size=N, reduce="sum"
        )  # [N, hidden_dim]

        return out


# ---------- ATDL Layer (combines temporal attention + discrepancy MP) ----------

class ATDLLayer(nn.Module):
    """
    Single ATDL (Adaptive Temporal Discrepancy Learning) layer.

    Combines MultiScaleTemporalAttention and DiscrepancyAwareMessagePassing
    with a feed-forward network and residual connections.

    Architecture per layer:
        h' = MultiScaleTemporalAttention(h, edges, timestamps)
        h'' = DiscrepancyAwareMessagePassing(h', edges, edge_features)
        h_out = FFN(h'') + h''
        (with LayerNorm after each sub-layer)

    Supports gradient checkpointing for memory efficiency on RTX 3090 (24GB).

    Args:
        hidden_dim: Feature dimension.
        edge_dim: Edge feature dimension.
        temporal_attention_cfg: Config dict for MultiScaleTemporalAttention.
        discrepancy_gnn_cfg: Config dict for DiscrepancyAwareMessagePassing.
        ffn_expansion: Feed-forward hidden dim expansion factor.
        dropout: Dropout rate.
        use_checkpoint: Enable gradient checkpointing.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        edge_dim: int = 0,
        temporal_attention_cfg: Optional[Dict] = None,
        discrepancy_gnn_cfg: Optional[Dict] = None,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint

        ta_cfg = temporal_attention_cfg or {}
        dg_cfg = discrepancy_gnn_cfg or {}

        # Sub-layer 1: Multi-scale temporal attention
        self.temporal_attention = MultiScaleTemporalAttention(
            hidden_dim=hidden_dim,
            num_heads=ta_cfg.get("num_heads", 8),
            temporal_scales=ta_cfg.get("temporal_scales", [60, 300, 3600, 86400]),
            heads_per_scale=ta_cfg.get("heads_per_scale", 2),
            dropout=ta_cfg.get("dropout", 0.1),
            attention_dropout=ta_cfg.get("attention_dropout", 0.05),
            use_relative_encoding=ta_cfg.get("use_relative_encoding", True),
            temperature=ta_cfg.get("temperature", 1.0),
        )

        # Sub-layer 2: Discrepancy-aware message passing
        self.discrepancy_mp = DiscrepancyAwareMessagePassing(
            hidden_dim=hidden_dim,
            edge_dim=edge_dim,
            num_heads=dg_cfg.get("num_heads", 4),
            discrepancy_features=dg_cfg.get(
                "discrepancy_features",
                ["subtract", "element_multiply", "absolute_diff"],
            ),
            bidirectional=dg_cfg.get(
                "discrepancy_type", "bidirectional"
            ) == "bidirectional",
            residual=dg_cfg.get("residual", True),
            layer_norm=dg_cfg.get("layer_norm", True),
            dropout=dg_cfg.get("dropout", 0.15),
            message_dropout=dg_cfg.get("message_dropout", 0.1),
        )

        # Sub-layer 3: Position-wise feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * ffn_expansion, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor],
        timestamps: Tensor,
        node_timestamps: Optional[Tensor] = None,
    ) -> Tensor:
        """
        ATDL layer forward pass.

        Args:
            x: [N, hidden_dim] node features.
            edge_index: [2, E] edges.
            edge_features: [E, edge_dim] edge attributes.
            timestamps: [E] edge timestamps.
            node_timestamps: [N] optional per-node reference timestamps.

        Returns:
            out: [N, hidden_dim] updated node features.
        """
        if self.use_checkpoint and self.training:
            # Gradient checkpointing: trade compute for memory
            x = grad_checkpoint(
                self._forward_temporal_attention,
                x, edge_index, edge_features, timestamps, node_timestamps,
                use_reentrant=False,
            )
            x = grad_checkpoint(
                self._forward_discrepancy_mp,
                x, edge_index, edge_features,
                use_reentrant=False,
            )
        else:
            x = self._forward_temporal_attention(
                x, edge_index, edge_features, timestamps, node_timestamps
            )
            x = self._forward_discrepancy_mp(x, edge_index, edge_features)

        # Feed-forward with residual
        residual = x
        x = self.ffn(x)
        x = self.ffn_norm(x + residual)

        return x

    def _forward_temporal_attention(
        self, x, edge_index, edge_features, timestamps, node_timestamps
    ):
        return self.temporal_attention(
            x, edge_index, edge_features, timestamps, node_timestamps
        )

    def _forward_discrepancy_mp(self, x, edge_index, edge_features):
        return self.discrepancy_mp(x, edge_index, edge_features)


# ============================================================================
# STADPGraph: Main Model (integrates all components)
# ============================================================================

class STADPGraph(nn.Module):
    """
    STADPGraph: Strategic-Temporal-Adversary-aware Differentially Private Graph model.

    End-to-end architecture for privacy-preserving fraud detection on temporal
    transaction graphs. Integrates all three contributions:

    Pipeline:
        1. Edge sequences → SequenceEncoder (GRU) → per-node transaction embeddings
        2. Timestamps → TemporalPositionalEncoding → temporal features
        3. Concatenate + project to hidden_dim
        4. L × ATDLLayer (multi-scale temporal attention + discrepancy MP)
        5. [Training only] TNP noise injection for differential privacy
        6. Classification head → fraud probabilities

    The model is designed for federated learning:
        - encode() extracts representations without the classifier (for transfer)
        - freeze_encoder() / unfreeze_encoder() for fine-tuning strategies
        - get_model_complexity() reports stats for the paper

    Args:
        config: Configuration dictionary (from config.yaml model + privacy sections).
        node_input_dim: Input node feature dimension (auto-detected if None in config).
        edge_input_dim: Input edge feature dimension (auto-detected if None in config).
    """

    def __init__(
        self,
        config: Dict,
        node_input_dim: Optional[int] = None,
        edge_input_dim: Optional[int] = None,
        privacy_mechanism: Optional[PrivacyMechanism] = None,
    ):
        super().__init__()
        model_cfg = config.get("model", config)
        privacy_cfg = config.get("privacy", {})
        hardware_cfg = config.get("hardware", {})

        # Resolve dimensions
        proj_cfg = model_cfg.get("input_projection", {})
        self.hidden_dim = proj_cfg.get("projection_dim", 256)
        self.node_input_dim = node_input_dim or proj_cfg.get("node_input_dim", 16)
        self.edge_input_dim = edge_input_dim or proj_cfg.get("edge_input_dim", 8)

        seq_cfg = model_cfg.get("sequence_encoder", {})
        te_cfg = model_cfg.get("temporal_encoding", {})
        ta_cfg = model_cfg.get("temporal_attention", {})
        dg_cfg = model_cfg.get("discrepancy_gnn", {})
        cls_cfg = model_cfg.get("classifier", {})
        tnp_cfg = privacy_cfg.get("tnp", {})

        use_checkpoint = hardware_cfg.get("gradient_checkpointing", True)

        # ---- Component 1: Sequence Encoder ----
        self.sequence_encoder = SequenceEncoder(
            input_dim=self.edge_input_dim,
            hidden_dim=seq_cfg.get("hidden_dim", 128),
            num_layers=seq_cfg.get("num_layers", 2),
            dropout=seq_cfg.get("dropout", 0.1),
            bidirectional=seq_cfg.get("bidirectional", False),
            max_seq_length=seq_cfg.get("max_seq_length", 50),
            cache_size=seq_cfg.get("cache_size", 0),
        )
        seq_output_dim = self.sequence_encoder.output_dim

        # ---- Component 2: Temporal Positional Encoding ----
        self.temporal_encoding = TemporalPositionalEncoding(
            dim=te_cfg.get("dim", 64),
            num_frequency_bands=te_cfg.get("num_frequency_bands", 16),
            learnable=te_cfg.get("learnable", True),
            max_period=te_cfg.get("max_period", 86400.0),
            min_period=te_cfg.get("min_period", 1.0),
        )
        temporal_dim = te_cfg.get("dim", 64)

        # ---- Input Projection ----
        # Combine: node_features + sequence_embedding + temporal_encoding → hidden_dim
        combined_input_dim = self.node_input_dim + seq_output_dim + temporal_dim
        proj_dropout = proj_cfg.get("dropout", 0.1)
        self.input_projection = nn.Sequential(
            nn.Linear(combined_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            get_activation(proj_cfg.get("activation", "gelu")),
            nn.Dropout(proj_dropout),
        )

        # Edge feature projection (for message passing)
        self.edge_projection = nn.Sequential(
            nn.Linear(self.edge_input_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, self.hidden_dim // 4),
        )
        self.edge_proj_dim = self.hidden_dim // 4

        # ---- Component 3: ATDL Layers ----
        num_layers = dg_cfg.get("num_layers", 3)
        self.atdl_layers = nn.ModuleList([
            ATDLLayer(
                hidden_dim=self.hidden_dim,
                edge_dim=self.edge_proj_dim,
                temporal_attention_cfg=ta_cfg,
                discrepancy_gnn_cfg=dg_cfg,
                dropout=dg_cfg.get("dropout", 0.15),
                use_checkpoint=use_checkpoint,
            )
            for _ in range(num_layers)
        ])

        # Jumping Knowledge connection
        self.jk_mode = dg_cfg.get("jk_connection", "last")
        if self.jk_mode == "cat":
            self.jk_proj = nn.Linear(
                self.hidden_dim * (num_layers + 1), self.hidden_dim
            )
        elif self.jk_mode == "max":
            self.jk_proj = None  # Element-wise max, no extra parameters
        else:
            self.jk_proj = None  # "last" — just use final layer output

        # ---- Component 4: Privacy Mechanism ----
        # Three cases:
        #   (a) explicit instance passed in → use it (the modern interface).
        #   (b) no instance, but config has privacy.tnp.enabled=True → build a
        #       default TemporalNeighborhoodPrivacy from privacy.py (legacy
        #       compat for existing experiments).
        #   (c) neither → no DP noise applied (used by baselines/ablations).
        if privacy_mechanism is not None:
            self.privacy_mechanism = privacy_mechanism
            self.privacy_enabled = True
        elif tnp_cfg.get("enabled", False):
            self.privacy_mechanism = _DefaultTNPMechanism(
                budget=PrivacyBudget(
                    epsilon=tnp_cfg.get("epsilon_total", 1.0),
                    delta=tnp_cfg.get("delta", 1e-5),
                ),
                decay_alpha=tnp_cfg.get("decay_alpha", 0.1),
                clipping_bound_init=tnp_cfg.get("clipping_init", 1.0),
                clipping_bound_min=tnp_cfg.get("clipping_min", 0.1),
                clipping_bound_max=tnp_cfg.get("clipping_max", 10.0),
            )
            self.privacy_enabled = True
        else:
            self.privacy_mechanism = None
            self.privacy_enabled = False

        # ---- Component 5: Classification Head ----
        cls_hidden_dims = cls_cfg.get("hidden_dims", [256, 128, 64])
        cls_dropout = cls_cfg.get("dropout", 0.3)
        cls_activation = cls_cfg.get("activation", "gelu")
        output_dim = cls_cfg.get("output_dim", 2)
        use_layer_norm = cls_cfg.get("layer_norm", True)

        classifier_layers = []
        prev_dim = self.hidden_dim
        for hdim in cls_hidden_dims:
            classifier_layers.append(nn.Linear(prev_dim, hdim))
            if use_layer_norm:
                classifier_layers.append(nn.LayerNorm(hdim))
            classifier_layers.append(get_activation(cls_activation))
            classifier_layers.append(nn.Dropout(cls_dropout))
            prev_dim = hdim
        classifier_layers.append(nn.Linear(prev_dim, output_dim))
        self.classifier = nn.Sequential(*classifier_layers)

        # Initialize weights
        self._init_weights()

        mech_name = (
            type(self.privacy_mechanism).__name__ if self.privacy_enabled
            else "disabled"
        )
        logger.info(
            f"STADPGraph initialized: {count_parameters(self):,} parameters, "
            f"{num_layers} ATDL layers, hidden_dim={self.hidden_dim}, "
            f"privacy={mech_name}"
        )

    def _init_weights(self):
        """Xavier/Kaiming initialization for all linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GRU):
                for name, param in module.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        edge_sequences: Optional[Tensor] = None,
        sequence_lengths: Optional[Tensor] = None,
        node_timestamps: Optional[Tensor] = None,
        node_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """
        Full forward pass: features → ATDL layers → [TNP noise] → classification.

        Args:
            node_features: [N, node_input_dim] raw node features.
            edge_index: [2, E] directed edges.
            edge_features: [E, edge_input_dim] raw edge attributes.
            timestamps: [E] edge timestamps in seconds.
            edge_sequences: [N, max_seq_len, edge_input_dim] per-node edge seqs.
            sequence_lengths: [N] sequence lengths per node.
            node_timestamps: [N] per-node reference timestamps.
            node_ids: [N] node identifiers for sequence cache.

        Returns:
            logits: [N, output_dim] classification logits.
            info: Dictionary with privacy cost and other metadata.
        """
        N = node_features.size(0)
        # Both 'tnp_applied' and 'privacy_applied' are populated so legacy code
        # reading the old key continues to work; new code should read
        # 'privacy_applied' and 'privacy_mechanism_name'.
        info: Dict[str, Any] = {
            "privacy_cost": 0.0,
            "tnp_applied": False,
            "privacy_applied": False,
            "privacy_mechanism_name": None,
        }

        # ---- Encode edge sequences ----
        if edge_sequences is not None and sequence_lengths is not None:
            seq_embed = self.sequence_encoder(
                edge_sequences, sequence_lengths, node_ids
            )  # [N, seq_output_dim]
        else:
            seq_embed = torch.zeros(
                N, self.sequence_encoder.output_dim, device=node_features.device
            )

        # ---- Temporal positional encoding ----
        if node_timestamps is not None:
            temporal_embed = self.temporal_encoding(
                node_timestamps
            )  # [N, temporal_dim]
        else:
            # Use mean of incident edge timestamps per node
            mean_ts = scatter(
                timestamps, edge_index[1], dim=0, dim_size=N, reduce="mean"
            )
            temporal_embed = self.temporal_encoding(mean_ts)

        # ---- Input projection ----
        combined = torch.cat(
            [node_features, seq_embed, temporal_embed], dim=-1
        )
        h = self.input_projection(combined)  # [N, hidden_dim]

        # ---- Project edge features ----
        edge_proj = self.edge_projection(edge_features)  # [E, edge_proj_dim]

        # ---- ATDL layers ----
        layer_outputs = [h]
        for layer in self.atdl_layers:
            h = layer(h, edge_index, edge_proj, timestamps, node_timestamps)
            layer_outputs.append(h)

        # ---- Jumping Knowledge ----
        if self.jk_mode == "cat":
            h = self.jk_proj(torch.cat(layer_outputs, dim=-1))
        elif self.jk_mode == "max":
            h = torch.stack(layer_outputs, dim=0).max(dim=0)[0]
        # else: "last" — h is already the final layer output

        # ---- Privacy noise injection (training only) ----
        # The mechanism's lifecycle (start_round / step_accounting) is driven
        # by the outer federated trainer; here we just *use* the current
        # round's parameters. For RandomizedTemporalPrivacy this means
        # whichever α was sampled at start_round; for BoundedTemporalPrivacy
        # this means the sensitivity cap is applied inside compute_sensitivity.
        if self.privacy_mechanism is not None and self.training:
            sensitivities = self.privacy_mechanism.compute_sensitivity(
                edge_index=edge_index,
                timestamps=timestamps,
                target_time=timestamps.max(),
                num_nodes=N,
            )
            noise_scales = self.privacy_mechanism.calibrate_noise(sensitivities)
            h = self.privacy_mechanism.apply_noise(
                h, noise_scales, training=True,
            )
            # Diagnostics surfaced to the trainer / logging.
            info["privacy_cost"] = self.privacy_mechanism.cumulative_epsilon
            info["tnp_applied"] = True              # legacy key
            info["privacy_applied"] = True
            info["privacy_mechanism_name"] = type(self.privacy_mechanism).__name__
            info["mean_sensitivity"] = sensitivities.mean().item()
            info["mean_noise_scale"] = noise_scales.mean().item()
            info["max_sensitivity"] = sensitivities.max().item()
            info["max_noise_scale"] = noise_scales.max().item()

        # ---- Classification ----
        logits = self.classifier(h)  # [N, output_dim]

        return logits, info

    def encode(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        edge_sequences: Optional[Tensor] = None,
        sequence_lengths: Optional[Tensor] = None,
        node_timestamps: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Feature extraction only (no classifier, no TNP noise).
        Used in federated learning for extracting transferable representations.

        Returns:
            h: [N, hidden_dim] node embeddings.
        """
        N = node_features.size(0)

        if edge_sequences is not None and sequence_lengths is not None:
            seq_embed = self.sequence_encoder(edge_sequences, sequence_lengths)
        else:
            seq_embed = torch.zeros(
                N, self.sequence_encoder.output_dim,
                device=node_features.device,
            )

        if node_timestamps is not None:
            temporal_embed = self.temporal_encoding(node_timestamps)
        else:
            mean_ts = scatter(
                timestamps, edge_index[1], dim=0, dim_size=N, reduce="mean"
            )
            temporal_embed = self.temporal_encoding(mean_ts)

        combined = torch.cat(
            [node_features, seq_embed, temporal_embed], dim=-1
        )
        h = self.input_projection(combined)

        edge_proj = self.edge_projection(edge_features)

        for layer in self.atdl_layers:
            h = layer(h, edge_index, edge_proj, timestamps, node_timestamps)

        return h

    def get_model_complexity(self) -> Dict[str, Union[int, float]]:
        """
        Report model complexity for the paper.

        Returns:
            Dictionary with parameter count, estimated FLOPs, and memory.
        """
        total_params = count_parameters(self)
        # Estimate memory (fp32): params * 4 bytes
        memory_mb = total_params * 4 / (1024 ** 2)
        # Breakdown by component
        breakdown = {
            "sequence_encoder": count_parameters(self.sequence_encoder),
            "temporal_encoding": count_parameters(self.temporal_encoding),
            "input_projection": count_parameters(self.input_projection),
            "edge_projection": count_parameters(self.edge_projection),
            "atdl_layers": count_parameters(self.atdl_layers),
            "classifier": count_parameters(self.classifier),
        }
        return {
            "total_params": total_params,
            "memory_mb_fp32": round(memory_mb, 2),
            "memory_mb_fp16": round(memory_mb / 2, 2),
            "breakdown": breakdown,
        }

    def freeze_encoder(self) -> None:
        """Freeze all layers except classifier (for federated fine-tuning)."""
        for name, param in self.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        logger.info("Encoder frozen. Only classifier is trainable.")

    def unfreeze_encoder(self) -> None:
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("All parameters unfrozen.")


# ============================================================================
# Baseline Models (for fair comparison experiments)
# ============================================================================

class TGNBaseline(nn.Module):
    """
    Temporal Graph Network baseline (Rossi et al., 2020).

    Simplified TGN implementation for federated fraud detection comparison.
    Implements memory module with GRU updater and graph attention embedding.

    This is NOT claimed as a contribution — it serves as a temporal baseline
    to demonstrate ATDL's advantages (addresses Reviewer 2 D5).

    Args:
        node_dim: Input node feature dimension.
        edge_dim: Input edge feature dimension.
        memory_dim: Memory vector dimension per node.
        time_dim: Temporal encoding dimension.
        hidden_dim: Hidden layer dimension.
        num_heads: Attention heads.
        num_layers: Number of graph attention layers.
        output_dim: Classification output dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 8,
        memory_dim: int = 256,
        time_dim: int = 64,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        output_dim: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.memory_dim = memory_dim
        self.hidden_dim = hidden_dim

        # Temporal encoding
        self.time_enc = TemporalPositionalEncoding(dim=time_dim)

        # Memory module: GRU updater
        msg_dim = node_dim + edge_dim + time_dim
        self.memory_updater = nn.GRUCell(msg_dim, memory_dim)

        # Message function
        self.message_fn = nn.Sequential(
            nn.Linear(node_dim + edge_dim + time_dim, msg_dim),
            nn.GELU(),
        )

        # Graph attention embedding layers
        self.embedding_layers = nn.ModuleList()
        in_dim = memory_dim + node_dim
        for _ in range(num_layers):
            self.embedding_layers.append(
                nn.MultiheadAttention(
                    embed_dim=hidden_dim if _ > 0 else in_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
            )

        # Projection layers to normalize dimensions between attention layers
        self.proj_layers = nn.ModuleList()
        self.proj_layers.append(nn.Linear(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.proj_layers.append(nn.Linear(hidden_dim, hidden_dim))

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

        # Node memories (initialized to zero, updated during forward)
        self._memory = None
        self._last_update = None

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        **kwargs,
    ) -> Tuple[Tensor, Dict]:
        """TGN forward pass."""
        N = node_features.size(0)
        device = node_features.device

        # Initialize memory if needed
        if self._memory is None or self._memory.size(0) != N:
            self._memory = torch.zeros(N, self.memory_dim, device=device)
            self._last_update = torch.zeros(N, device=device)

        # Compute temporal encodings for edges
        src, dst = edge_index
        time_enc = self.time_enc(timestamps)  # [E, time_dim]

        # Compute messages: combine source features, edge features, time enc
        src_feat = node_features[src]  # [E, node_dim]
        msg_input = torch.cat([src_feat, edge_features, time_enc], dim=-1)
        messages = self.message_fn(msg_input)  # [E, msg_dim]

        # Aggregate messages per destination (mean)
        agg_messages = scatter(
            messages, dst, dim=0, dim_size=N, reduce="mean"
        )  # [N, msg_dim]

        # Update memory with GRU
        self._memory = self.memory_updater(agg_messages, self._memory)

        # Embedding: concatenate memory with node features
        h = torch.cat(
            [self._memory, node_features], dim=-1
        )  # [N, memory_dim + node_dim]

        # Apply graph attention layers
        for i, (attn_layer, proj, norm) in enumerate(
            zip(self.embedding_layers, self.proj_layers, self.layer_norms)
        ):
            h = proj(h)  # Project to hidden_dim
            # Self-attention (simplified: treat all nodes as a sequence)
            h_attn = h.unsqueeze(0)  # [1, N, hidden_dim] as batch
            h_out, _ = attn_layer(h_attn, h_attn, h_attn)
            h = norm(h_out.squeeze(0) + h)

        logits = self.classifier(h)
        return logits, {"privacy_cost": 0.0}

    def reset_memory(self):
        """Reset node memories (call between epochs/evaluations)."""
        self._memory = None
        self._last_update = None


class TGATBaseline(nn.Module):
    """
    Temporal Graph Attention Network baseline (Xu et al., 2020).

    Implements temporal attention with time encoding as attention bias.
    Simplified for federated fraud detection comparison.

    Args:
        node_dim: Input node feature dimension.
        edge_dim: Input edge feature dimension.
        time_dim: Temporal encoding dimension.
        hidden_dim: Hidden dimension.
        num_heads: Attention heads.
        num_layers: Number of layers.
        output_dim: Output dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 8,
        time_dim: int = 64,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        output_dim: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Temporal encoding
        self.time_enc = TemporalPositionalEncoding(dim=time_dim)

        # Input projection
        self.input_proj = nn.Linear(node_dim + time_dim, hidden_dim)

        # Edge feature projection
        self.edge_proj = nn.Linear(edge_dim + time_dim, hidden_dim)

        # Temporal attention layers
        self.attn_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for _ in range(num_layers):
            self.attn_layers.append(
                nn.MultiheadAttention(
                    hidden_dim, num_heads, dropout=dropout, batch_first=True
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.ffns.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(dropout),
            ))

        self.final_norm = nn.LayerNorm(hidden_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        node_timestamps: Optional[Tensor] = None,
        **kwargs,
    ) -> Tuple[Tensor, Dict]:
        """TGAT forward pass."""
        N = node_features.size(0)

        # Temporal encoding for nodes
        if node_timestamps is not None:
            node_time_enc = self.time_enc(node_timestamps)
        else:
            mean_ts = scatter(
                timestamps, edge_index[1], dim=0, dim_size=N, reduce="mean"
            )
            node_time_enc = self.time_enc(mean_ts)

        # Input projection
        h = self.input_proj(
            torch.cat([node_features, node_time_enc], dim=-1)
        )

        # Apply temporal attention layers (simplified as self-attention)
        for attn, norm, ffn in zip(
            self.attn_layers, self.norms, self.ffns
        ):
            h_attn = h.unsqueeze(0)
            h_out, _ = attn(h_attn, h_attn, h_attn)
            h = norm(h_out.squeeze(0) + h)
            h = norm(ffn(h) + h)

        h = self.final_norm(h)
        logits = self.classifier(h)
        return logits, {"privacy_cost": 0.0}


class StandardGNNBaseline(nn.Module):
    """
    Standard GNN baseline without temporal or discrepancy components.

    Implements GCN, GAT, or GraphSAGE variants for ablation comparison.
    Demonstrates the value of ATDL's temporal and discrepancy innovations.

    Args:
        node_dim: Input node feature dimension.
        edge_dim: Input edge feature dimension.
        hidden_dim: Hidden dimension.
        num_layers: Number of GNN layers.
        gnn_type: "gcn", "gat", or "graphsage".
        num_heads: Attention heads (GAT only).
        output_dim: Classification output dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 8,
        hidden_dim: int = 256,
        num_layers: int = 3,
        gnn_type: str = "gcn",
        num_heads: int = 4,
        output_dim: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.gnn_type = gnn_type
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Input projection
        self.input_proj = nn.Linear(node_dim, hidden_dim)

        # GNN layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            if gnn_type == "gcn":
                self.convs.append(GCNConvSimple(hidden_dim, hidden_dim))
            elif gnn_type == "gat":
                self.convs.append(
                    GATConvSimple(
                        hidden_dim, hidden_dim, heads=num_heads, dropout=dropout
                    )
                )
            elif gnn_type == "graphsage":
                self.convs.append(SAGEConvSimple(hidden_dim, hidden_dim))
            else:
                raise ValueError(f"Unknown GNN type: {gnn_type}")
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor = None,
        timestamps: Tensor = None,
        **kwargs,
    ) -> Tuple[Tensor, Dict]:
        """Standard GNN forward."""
        h = self.input_proj(node_features)

        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index)
            h = norm(F.gelu(h_new) + h)
            h = self.dropout(h)

        logits = self.classifier(h)
        return logits, {"privacy_cost": 0.0}


# ---------- Simple GNN Convolution Layers (for baselines) ----------

class GCNConvSimple(MessagePassing):
    """Simplified GCN convolution for baseline."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(aggr="add")
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = self.linear(x)
        # Simple degree normalization
        row, col = edge_index
        deg = scatter(
            torch.ones(row.size(0), device=x.device),
            col, dim=0, dim_size=x.size(0), reduce="sum",
        ).clamp(min=1)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        out = self.propagate(edge_index, x=x, norm=norm)
        return out + self.bias

    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        return norm.unsqueeze(-1) * x_j


class GATConvSimple(MessagePassing):
    """Simplified GAT convolution for baseline."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__(aggr="add")
        self.heads = heads
        self.head_dim = out_dim // heads
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.randn(1, heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.randn(1, heads, self.head_dim))
        self.dropout = nn.Dropout(dropout)
        self.proj = (
            nn.Linear(out_dim, out_dim)
            if out_dim != in_dim
            else nn.Identity()
        )
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        N = x.size(0)
        x = self.linear(x).view(N, self.heads, self.head_dim)
        src, dst = edge_index

        # Attention scores
        alpha_src = (x[src] * self.attn_src).sum(dim=-1)  # [E, heads]
        alpha_dst = (x[dst] * self.attn_dst).sum(dim=-1)  # [E, heads]
        alpha = F.leaky_relu(alpha_src + alpha_dst, 0.2)

        # Softmax per destination
        flat_dst = dst.unsqueeze(1).expand(-1, self.heads).reshape(-1)
        flat_alpha = alpha.reshape(-1)
        attn = pyg_softmax(flat_alpha, flat_dst, num_nodes=N).view(
            -1, self.heads
        )
        attn = self.dropout(attn)

        # Aggregate
        out = x[src] * attn.unsqueeze(-1)  # [E, heads, head_dim]
        out = scatter(
            out.view(-1, self.heads * self.head_dim),
            dst, dim=0, dim_size=N, reduce="sum",
        )
        return self.proj(out)


class SAGEConvSimple(MessagePassing):
    """Simplified GraphSAGE convolution for baseline."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(aggr="mean")
        self.linear_self = nn.Linear(in_dim, out_dim, bias=False)
        self.linear_neigh = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        neigh = self.propagate(edge_index, x=x)
        out = self.linear_self(x) + self.linear_neigh(neigh) + self.bias
        return out

    def message(self, x_j: Tensor) -> Tensor:
        return x_j


# ============================================================================
# Model Factory
# ============================================================================

def build_model(
    config: Dict,
    node_input_dim: int,
    edge_input_dim: int,
    model_name: Optional[str] = None,
    privacy_mechanism: Optional[PrivacyMechanism] = None,
) -> nn.Module:
    """
    Build a model by name from config.

    Args:
        config: Full configuration dictionary.
        node_input_dim: Node feature dimension.
        edge_input_dim: Edge feature dimension.
        model_name: Model to build. If None, builds STADPGraph.
            Options: "stadpgraph", "tgn", "tgat", "gcn", "gat", "graphsage"
        privacy_mechanism: Optional pre-constructed PrivacyMechanism to use.
            Only consumed by STADPGraph; baseline models ignore it (they do not
            inject DP noise in this codebase — DP comparisons are done by
            running STADPGraph under each mechanism).

    Returns:
        Instantiated model.
    """
    name = (
        model_name or config.get("model", {}).get("name", "STADPGraph")
    ).lower()
    hidden_dim = config.get("baselines", {}).get("shared", {}).get(
        "hidden_dim", 256
    )
    num_layers = config.get("baselines", {}).get("shared", {}).get(
        "num_layers", 3
    )
    dropout = config.get("baselines", {}).get("shared", {}).get(
        "dropout", 0.15
    )
    output_dim = config.get("model", {}).get("classifier", {}).get(
        "output_dim", 2
    )

    if name == "stadpgraph":
        return STADPGraph(
            config,
            node_input_dim=node_input_dim,
            edge_input_dim=edge_input_dim,
            privacy_mechanism=privacy_mechanism,
        )

    elif name == "tgn":
        tgn_cfg = config.get("baselines", {}).get("tgn", {})
        return TGNBaseline(
            node_dim=node_input_dim,
            edge_dim=edge_input_dim,
            memory_dim=tgn_cfg.get("memory_dim", hidden_dim),
            time_dim=tgn_cfg.get("time_dim", 64),
            hidden_dim=hidden_dim,
            num_heads=tgn_cfg.get("num_heads", 4),
            num_layers=num_layers,
            output_dim=output_dim,
            dropout=dropout,
        )

    elif name == "tgat":
        tgat_cfg = config.get("baselines", {}).get("tgat", {})
        return TGATBaseline(
            node_dim=node_input_dim,
            edge_dim=edge_input_dim,
            time_dim=tgat_cfg.get("time_encoding_dim", 64),
            hidden_dim=hidden_dim,
            num_heads=tgat_cfg.get("num_heads", 4),
            num_layers=num_layers,
            output_dim=output_dim,
            dropout=dropout,
        )

    elif name in ("gcn", "gat", "graphsage"):
        return StandardGNNBaseline(
            node_dim=node_input_dim,
            edge_dim=edge_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            gnn_type=name,
            num_heads=4,
            output_dim=output_dim,
            dropout=dropout,
        )

    else:
        raise ValueError(
            f"Unknown model: {name}. Choose from: "
            f"stadpgraph, tgn, tgat, gcn, gat, graphsage"
        )


# ============================================================================
# Backward-compatibility shim: experiments.py imports ModelFactory
# ============================================================================

class ModelFactory:
    """Backward-compatibility wrapper around :func:`build_model`.

    The existing ``experiments.py`` was written against an older API that
    exposed ``ModelFactory.create_model(config, model_type)`` with feature
    dimensions inferred from the config. We preserve that interface here
    so the refactor lands without breaking dependent code; new code should
    call :func:`build_model` directly with explicit dimensions.
    """

    @staticmethod
    def create_model(
        config: Dict,
        model_type: str = "stadpgraph",
        node_input_dim: Optional[int] = None,
        edge_input_dim: Optional[int] = None,
        privacy_mechanism: Optional[PrivacyMechanism] = None,
    ) -> nn.Module:
        # Dimensions: explicit args > config['model']['input_projection'] > fallback
        proj_cfg = config.get("model", {}).get("input_projection", {})
        n_dim = node_input_dim or proj_cfg.get("node_input_dim", 16)
        e_dim = edge_input_dim or proj_cfg.get("edge_input_dim", 8)
        return build_model(
            config=config,
            node_input_dim=n_dim,
            edge_input_dim=e_dim,
            model_name=model_type,
            privacy_mechanism=privacy_mechanism,
        )
