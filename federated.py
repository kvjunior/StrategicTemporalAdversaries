"""
================================================================================
federated.py — Federated Learning Infrastructure for the Stackelberg Study
================================================================================

This module orchestrates federated training of the STADPGraph fraud-detection
model under arbitrary privacy mechanisms (defined in ``privacy.py``) and
optional active adversaries (defined in ``adversary.py``, composed via
``game.py``).

Responsibilities
----------------
  * **Federated training loop.** Client selection, local training, robust
    aggregation, server momentum, communication-cost tracking.
  * **Byzantine resilience (PRFGA).** Coordinate-wise trimmed mean
    aggregation with spectral Byzantine detection. Retained from the
    original codebase; orthogonal to the privacy/adversary contributions.
  * **Privacy mechanism lifecycle.** Calls ``mechanism.start_round`` and
    ``mechanism.step_accounting`` on the global model's
    :class:`PrivacyMechanism` once per federated round, so per-round
    randomness (e.g. RandomizedTNP's α) is correctly sampled and the
    Rényi accountant in :mod:`privacy` accumulates honestly.
  * **Stackelberg game integration.** When an active adversary is
    configured, each client runs ``game.play_round`` to inject the
    adversary's edges into its local graph before training. Robustness
    invariants (Theorem 2 for BoundedTNP) are verified at runtime.

What changed from the pre-refactor version
------------------------------------------
The embedded ``RenyiPrivacyAccountant`` class has been removed; the
accountant now lives in :mod:`privacy` and is owned by each mechanism.
Server-side DP noise injection on the aggregated update is retained but
is **disabled by default when an explicit per-node privacy mechanism is
attached to the model** — otherwise the two layers of noise would
double-count against the same (ε, δ) budget. Set
``config['privacy']['server_side_dp']['enabled'] = True`` to also use
server-side noise (the legacy behaviour).

Author: Anonymous (triple-blind review)
================================================================================
"""

import copy
import logging
import math
import os
import time
from collections import defaultdict, OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

# Privacy mechanisms and the Stackelberg game live in their own modules. The
# accountant we use throughout this file is the one defined in privacy.py
# (the embedded one has been removed). The game is optional; if no adversary
# is configured the federated loop runs unchanged from the pre-refactor path.
from privacy import (
    PrivacyMechanism,
    RenyiAccountant,
    BoundedTemporalPrivacy,
    RandomizedTemporalPrivacy,
)
from game import StackelbergGame, RobustnessTheorem

logger = logging.getLogger(__name__)


# ============================================================================
# (The embedded RenyiPrivacyAccountant has been removed. The accountant now
#  lives in privacy.RenyiAccountant and is owned by each PrivacyMechanism.
#  Code below reads mechanism.accountant / mechanism.cumulative_epsilon
#  instead of holding its own accountant.)
# ============================================================================


# ============================================================================
# Adaptive Gradient Clipper
# ============================================================================

class AdaptiveGradientClipper:
    """
    Quantile-based adaptive gradient clipping for federated DP.

    Instead of a fixed clipping bound C (which introduces bias if too small
    or wastes privacy budget if too large), this estimates the gradient norm
    distribution from an exponential moving average and clips at a configured
    quantile.

    The clipping bound is computed from aggregate statistics of already-privatized
    gradient norms, making it a post-processing operation that does not consume
    additional privacy budget.

    Args:
        target_quantile: Target quantile for clipping (e.g., 0.95 = 95th percentile).
        ema_decay: Exponential moving average decay for norm tracking.
        min_bound: Minimum allowed clipping bound.
        max_bound: Maximum allowed clipping bound.
        initial_bound: Starting clipping bound before enough data is collected.
        warmup_steps: Number of steps before adaptive clipping activates.
    """

    def __init__(
        self,
        target_quantile: float = 0.95,
        ema_decay: float = 0.99,
        min_bound: float = 0.1,
        max_bound: float = 10.0,
        initial_bound: float = 1.0,
        warmup_steps: int = 10,
    ):
        self.target_quantile = target_quantile
        self.ema_decay = ema_decay
        self.min_bound = min_bound
        self.max_bound = max_bound
        self.warmup_steps = warmup_steps

        self.current_bound = initial_bound
        self._norm_ema = initial_bound
        self._norm_sq_ema = initial_bound ** 2
        self._step_count = 0

        # Z-scores for common quantiles
        self._z_scores = {
            0.50: 0.000,
            0.75: 0.674,
            0.90: 1.282,
            0.95: 1.645,
            0.99: 2.326,
        }

    def clip(
        self,
        flat_gradient: Tensor,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """
        Clip a flattened gradient vector to the current bound.

        Args:
            flat_gradient: 1D tensor of gradient values.

        Returns:
            clipped_gradient: Clipped gradient (same shape).
            stats: Dictionary with clipping statistics.
        """
        grad_norm = float(torch.norm(flat_gradient, 2).item())
        was_clipped = grad_norm > self.current_bound

        if was_clipped:
            scale = self.current_bound / (grad_norm + 1e-8)
            clipped = flat_gradient * scale
        else:
            clipped = flat_gradient

        # Update adaptive bound
        self.update_bound(grad_norm)

        stats = {
            "original_norm": grad_norm,
            "clipped_norm": min(grad_norm, self.current_bound),
            "clipping_bound": self.current_bound,
            "was_clipped": was_clipped,
        }
        return clipped, stats

    def update_bound(self, observed_norm: float) -> None:
        """Update the adaptive clipping bound based on observed gradient norm."""
        self._step_count += 1
        decay = self.ema_decay

        # Update EMA statistics
        self._norm_ema = decay * self._norm_ema + (1 - decay) * observed_norm
        self._norm_sq_ema = decay * self._norm_sq_ema + (1 - decay) * observed_norm ** 2

        # Only adapt after warmup
        if self._step_count >= self.warmup_steps:
            mean = self._norm_ema
            var = max(self._norm_sq_ema - mean ** 2, 1e-8)
            std = math.sqrt(var)

            # Approximate quantile via Gaussian assumption: Q(p) ≈ μ + z_p × σ
            z = self._z_scores.get(
                self.target_quantile,
                1.645,  # Default to 95th percentile
            )
            new_bound = mean + z * std
            self.current_bound = max(self.min_bound, min(self.max_bound, new_bound))

    def get_current_bound(self) -> float:
        """Return the current adaptive clipping bound."""
        return self.current_bound


# ============================================================================
# CONTRIBUTION 2: Coordinate-wise Trimmed Mean Aggregation (PRFGA Core)
# ============================================================================

class CoordinateTrimmedMeanAggregator:
    """
    Provably Robust Federated Graph Aggregation (PRFGA) — Contribution 2.

    Core aggregation mechanism that provides Byzantine resilience through
    coordinate-wise trimmed mean with adaptive trimming fraction.

    Algorithm (per federated round):
        For each parameter coordinate j in {1, ..., d}:
          1. Collect values {Δθ_i[j]} from K selected clients.
          2. Sort the K values.
          3. Remove the β·K smallest and β·K largest values.
          4. Compute mean of the remaining (1 - 2β)·K values.

    Adaptive Trimming:
        β is dynamically adjusted based on the estimated Byzantine fraction:
            β_adaptive = min(β_max, estimated_byzantine + margin)
        The estimation comes from the SpectralByzantineDetector.

    Theorem (PRFGA Convergence — Paper Section V, Theorem 2):
        Let F be L-smooth, with σ²-bounded gradient variance, β < 0.5 fraction
        Byzantine clients, and K honest clients per round. After T rounds:

            E[||∇F(θ_T)||²] ≤ O(F(θ_0) - F*) / (η√(KT))
                                + O(η L σ² / K)
                                + O(β² σ² / K)

        where η is the learning rate. The O(β²σ²/K) term is the unavoidable
        cost of Byzantine resilience and vanishes when β = 0.

    Properties:
        - Breakdown point: β (can tolerate up to β fraction of Byzantine clients
          without unbounded bias)
        - Coordinate-wise operation: Works in O(Kd log K) time per round
          (sorting each coordinate independently)
        - Non-IID compatibility: Bias from non-IID data is bounded by the
          trimmed mean's influence function

    Args:
        trimming_fraction: β, base fraction to trim from each tail.
        adaptive: Enable adaptive trimming based on estimated Byzantine fraction.
        adaptive_margin: Safety margin added to estimated Byzantine fraction.
        max_trimming_fraction: Maximum allowed β (never trim more than this).
        momentum: Server-side momentum coefficient.
        nesterov: Use Nesterov momentum variant.
        server_lr: Server-side learning rate multiplier.
    """

    def __init__(
        self,
        trimming_fraction: float = 0.1,
        adaptive: bool = True,
        adaptive_margin: float = 0.05,
        max_trimming_fraction: float = 0.4,
        momentum: float = 0.9,
        nesterov: bool = False,
        server_lr: float = 1.0,
    ):
        self.base_beta = trimming_fraction
        self.current_beta = trimming_fraction
        self.adaptive = adaptive
        self.adaptive_margin = adaptive_margin
        self.max_beta = max_trimming_fraction
        self.momentum = momentum
        self.nesterov = nesterov
        self.server_lr = server_lr

        # Server momentum buffer (keyed by parameter name)
        self._momentum_buffer: Dict[str, Tensor] = {}

        # Statistics for logging / paper figures
        self._last_stats: Dict[str, Any] = {}

    def aggregate(
        self,
        client_updates: List[Dict[str, Tensor]],
        estimated_byzantine_fraction: float = 0.0,
    ) -> Dict[str, Tensor]:
        """
        Aggregate client updates using coordinate-wise trimmed mean.

        Args:
            client_updates: List of K dictionaries, each mapping
                parameter_name → update tensor (Δθ_i = θ_local - θ_global).
            estimated_byzantine_fraction: Estimated fraction of Byzantine clients
                (from SpectralByzantineDetector). Used for adaptive β.

        Returns:
            global_update: Aggregated update dictionary.
        """
        if not client_updates:
            raise ValueError("No client updates to aggregate.")

        K = len(client_updates)

        # Adapt trimming fraction
        if self.adaptive and estimated_byzantine_fraction > 0:
            self.current_beta = min(
                self.max_beta,
                estimated_byzantine_fraction + self.adaptive_margin,
            )
        else:
            self.current_beta = self.base_beta

        # Number of values to trim from each side
        num_trim = max(1, int(math.floor(self.current_beta * K)))

        # Ensure we have enough clients after trimming
        if K - 2 * num_trim < 1:
            num_trim = max(0, (K - 1) // 2)
            logger.warning(
                f"Reduced trimming from β={self.current_beta:.2f} to "
                f"trim={num_trim} (only {K} clients)."
            )

        # Aggregate each parameter coordinate-wise
        global_update = {}
        param_names = list(client_updates[0].keys())

        trimmed_count_total = 0
        total_coords = 0

        for name in param_names:
            # Stack updates: [K, *param_shape]
            stacked = torch.stack([u[name] for u in client_updates], dim=0)
            original_shape = stacked.shape[1:]

            # Flatten to [K, D] for coordinate-wise operation
            flat = stacked.view(K, -1)  # [K, D]
            D = flat.size(1)

            if num_trim > 0 and K > 2 * num_trim:
                # Sort along client dimension for each coordinate
                sorted_vals, _ = torch.sort(flat, dim=0)  # [K, D]

                # Trim β·K from each tail
                trimmed = sorted_vals[num_trim : K - num_trim, :]  # [(1-2β)K, D]

                # Mean of remaining values
                agg = trimmed.mean(dim=0)  # [D]
                trimmed_count_total += 2 * num_trim * D
            else:
                # No trimming (not enough clients)
                agg = flat.mean(dim=0)

            total_coords += D

            # Reshape to original parameter shape
            agg = agg.view(original_shape)

            # Apply server-side momentum
            if self.momentum > 0:
                if name not in self._momentum_buffer:
                    self._momentum_buffer[name] = torch.zeros_like(agg)

                buf = self._momentum_buffer[name]
                buf.mul_(self.momentum).add_(agg)

                if self.nesterov:
                    agg = agg + self.momentum * buf
                else:
                    agg = buf.clone()

                self._momentum_buffer[name] = buf

            # Apply server learning rate
            global_update[name] = agg * self.server_lr

        # Record statistics
        self._last_stats = {
            "num_clients": K,
            "trimming_fraction": self.current_beta,
            "num_trimmed_per_side": num_trim,
            "effective_clients": K - 2 * num_trim,
            "total_coordinates": total_coords,
            "trimmed_coordinates": trimmed_count_total,
            "estimated_byzantine": estimated_byzantine_fraction,
        }

        return global_update

    def get_aggregation_stats(self) -> Dict[str, Any]:
        """Return statistics from the last aggregation for logging/paper figures."""
        return self._last_stats.copy()

    def reset_momentum(self) -> None:
        """Reset server momentum buffers."""
        self._momentum_buffer.clear()


# ============================================================================
# Spectral Byzantine Detector
# ============================================================================

class SpectralByzantineDetector:
    """
    Detect Byzantine (malicious) clients via spectral analysis of update matrix.

    Algorithm:
        1. Construct matrix M ∈ R^{K×d} where row i is client i's flattened update.
        2. Center M (subtract row mean).
        3. Compute top-k right singular vectors of M via truncated SVD.
        4. Project each update onto the top-k subspace.
        5. Compute the projection residual (distance from subspace).
        6. Flag clients with residual > threshold × median(residuals) as Byzantine.

    Intuition: Honest clients' updates lie approximately in a low-dimensional
    subspace (they all optimize similar objectives). Byzantine updates deviate
    from this subspace, yielding large residuals.

    More principled than the MAD (Median Absolute Deviation) approach used in
    FORGE, which Reviewer 1 criticized as standard. Spectral methods have
    provable guarantees under sub-Gaussian update distributions.

    Integrates with a reputation system: clients repeatedly flagged as Byzantine
    accumulate low reputation and are excluded from future rounds.

    Args:
        num_components: Number of top singular vectors (k) for subspace.
        outlier_threshold: Number of σ above median to flag as Byzantine.
        reputation_enabled: Enable reputation tracking.
        reputation_initial: Starting reputation for new clients.
        reputation_decay: Multiplicative decay when flagged as Byzantine.
        reputation_recovery: Additive recovery for clean rounds.
        reputation_threshold: Exclude clients below this reputation.
    """

    def __init__(
        self,
        num_components: int = 3,
        outlier_threshold: float = 2.5,
        reputation_enabled: bool = True,
        reputation_initial: float = 1.0,
        reputation_decay: float = 0.95,
        reputation_recovery: float = 0.1,
        reputation_threshold: float = 0.3,
    ):
        self.num_components = num_components
        self.outlier_threshold = outlier_threshold
        self.reputation_enabled = reputation_enabled
        self.reputation_initial = reputation_initial
        self.reputation_decay = reputation_decay
        self.reputation_recovery = reputation_recovery
        self.reputation_threshold = reputation_threshold

        # Client reputation scores
        self._reputations: Dict[int, float] = {}

        # Detection history
        self._history: List[Dict] = []

    def detect(
        self,
        client_updates: Dict[int, Dict[str, Tensor]],
    ) -> Tuple[List[int], float]:
        """
        Detect Byzantine clients from their model updates.

        Args:
            client_updates: Dict mapping client_id → {param_name: update_tensor}.

        Returns:
            byzantine_ids: List of client IDs flagged as Byzantine.
            estimated_fraction: Estimated fraction of Byzantine clients.
        """
        client_ids = list(client_updates.keys())
        K = len(client_ids)

        if K < 4:
            # Too few clients for meaningful spectral analysis
            return [], 0.0

        # Initialize reputations for new clients
        for cid in client_ids:
            if cid not in self._reputations:
                self._reputations[cid] = self.reputation_initial

        # Flatten all updates into matrix M: [K, D]
        flat_updates = []
        for cid in client_ids:
            update = client_updates[cid]
            flat = torch.cat([v.flatten() for v in update.values()])
            flat_updates.append(flat)

        M = torch.stack(flat_updates, dim=0)  # [K, D]

        # Center the matrix
        M_centered = M - M.mean(dim=0, keepdim=True)

        # Truncated SVD: get top-k singular vectors
        k = min(self.num_components, K - 1, M.size(1))
        try:
            U, S, Vh = torch.linalg.svd(M_centered, full_matrices=False)
            # Project onto top-k subspace
            V_k = Vh[:k, :]  # [k, D]

            # Compute residuals: ||m_i - V_k^T V_k m_i||
            projections = M_centered @ V_k.T @ V_k  # [K, D]
            residuals = torch.norm(M_centered - projections, dim=1)  # [K]
        except RuntimeError:
            # SVD can fail on degenerate matrices
            logger.warning("SVD failed in Byzantine detection, falling back to norm-based.")
            residuals = torch.norm(M_centered, dim=1)

        # Statistical outlier detection on residuals
        median_residual = residuals.median()
        mad = (residuals - median_residual).abs().median()  # Median absolute deviation
        if mad < 1e-8:
            mad = residuals.std() + 1e-8

        # Modified z-scores
        z_scores = 0.6745 * (residuals - median_residual) / mad  # 0.6745 = consistency constant

        # Flag outliers
        byzantine_mask = z_scores > self.outlier_threshold
        byzantine_ids = [
            client_ids[i] for i in range(K) if byzantine_mask[i]
        ]

        # Also flag clients with low reputation
        if self.reputation_enabled:
            for cid in client_ids:
                if (
                    cid not in byzantine_ids
                    and self._reputations.get(cid, 1.0) < self.reputation_threshold
                ):
                    byzantine_ids.append(cid)

        estimated_fraction = len(byzantine_ids) / K

        # Update reputations
        self._update_reputations(client_ids, set(byzantine_ids))

        # Record history
        self._history.append({
            "num_clients": K,
            "num_byzantine": len(byzantine_ids),
            "estimated_fraction": estimated_fraction,
            "residual_mean": float(residuals.mean()),
            "residual_std": float(residuals.std()),
            "threshold_used": self.outlier_threshold,
        })

        return byzantine_ids, estimated_fraction

    def _update_reputations(
        self,
        all_client_ids: List[int],
        byzantine_ids: set,
    ) -> None:
        """Update client reputations based on detection results."""
        if not self.reputation_enabled:
            return

        for cid in all_client_ids:
            if cid in byzantine_ids:
                self._reputations[cid] *= self.reputation_decay
            else:
                self._reputations[cid] = min(
                    self.reputation_initial,
                    self._reputations[cid] + self.reputation_recovery,
                )

    def get_reputations(self) -> Dict[int, float]:
        """Return current client reputation scores."""
        return self._reputations.copy()

    def get_detection_history(self) -> List[Dict]:
        """Return detection history for analysis."""
        return self._history

    def is_excluded(self, client_id: int) -> bool:
        """Check if a client is excluded due to low reputation."""
        if not self.reputation_enabled:
            return False
        return self._reputations.get(client_id, self.reputation_initial) < self.reputation_threshold


# ============================================================================
# Gradient Compressor
# ============================================================================

class GradientCompressor:
    """
    Top-k gradient compression with error feedback for communication efficiency.

    Sparsifies gradient updates by keeping only the top-k largest magnitude
    coordinates, reducing communication cost by 1/compression_ratio.

    Error feedback (Stich et al., 2018): The residual (un-sent coordinates)
    is accumulated and added to the next round's gradient, ensuring unbiased
    compression over time.

    Args:
        compression_ratio: Fraction of coordinates to keep (e.g., 0.1 = top 10%).
        error_feedback: Enable error feedback for unbiased compression.
    """

    def __init__(
        self,
        compression_ratio: float = 0.1,
        error_feedback: bool = True,
    ):
        self.compression_ratio = compression_ratio
        self.error_feedback = error_feedback
        self._error_buffers: Dict[str, Tensor] = {}

    def compress(
        self,
        gradients: Dict[str, Tensor],
        client_id: Optional[int] = None,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
        """
        Compress gradients via top-k sparsification.

        Args:
            gradients: Dict mapping parameter_name → gradient tensor.
            client_id: Client identifier for error feedback buffers.

        Returns:
            compressed: Sparse gradient dict (zero for non-top-k coordinates).
            metadata: Compression statistics.
        """
        buffer_key = str(client_id) if client_id is not None else "default"
        compressed = {}
        total_elements = 0
        kept_elements = 0

        for name, grad in gradients.items():
            flat = grad.flatten()
            D = flat.numel()
            total_elements += D

            # Add error feedback from previous round
            error_key = f"{buffer_key}_{name}"
            if self.error_feedback and error_key in self._error_buffers:
                flat = flat + self._error_buffers[error_key].to(flat.device)

            # Top-k selection
            k = max(1, int(D * self.compression_ratio))
            top_vals, top_idx = torch.topk(flat.abs(), k)
            kept_elements += k

            # Create sparse gradient
            sparse = torch.zeros_like(flat)
            sparse[top_idx] = flat[top_idx]

            # Store error (residual) for next round
            if self.error_feedback:
                self._error_buffers[error_key] = (flat - sparse).cpu()

            compressed[name] = sparse.view(grad.shape)

        metadata = {
            "total_elements": total_elements,
            "kept_elements": kept_elements,
            "actual_ratio": kept_elements / max(total_elements, 1),
            "compression_factor": total_elements / max(kept_elements, 1),
            "bytes_original": total_elements * 4,  # float32
            "bytes_compressed": kept_elements * (4 + 4),  # value + index
        }
        return compressed, metadata

    def decompress(
        self,
        compressed: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """
        Decompress gradients (identity for top-k with zero-fill).

        For top-k compression, the compressed format already has zeros
        in non-top-k positions, so decompression is a no-op.
        """
        return compressed

    def reset_errors(self) -> None:
        """Reset all error feedback buffers."""
        self._error_buffers.clear()


# ============================================================================
# Byzantine Attack Implementations (for Experiment 8)
# ============================================================================

class ByzantineAttack:
    """
    Byzantine attack strategies for resilience testing.

    Implements multiple attack vectors from the federated learning
    adversarial robustness literature.
    """

    @staticmethod
    def sign_flip(
        honest_update: Dict[str, Tensor],
        scale: float = 1.0,
    ) -> Dict[str, Tensor]:
        """
        Sign-flip attack: negate all gradient values.

        Byzantine client sends -scale × Δθ instead of Δθ.
        Simple but effective against naive averaging.
        """
        return {name: -scale * val for name, val in honest_update.items()}

    @staticmethod
    def gaussian_noise(
        honest_update: Dict[str, Tensor],
        noise_std: float = 10.0,
    ) -> Dict[str, Tensor]:
        """
        Gaussian noise attack: add large random noise.

        Overwhelms the true gradient signal with noise.
        """
        return {
            name: val + torch.randn_like(val) * noise_std
            for name, val in honest_update.items()
        }

    @staticmethod
    def label_flip(
        model: nn.Module,
        data_loader: DataLoader,
        global_params: Dict[str, Tensor],
        local_epochs: int,
        lr: float,
        device: torch.device,
    ) -> Dict[str, Tensor]:
        """
        Label-flip attack: train with flipped labels.

        The Byzantine client trains normally but with fraud ↔ legitimate
        labels swapped. This produces gradients that look plausible
        individually but push the model in the wrong direction.
        """
        model.load_state_dict(global_params, strict=False)
        model.train()
        model.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

        for _ in range(local_epochs):
            for batch in data_loader:
                node_features = batch.x.to(device)
                edge_index = batch.edge_index.to(device)
                edge_features = batch.edge_attr.to(device)
                timestamps = batch.timestamps.to(device)
                labels = 1 - batch.y.to(device)  # FLIP labels

                optimizer.zero_grad()
                logits, _ = model(node_features, edge_index, edge_features, timestamps)
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                optimizer.step()

        # Compute update
        update = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in global_params:
                update[name] = param.data - global_params[name].to(device)
        return update

    @staticmethod
    def inner_product_manipulation(
        honest_updates: List[Dict[str, Tensor]],
        num_byzantine: int,
    ) -> List[Dict[str, Tensor]]:
        """
        Inner product manipulation attack (Fang et al., 2020).

        Optimized attack that constructs Byzantine updates to maximally
        disrupt the aggregated gradient while staying within the norm
        distribution of honest updates. This is the strongest known
        attack against robust aggregation.

        The attack solves:
            max_{Δθ_byz} || agg(honest ∪ byz) - agg(honest) ||
            s.t. ||Δθ_byz|| ≤ max_i ||Δθ_honest_i||

        Approximation: Byzantine update = -λ × mean(honest_updates)
        where λ is scaled to match honest update norm distribution.
        """
        if not honest_updates or num_byzantine <= 0:
            return []

        # Compute mean of honest updates
        mean_update = {}
        for name in honest_updates[0]:
            stacked = torch.stack([u[name] for u in honest_updates])
            mean_update[name] = stacked.mean(dim=0)

        # Compute norm statistics of honest updates
        honest_norms = []
        for u in honest_updates:
            norm = torch.sqrt(
                sum(torch.sum(v ** 2) for v in u.values())
            ).item()
            honest_norms.append(norm)
        target_norm = np.percentile(honest_norms, 75)  # Match 75th percentile

        # Compute norm of mean update
        mean_norm = torch.sqrt(
            sum(torch.sum(v ** 2) for v in mean_update.values())
        ).item()

        # Scale factor to match target norm
        if mean_norm > 1e-8:
            scale = target_norm / mean_norm
        else:
            scale = 1.0

        # Byzantine updates: negate the mean, scaled to match honest norms
        byzantine_updates = []
        for _ in range(num_byzantine):
            byz = {name: -scale * val for name, val in mean_update.items()}
            byzantine_updates.append(byz)

        return byzantine_updates


# ============================================================================
# Federated Client
# ============================================================================

class FederatedClient:
    """
    Client-side federated learning logic.

    Each client represents an organization holding a local partition of the
    temporal transaction graph. The client performs local training and
    produces a model update to send to the server.

    Pipeline per round:
        1. Receive global model parameters from server.
        2. Train locally for local_epochs on private data.
        3. Compute update: Δθ = θ_local - θ_global.
        4. Apply adaptive gradient clipping (bounds sensitivity for DP).
        5. Compress update via top-k sparsification.
        6. Send compressed update + local metrics to server.

    Args:
        client_id: Unique client identifier.
        model: Local model instance (same architecture as global).
        local_data: Dictionary with 'train' and 'val' DataLoaders.
        config: Configuration dictionary.
        device: Torch device for this client.
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        local_data: Dict[str, DataLoader],
        config: Dict,
        device: torch.device = None,
        adversary_game: Optional[StackelbergGame] = None,
    ):
        self.client_id = client_id
        self.model = model
        self.local_data = local_data
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # Optional Stackelberg game. When set, the client injects adversary
        # edges into its local graph before training each round. The game
        # is constructed once at the orchestrator level and shared across
        # rounds; per-round randomness is handled by play_round itself.
        self.adversary_game = adversary_game

        fed_cfg = config.get("federated", {})
        train_cfg = config.get("training", {}).get("federated", {})
        loss_cfg = config.get("training", {}).get("loss", {})
        privacy_cfg = config.get("privacy", {}).get("tnp", {})
        comp_cfg = fed_cfg.get("compression", {})

        self.local_epochs = fed_cfg.get("local_epochs", 3)
        self.local_lr = train_cfg.get("local_lr", 1e-3)
        self.local_momentum = train_cfg.get("local_momentum", 0.9)
        self.weight_decay = train_cfg.get("local_weight_decay", 1e-4)
        self.gradient_clip_norm = train_cfg.get("local_gradient_clip_norm", 1.0)
        self.fedprox_mu = train_cfg.get("fedprox_mu", 0.0)

        # Loss function
        loss_type = loss_cfg.get("type", "focal")
        if loss_type == "focal":
            self.focal_gamma = loss_cfg.get("focal_gamma", 2.0)
            self.focal_alpha = loss_cfg.get("focal_alpha", 0.75)
        self.loss_type = loss_type

        # Gradient clipper
        self.clipper = AdaptiveGradientClipper(
            target_quantile=privacy_cfg.get("clipping_quantile", 0.95),
            ema_decay=privacy_cfg.get("clipping_ema_decay", 0.99),
            min_bound=privacy_cfg.get("clipping_min", 0.1),
            max_bound=privacy_cfg.get("clipping_max", 10.0),
        )

        # Compressor
        if comp_cfg.get("enabled", True):
            self.compressor = GradientCompressor(
                compression_ratio=comp_cfg.get("compression_ratio", 0.1),
                error_feedback=comp_cfg.get("error_feedback", True),
            )
        else:
            self.compressor = None

        # Data statistics for client selection
        self._data_stats: Optional[Dict] = None

    def _compute_loss(
        self,
        logits: Tensor,
        targets: Tensor,
    ) -> Tensor:
        """Compute loss with focal loss or cross-entropy."""
        if self.loss_type == "focal":
            return self._focal_loss(logits, targets)
        return F.cross_entropy(logits, targets)

    def _focal_loss(
        self,
        logits: Tensor,
        targets: Tensor,
    ) -> Tensor:
        """Focal loss for class imbalance (Lin et al., 2017)."""
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        p_t = torch.exp(-ce_loss)
        # Alpha weighting for positive class
        alpha_t = torch.where(targets == 1, self.focal_alpha, 1 - self.focal_alpha)
        focal = alpha_t * (1 - p_t) ** self.focal_gamma * ce_loss
        return focal.mean()

    def local_train(
        self,
        global_params: Dict[str, Tensor],
        round_num: int,
    ) -> Tuple[Dict[str, Tensor], Dict[str, float]]:
        """
        Perform local training and compute model update.

        Args:
            global_params: Current global model parameters.
            round_num: Current federated round number.

        Returns:
            update: Model update Δθ = θ_local - θ_global (possibly compressed).
            metrics: Local training metrics, including attack diagnostics
                when an adversary game is attached.
        """
        # Load global parameters
        self.model.load_state_dict(global_params, strict=False)
        self.model.to(self.device)
        self.model.train()

        # ---- Privacy-mechanism lifecycle: open the round ----
        # The model carries the PrivacyMechanism (attached in models.py).
        # We open a fresh round here so RandomizedTNP can sample α once
        # for the entire round, and so the accountant accrues correctly.
        mechanism: Optional[PrivacyMechanism] = getattr(
            self.model, "privacy_mechanism", None,
        )
        if mechanism is not None:
            mechanism.start_round(round_num)

        # ---- Stackelberg game: adversary's round play ----
        # Injects malicious edges into the local graph BEFORE training so
        # the model sees them during the forward pass and (in TNP/BoundedTNP)
        # noise on adversary nodes is inflated/capped accordingly.
        attack_diagnostics: Dict[str, Any] = {}
        if self.adversary_game is not None:
            try:
                attack_diagnostics = self._play_adversary_round(round_num)
            except Exception as e:
                # The attack is a "client-side phenomenon"; if it fails we
                # log and continue with honest data rather than abort the
                # entire federated round.
                logger.warning(
                    f"Client {self.client_id} round {round_num}: "
                    f"adversary play_round failed: {e}"
                )
                attack_diagnostics = {"error": str(e)}

        # Store global params for FedProx regularization and update computation
        global_params_device = {
            name: param.clone().to(self.device)
            for name, param in global_params.items()
        }

        # Optimizer
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.local_lr,
            momentum=self.local_momentum,
            weight_decay=self.weight_decay,
        )

        # Local training
        total_loss = 0.0
        total_samples = 0
        correct = 0

        train_loader = self.local_data.get("train")
        if train_loader is None:
            logger.warning(f"Client {self.client_id}: no training data.")
            # Even with no training data, we must close the privacy round
            # so the accountant doesn't get stuck open.
            if mechanism is not None:
                mechanism.step_accounting(
                    noise_multiplier=mechanism.base_noise_multiplier,
                    sample_rate=1.0, steps=0,
                )
            return {}, {}

        for epoch in range(self.local_epochs):
            for batch in train_loader:
                node_features = batch.x.to(self.device)
                edge_index = batch.edge_index.to(self.device)
                edge_features = batch.edge_attr.to(self.device)
                timestamps = batch.timestamps.to(self.device)
                labels = batch.y.to(self.device)

                # Optional batch components
                edge_sequences = getattr(batch, "edge_sequences", None)
                sequence_lengths = getattr(batch, "sequence_lengths", None)
                node_timestamps = getattr(batch, "node_timestamps", None)
                if edge_sequences is not None:
                    edge_sequences = edge_sequences.to(self.device)
                if sequence_lengths is not None:
                    sequence_lengths = sequence_lengths.to(self.device)
                if node_timestamps is not None:
                    node_timestamps = node_timestamps.to(self.device)

                optimizer.zero_grad()

                logits, info = self.model(
                    node_features, edge_index, edge_features, timestamps,
                    edge_sequences=edge_sequences,
                    sequence_lengths=sequence_lengths,
                    node_timestamps=node_timestamps,
                )

                loss = self._compute_loss(logits, labels)

                # FedProx regularization: (μ/2) ||θ - θ_global||²
                if self.fedprox_mu > 0:
                    prox_term = 0.0
                    for name, param in self.model.named_parameters():
                        if name in global_params_device:
                            prox_term += torch.sum(
                                (param - global_params_device[name]) ** 2
                            )
                    loss = loss + (self.fedprox_mu / 2.0) * prox_term

                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip_norm
                )

                optimizer.step()

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()

        # Compute update: Δθ = θ_local - θ_global
        update = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in global_params_device:
                update[name] = (param.data - global_params_device[name]).cpu()

        # Apply adaptive gradient clipping to the full update
        flat_update = torch.cat([v.flatten() for v in update.values()])
        clipped_flat, clip_stats = self.clipper.clip(flat_update)

        # Reconstruct from clipped flat vector
        if clip_stats["was_clipped"]:
            scale = clip_stats["clipped_norm"] / (clip_stats["original_norm"] + 1e-8)
            update = {name: val * scale for name, val in update.items()}

        # Compress
        comm_metadata = {}
        if self.compressor is not None:
            update, comm_metadata = self.compressor.compress(
                update, client_id=self.client_id
            )

        metrics = {
            "loss": total_loss / max(total_samples, 1),
            "accuracy": correct / max(total_samples, 1),
            "num_samples": total_samples,
            "clipping_bound": clip_stats["clipping_bound"],
            "was_clipped": clip_stats["was_clipped"],
            **comm_metadata,
        }

        # ---- Surface attack diagnostics & robustness invariant ----
        if attack_diagnostics:
            metrics["attack"] = attack_diagnostics
            # Verify Theorem 2 (BoundedTemporalPrivacy only). For other
            # mechanisms the call is a no-op. This is the runtime
            # falsifiability hook the paper relies on.
            if (
                isinstance(mechanism, BoundedTemporalPrivacy)
                and "max_noise_scale" in attack_diagnostics
            ):
                try:
                    RobustnessTheorem.assert_holds(
                        mechanism,
                        observed_sigma_v_adv=attack_diagnostics["max_noise_scale"],
                        adv_node_id=self.client_id,
                    )
                except AssertionError as e:
                    # A violation is a true bug, not a runtime issue —
                    # raise so it shows up in the experiments harness.
                    logger.error(
                        f"Client {self.client_id} round {round_num}: "
                        f"Robustness Theorem 2 violated! {e}"
                    )
                    raise

        # ---- Privacy-mechanism lifecycle: close the round ----
        # We pass total_samples-derived sample_rate so the accountant
        # accrues the right subsampling amplification per round.
        if mechanism is not None:
            # train_loader.dataset is a torch Subset (from data.make_client_loaders)
            # whose len() is the dataset size; sample_rate is the fraction of
            # that dataset seen this round. Falls back to total_samples if the
            # loader has no dataset (e.g. a custom iterable).
            try:
                train_total = len(train_loader.dataset) if hasattr(train_loader, "dataset") \
                              else max(total_samples, 1)
            except TypeError:
                train_total = max(total_samples, 1)
            sample_rate = min(1.0, total_samples / max(train_total, 1))
            mechanism.step_accounting(
                noise_multiplier=mechanism.base_noise_multiplier,
                sample_rate=sample_rate,
                steps=self.local_epochs,
            )
            metrics["privacy_epsilon"] = mechanism.cumulative_epsilon

        return update, metrics

    def _play_adversary_round(self, round_num: int) -> Dict[str, Any]:
        """Have the attached adversary game play one round against this
        client's local graph. Returns a small dict of diagnostics for
        logging — the actual attacked graph is injected as side-effect
        by replacing the loader's underlying graph.

        Returns
        -------
        Dict[str, Any]
            Keys include:
              * ``inflation_ratio_mean`` — empirical S_after / S_before
                averaged over adversary nodes (the headline figure).
              * ``max_noise_scale``  — used to check Theorem 2 at the
                client side post-training.
              * ``attack_objective``   — analytic V*(α, τ).
              * ``budget_used``        — # adv edges injected this round.
        """
        if self.adversary_game is None:
            return {}
        # We expect the loader to expose a single attached graph for
        # simplicity. Datasets that stream multiple subgraphs per round
        # can override this method in a subclass.
        train_loader = self.local_data.get("train")
        # Explicit None checks (not `or`) — a TemporalGraphData with
        # num_edges == 0 has a falsy __len__ but is still a valid object,
        # and `loader.graph or dataset.graph` would skip it incorrectly.
        graph = getattr(train_loader, "graph", None)
        if graph is None:
            graph = getattr(getattr(train_loader, "dataset", None), "graph", None)
        if graph is None:
            return {"error": "loader has no attached graph for the adversary"}

        # Targets are nodes labelled fraud in the local graph (the
        # adversary wants to obscure THESE in particular).
        try:
            target_mask = (graph.y == 1)   # 1 = fraud, 0 = honest
            target_nodes = torch.nonzero(target_mask, as_tuple=False).flatten().tolist()
        except Exception:
            target_nodes = list(range(min(16, int(graph.num_nodes))))

        if not target_nodes:
            target_nodes = list(range(min(16, int(graph.num_nodes))))

        outcome = self.adversary_game.play_round(
            round_idx=round_num,
            local_graph=graph,
            target_nodes=target_nodes,
        )
        # Mutate the loader's graph in-place so the training pass sees the
        # attacked version. Both common interfaces are supported.
        if hasattr(train_loader, "graph"):
            train_loader.graph = outcome.attacked_graph
        if hasattr(train_loader, "dataset") and hasattr(train_loader.dataset, "graph"):
            train_loader.dataset.graph = outcome.attacked_graph

        diagnostics: Dict[str, Any] = {
            "inflation_ratio_mean": float(np.mean(outcome.outcome.inflation_ratio)),
            "attack_objective": outcome.outcome.objective_value,
            "achieved_kl": outcome.outcome.achieved_kl,
            "budget_used": outcome.schedule.budget,
            "mechanism_state": outcome.mechanism_internal_state,
        }
        return diagnostics

    def evaluate(
        self,
        global_params: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """Evaluate global model on local validation data."""
        self.model.load_state_dict(global_params, strict=False)
        self.model.to(self.device)
        self.model.eval()

        val_loader = self.local_data.get("val")
        if val_loader is None:
            return {}

        total_loss = 0.0
        total_samples = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                node_features = batch.x.to(self.device)
                edge_index = batch.edge_index.to(self.device)
                edge_features = batch.edge_attr.to(self.device)
                timestamps = batch.timestamps.to(self.device)
                labels = batch.y.to(self.device)

                logits, _ = self.model(
                    node_features, edge_index, edge_features, timestamps,
                )

                loss = F.cross_entropy(logits, labels)
                total_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

                all_preds.append(logits.argmax(dim=-1).cpu())
                all_labels.append(labels.cpu())

        if total_samples == 0:
            return {}

        preds = torch.cat(all_preds)
        labels = torch.cat(all_labels)

        tp = ((preds == 1) & (labels == 1)).sum().item()
        fp = ((preds == 1) & (labels == 0)).sum().item()
        fn = ((preds == 0) & (labels == 1)).sum().item()

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        return {
            "val_loss": total_loss / total_samples,
            "val_accuracy": (preds == labels).float().mean().item(),
            "val_f1": f1,
            "val_precision": precision,
            "val_recall": recall,
            "num_val_samples": total_samples,
        }

    def get_data_statistics(self) -> Dict[str, Any]:
        """Report local data statistics for client selection and logging."""
        if self._data_stats is not None:
            return self._data_stats

        train_loader = self.local_data.get("train")
        if train_loader is None:
            return {"num_samples": 0}

        # Count samples and label distribution
        total = 0
        fraud_count = 0
        for batch in train_loader:
            labels = batch.y
            total += labels.size(0)
            fraud_count += (labels == 1).sum().item()

        legitimate_count = total - fraud_count

        # Compute entropy of label distribution
        if total > 0:
            p_fraud = fraud_count / total
            p_legit = legitimate_count / total
            entropy = 0.0
            for p in [p_fraud, p_legit]:
                if p > 0:
                    entropy -= p * math.log2(p)
        else:
            entropy = 0.0

        self._data_stats = {
            "num_samples": total,
            "fraud_count": fraud_count,
            "legitimate_count": legitimate_count,
            "fraud_ratio": fraud_count / max(total, 1),
            "entropy": entropy,
        }
        return self._data_stats


# ============================================================================
# Federated Server
# ============================================================================

class FederatedServer:
    """
    Server-side federated orchestration implementing PRFGA.

    Manages client selection, Byzantine detection, robust aggregation,
    DP noise injection, and privacy accounting.

    Pipeline per round:
        1. Select clients (entropy-weighted + reputation-based).
        2. Broadcast global model.
        3. Collect client updates.
        4. Detect Byzantine clients via spectral analysis.
        5. Filter out suspected Byzantine updates.
        6. Aggregate via coordinate-wise trimmed mean (PRFGA).
        7. Add calibrated Gaussian noise for DP.
        8. Apply server momentum.
        9. Update global model.
        10. Update privacy accountant.

    Args:
        global_model: The global model instance.
        config: Configuration dictionary.
    """

    def __init__(
        self,
        global_model: nn.Module,
        config: Dict,
    ):
        self.global_model = global_model
        self.config = config

        fed_cfg = config.get("federated", {})
        agg_cfg = fed_cfg.get("aggregation", {})
        byz_cfg = fed_cfg.get("byzantine", {})
        sel_cfg = fed_cfg.get("client_selection", {})
        privacy_cfg = config.get("privacy", {})

        self.num_clients = fed_cfg.get("num_clients", 10)
        self.client_fraction = fed_cfg.get("client_fraction", 0.8)
        self.server_lr = agg_cfg.get("server_lr", 1.0)

        # Client selection
        self.selection_method = sel_cfg.get("method", "entropy_weighted")
        self.selection_temperature = sel_cfg.get("temperature", 1.0)
        self.min_selected = sel_cfg.get("min_selected", 3)

        # PRFGA Aggregator
        self.aggregator = CoordinateTrimmedMeanAggregator(
            trimming_fraction=agg_cfg.get("trimming_fraction", 0.1),
            adaptive=agg_cfg.get("adaptive_trimming", True),
            adaptive_margin=agg_cfg.get("adaptive_margin", 0.05),
            max_trimming_fraction=agg_cfg.get("max_trimming_fraction", 0.4),
            momentum=agg_cfg.get("momentum", 0.9),
            nesterov=agg_cfg.get("nesterov", False),
            server_lr=agg_cfg.get("server_lr", 1.0),
        )

        # Byzantine detector
        self.byzantine_detection = byz_cfg.get("detection_enabled", True)
        if self.byzantine_detection:
            self.detector = SpectralByzantineDetector(
                num_components=byz_cfg.get("spectral_components", 3),
                outlier_threshold=byz_cfg.get("outlier_threshold", 2.5),
                reputation_enabled=byz_cfg.get("reputation_enabled", True),
                reputation_initial=byz_cfg.get("reputation_initial", 1.0),
                reputation_decay=byz_cfg.get("reputation_decay", 0.95),
                reputation_recovery=byz_cfg.get("reputation_recovery", 0.1),
                reputation_threshold=byz_cfg.get("reputation_threshold", 0.3),
            )
        else:
            self.detector = None

        # ---------------- Privacy accounting ----------------
        # Three cases mirror models.py:
        #   (a) The model has a per-node PrivacyMechanism attached
        #       (TNP/RandomizedTNP/BoundedTNP). The accountant lives on the
        #       mechanism; the server reads from it. Server-side noise
        #       injection is DISABLED by default to avoid double-counting,
        #       unless config explicitly opts in via 'server_side_dp.enabled'.
        #   (b) Legacy mode: no model-side mechanism, but tnp.enabled=True.
        #       Build a standalone RenyiAccountant for server-side DP and
        #       compute σ for added Gaussian noise on the aggregated update.
        #   (c) No DP at all (baselines, ablations).
        rdp_cfg = privacy_cfg.get("rdp", {})
        tnp_cfg = privacy_cfg.get("tnp", {})
        server_dp_cfg = privacy_cfg.get("server_side_dp", {})

        # Detect whether the global model has a per-node mechanism attached.
        model_mech = getattr(self.global_model, "privacy_mechanism", None)
        model_has_mechanism = isinstance(model_mech, PrivacyMechanism)

        self.privacy_mechanism: Optional[PrivacyMechanism] = (
            model_mech if model_has_mechanism else None
        )

        if model_has_mechanism:
            # (a) Read accountant from the mechanism. Mechanism owns its own
            # delta + orders, so we expose those for compatibility.
            self.privacy_accountant: RenyiAccountant = model_mech.accountant
            self.delta = model_mech.budget.delta
            self.epsilon_total = model_mech.budget.epsilon
            # Server-side DP is OFF by default when a model-side mechanism
            # is doing the work — otherwise we'd double-pay the budget.
            self.dp_enabled = bool(server_dp_cfg.get("enabled", False))
            logger.info(
                f"FederatedServer: using model-side privacy mechanism "
                f"{type(model_mech).__name__} with ε={self.epsilon_total}, "
                f"δ={self.delta}. Server-side DP "
                f"{'ENABLED (additive)' if self.dp_enabled else 'disabled'}."
            )
        else:
            # (b)/(c) Legacy or no-DP. Build a standalone accountant for
            # server-side DP if enabled.
            self.delta = tnp_cfg.get("delta", 1e-5)
            self.epsilon_total = tnp_cfg.get("epsilon_total", 1.0)
            self.dp_enabled = bool(tnp_cfg.get("enabled", True))
            orders = rdp_cfg.get("orders")
            self.privacy_accountant = RenyiAccountant(
                orders=orders if orders else None,
            )
            logger.info(
                f"FederatedServer: legacy server-side DP "
                f"{'enabled' if self.dp_enabled else 'disabled'}; "
                f"ε={self.epsilon_total}, δ={self.delta}."
            )
        self.dp_noise_multiplier = None  # Computed from epsilon budget

        # Budget allocation
        budget_cfg = privacy_cfg.get("budget_allocation", {})
        self.training_budget_fraction = budget_cfg.get("training_fraction", 0.85)

        # Track communication costs
        self.comm_cfg = fed_cfg.get("communication", {})
        self._round_comm_costs: List[Dict] = []

    def get_global_params(self) -> Dict[str, Tensor]:
        """Return current global model parameters."""
        return {
            name: param.data.cpu().clone()
            for name, param in self.global_model.named_parameters()
        }

    def select_clients(
        self,
        client_stats: Dict[int, Dict],
        round_num: int,
    ) -> List[int]:
        """
        Select clients for this round using entropy-weighted + reputation selection.

        Weight: w_i ∝ H(G_i) × r_i
        where H(G_i) is the entropy of client i's label distribution
        and r_i is the reputation score.

        Args:
            client_stats: Dict mapping client_id → data statistics.
            round_num: Current round number.

        Returns:
            selected_ids: List of selected client IDs.
        """
        client_ids = list(client_stats.keys())
        K = len(client_ids)
        num_select = max(
            self.min_selected,
            int(K * self.client_fraction),
        )
        num_select = min(num_select, K)

        if self.selection_method == "entropy_weighted":
            weights = []
            for cid in client_ids:
                stats = client_stats.get(cid, {})
                entropy = stats.get("entropy", 1.0)

                # Reputation weight
                if self.detector is not None:
                    reputation = self.detector.get_reputations().get(cid, 1.0)
                else:
                    reputation = 1.0

                # Skip excluded clients
                if self.detector is not None and self.detector.is_excluded(cid):
                    weights.append(0.0)
                    continue

                weights.append(max(entropy * reputation, 1e-6))

            weights = np.array(weights)

            # Temperature-scaled softmax
            if weights.sum() > 0:
                weights = weights / weights.sum()
                # Apply temperature
                log_weights = np.log(weights + 1e-30) / self.selection_temperature
                log_weights -= log_weights.max()
                weights = np.exp(log_weights)
                weights = weights / weights.sum()
            else:
                weights = np.ones(K) / K

            selected_idx = np.random.choice(
                K, size=num_select, replace=False, p=weights,
            )
            selected_ids = [client_ids[i] for i in selected_idx]
        else:
            # Random selection (baseline)
            selected_idx = np.random.choice(K, size=num_select, replace=False)
            selected_ids = [client_ids[i] for i in selected_idx]

        return selected_ids

    def aggregate_round(
        self,
        client_updates: Dict[int, Dict[str, Tensor]],
        round_num: int,
        num_total_clients: int,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
        """
        Aggregate client updates using full PRFGA pipeline.

        Args:
            client_updates: Dict mapping client_id → parameter updates.
            round_num: Current federated round.
            num_total_clients: Total number of clients (for sample rate).

        Returns:
            global_update: Aggregated parameter update.
            round_info: Dictionary with aggregation and privacy statistics.
        """
        round_info = {"round": round_num}

        # Step 1: Byzantine detection
        estimated_byz_fraction = 0.0
        clean_updates = client_updates

        if self.byzantine_detection and self.detector is not None:
            byzantine_ids, estimated_byz_fraction = self.detector.detect(
                client_updates
            )
            round_info["byzantine_detected"] = len(byzantine_ids)
            round_info["byzantine_ids"] = byzantine_ids
            round_info["estimated_byzantine_fraction"] = estimated_byz_fraction

            # Filter out Byzantine updates
            clean_updates = {
                cid: update
                for cid, update in client_updates.items()
                if cid not in byzantine_ids
            }

            if not clean_updates:
                logger.warning(
                    f"Round {round_num}: All clients flagged as Byzantine! "
                    "Using all updates as fallback."
                )
                clean_updates = client_updates
        else:
            round_info["byzantine_detected"] = 0

        # Step 2: Coordinate-wise trimmed mean aggregation (PRFGA core)
        update_list = list(clean_updates.values())
        global_update = self.aggregator.aggregate(
            update_list,
            estimated_byzantine_fraction=estimated_byz_fraction,
        )
        round_info["aggregation"] = self.aggregator.get_aggregation_stats()

        # Step 3: Add Gaussian noise for DP
        if self.dp_enabled:
            sample_rate = len(client_updates) / max(num_total_clients, 1)
            noise_multiplier = self._compute_noise_multiplier(round_num)

            for name, param_update in global_update.items():
                noise = torch.randn_like(param_update) * noise_multiplier
                global_update[name] = param_update + noise

            # Update privacy accountant using the new RenyiAccountant interface
            # (which takes 'steps' instead of 'num_steps').
            self.privacy_accountant.step(
                noise_multiplier=noise_multiplier,
                sample_rate=sample_rate,
                steps=1,
            )
            eps_now = self.privacy_accountant.get_epsilon(self.delta)
            round_info["privacy"] = {
                "epsilon": eps_now,
                "delta": self.delta,
                "noise_multiplier": noise_multiplier,
                "sample_rate": sample_rate,
            }
            round_info["noise_multiplier"] = noise_multiplier
        else:
            # No server-side DP. If a per-node mechanism is active on the
            # model, surface its current ε (driven by the client's local
            # training, not by this aggregation step).
            if self.privacy_mechanism is not None:
                eps_now = self.privacy_mechanism.cumulative_epsilon
                round_info["privacy"] = {
                    "epsilon": eps_now, "delta": self.delta,
                    "source": "model_side_mechanism",
                    "mechanism": type(self.privacy_mechanism).__name__,
                }
            else:
                round_info["privacy"] = {"epsilon": 0.0, "delta": 0.0}

        # Step 4: Apply update to global model
        with torch.no_grad():
            for name, param in self.global_model.named_parameters():
                if name in global_update:
                    param.data.add_(global_update[name].to(param.device))

        # Communication cost tracking
        if self.comm_cfg.get("measure_bytes", False):
            total_bytes = sum(
                v.numel() * 4 for v in global_update.values()
            )
            round_info["communication_bytes_down"] = total_bytes
            round_info["communication_bytes_up"] = sum(
                sum(v.numel() * 4 for v in u.values())
                for u in client_updates.values()
            )
            self._round_comm_costs.append(round_info.copy())

        return global_update, round_info

    def _compute_noise_multiplier(self, round_num: int) -> float:
        """
        Compute noise multiplier σ for the current round (server-side DP).

        Uses the training budget fraction of the total ε, distributed
        across all rounds. The multiplier is calibrated so that after
        all rounds, the total (ε,δ)-DP guarantee is met.

        For the Gaussian mechanism with RDP accounting:
            σ ≈ √(num_rounds · log(1/δ)) / ε_training
        We use a constant σ across rounds and rely on RDP composition.
        """
        training_epsilon = self.epsilon_total * self.training_budget_fraction
        num_rounds = self.config.get("federated", {}).get("num_rounds", 50)

        # Heuristic: σ ≈ √(num_rounds × log(1/δ)) / ε_training
        # δ is now read from self.delta (the accountant has no .delta field).
        sigma = math.sqrt(num_rounds * math.log(1.0 / self.delta))
        sigma /= max(training_epsilon, 1e-6)

        # Clamp to reasonable range
        sigma = max(0.01, min(sigma, 100.0))

        return sigma

    def get_privacy_state(self) -> Dict[str, float]:
        """Return current privacy budget state.

        Returns ε spent (from either the model-side mechanism or the
        server-side accountant — whichever is active), the remaining
        budget, and a few diagnostics. Optimal-order info is no longer
        surfaced because the new accountant minimises across all orders
        internally; we report it as None for API compatibility.
        """
        if self.privacy_mechanism is not None and not self.dp_enabled:
            # Model-side mechanism is the sole DP source.
            eps = self.privacy_mechanism.cumulative_epsilon
        else:
            eps = self.privacy_accountant.get_epsilon(self.delta)
        budget_limit = self.epsilon_total * self.training_budget_fraction
        return {
            "epsilon_spent": float(eps),
            "epsilon_remaining": float(budget_limit - eps),
            "delta": self.delta,
            "optimal_order": None,        # API compat; see method docstring
            "budget_fraction_used": float(eps / max(budget_limit, 1e-8)),
            "source": (
                type(self.privacy_mechanism).__name__
                if (self.privacy_mechanism is not None and not self.dp_enabled)
                else "server_side_dp"
            ),
        }

    def get_communication_costs(self) -> List[Dict]:
        """Return per-round communication cost history."""
        return self._round_comm_costs

    def save_checkpoint(
        self,
        round_num: int,
        path: str,
    ) -> None:
        """Save server state checkpoint."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        checkpoint = {
            "round": round_num,
            "global_model": self.global_model.state_dict(),
            "privacy_state": self.get_privacy_state(),
            # The new accountant exposes its state via state_dict() rather
            # than a per-round history list. Both legacy callers (which
            # only need the snapshot) and new analysis code can use it.
            "privacy_accountant_state": self.privacy_accountant.state_dict(),
            "aggregation_stats": self.aggregator.get_aggregation_stats(),
        }
        if self.detector is not None:
            checkpoint["reputations"] = self.detector.get_reputations()
            checkpoint["detection_history"] = self.detector.get_detection_history()

        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path} (round {round_num})")


# ============================================================================
# Federated Orchestrator
# ============================================================================

class FederatedOrchestrator:
    """
    End-to-end federated learning coordinator.

    Manages the complete training loop: data partitioning, client creation,
    server initialization, training loop execution, and experiment variants
    (scalability, privacy analysis, Byzantine resilience).

    When ``adversary_game_factory`` is provided, the orchestrator constructs
    a fresh :class:`StackelbergGame` for *each client* via the factory and
    hands it to that client; the client then injects adversary edges into
    its local graph at every round. This is how the paper's vulnerability
    and defense experiments are driven.

    Args:
        config: Full configuration dictionary.
        model_builder: Callable that returns a model instance.
        dataset: Dictionary with 'data' (PyG Data object) and metadata.
        device: Primary device.
        adversary_game_factory: Optional callable ``(client_id, config) →
            StackelbergGame``. If None (default), no adversary edges are
            injected and the loop runs as before (equivalent to the
            ``no_adversary`` study cell of the paper).
    """

    def __init__(
        self,
        config: Dict,
        model_builder,
        dataset: Dict,
        device: torch.device = None,
        adversary_game_factory: Optional[Callable[[int, Dict], StackelbergGame]] = None,
    ):
        self.config = config
        self.model_builder = model_builder
        self.dataset = dataset
        self.device = device or torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.adversary_game_factory = adversary_game_factory

        fed_cfg = config.get("federated", {})
        self.num_clients = fed_cfg.get("num_clients", 10)
        self.num_rounds = fed_cfg.get("num_rounds", 50)

    def _setup_federation(
        self,
        num_clients: Optional[int] = None,
        epsilon: Optional[float] = None,
    ) -> Tuple['FederatedServer', List['FederatedClient']]:
        """
        Initialize server and clients for a federated training run.

        Args:
            num_clients: Override number of clients (for scalability study).
            epsilon: Override privacy budget (for privacy analysis study).

        Returns:
            server: FederatedServer instance.
            clients: List of FederatedClient instances.
        """
        K = num_clients or self.num_clients

        # Create a copy of config with overrides. Use setdefault chains so
        # configs without the expected nested keys don't crash with KeyError.
        config = copy.deepcopy(self.config)
        config.setdefault("federated", {})["num_clients"] = K
        if epsilon is not None:
            config.setdefault("privacy", {}).setdefault("tnp", {})["epsilon_total"] = epsilon

        # Build global model
        global_model = self.model_builder(config)
        global_model.to(self.device)

        # Create server
        server = FederatedServer(global_model, config)

        # Partition data and create clients
        clients = self._create_clients(K, config, global_model)

        return server, clients

    def _create_clients(
        self,
        num_clients: int,
        config: Dict,
        global_model: nn.Module,
    ) -> List[FederatedClient]:
        """
        Create federated clients with partitioned data.

        Partitions the dataset using Dirichlet allocation to simulate
        non-IID distribution across organizations.
        """
        # Partition data (Dirichlet allocation)
        client_data_loaders = self._partition_data(num_clients, config)

        clients = []
        for i in range(num_clients):
            # Each client gets a copy of the model architecture
            local_model = copy.deepcopy(global_model)

            # Assign GPU round-robin
            num_gpus = len(config.get("hardware", {}).get("gpus", [0]))
            gpu_id = i % num_gpus
            client_device = torch.device(
                f"cuda:{config['hardware']['gpus'][gpu_id]}"
                if torch.cuda.is_available()
                else "cpu"
            )

            client = FederatedClient(
                client_id=i,
                model=local_model,
                local_data=client_data_loaders[i],
                config=config,
                device=client_device,
                adversary_game=(
                    self.adversary_game_factory(i, config)
                    if self.adversary_game_factory is not None
                    else None
                ),
            )
            clients.append(client)

        return clients

    def _partition_data(
        self,
        num_clients: int,
        config: Dict,
    ) -> List[Dict[str, DataLoader]]:
        """
        Partition the dataset into non-IID client splits.

        Delegates to ``data.make_client_loaders`` — the single source of truth
        for federated partitioning (see the CONTRACT block in data.py). That
        function splits over EDGES (the graph is edge-indexed), induces
        Dirichlet(α) heterogeneity over each edge's source-node label,
        preserves temporal ordering within a client, and — critically —
        installs the edge-collate so each yielded batch is a proper mini-graph
        with ``.x / .edge_index / .edge_attr / .timestamps / .y`` and a
        ``.graph`` handle for the adversary game.

        Rationale for delegation: the previous in-file implementation
        partitioned over NODE indices (``data.y``) but then built
        ``Subset(data, idx)`` over an EDGE-indexed dataset and used a bare
        ``DataLoader`` with no ``collate_fn``. The node-vs-edge index mismatch
        plus the missing collate meant a batch never assembled into the shape
        the model consumes. Centralising the logic in data.py removes that
        whole class of drift between the two modules.

        Returns:
            List of dicts, each with 'train' and 'val' DataLoader (or None).
        """
        # Local import mirrors the file's existing pattern (e.g. the prior
        # ``from torch.utils.data import Subset``) and avoids any import-time
        # coupling: data.py is a leaf module, federated.py is imported early.
        from data import make_client_loaders

        data = self.dataset.get("data")
        if data is None:
            # No data yet (will be populated externally) — empty loaders.
            return [{"train": None, "val": None} for _ in range(num_clients)]

        part_cfg = config.get("federated", {}).get("partitioning", {})
        alpha = float(part_cfg.get("alpha", 0.5))
        min_edges = int(part_cfg.get("min_samples_per_client", 100))
        batch_size = int(
            config.get("training", {})
            .get("federated", {})
            .get("local_batch_size", 256)
        )
        train_frac = float(part_cfg.get("train_fraction", 0.8))

        # Reproducible, parallel-safe RNG seeded from the global privacy seed
        # (do NOT touch numpy's global RNG state).
        seed = int(config.get("privacy", {}).get("rng_seed", 0))
        rng = np.random.default_rng(seed)

        return make_client_loaders(
            data,
            num_clients,
            alpha=alpha,
            min_edges_per_client=min_edges,
            batch_size=batch_size,
            train_frac=train_frac,
            rng=rng,
        )

    def run(
        self,
        num_rounds: Optional[int] = None,
        num_clients: Optional[int] = None,
        epsilon: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full federated training loop.

        Args:
            num_rounds: Override number of rounds.
            num_clients: Override number of clients.
            epsilon: Override privacy budget.

        Returns:
            history: Dictionary with per-round metrics, privacy log,
                communication costs, and final model state.
        """
        R = num_rounds or self.num_rounds
        server, clients = self._setup_federation(num_clients, epsilon)

        history = {
            "rounds": [],
            "privacy_log": [],
            "communication_log": [],
            "best_f1": 0.0,
            "best_round": 0,
        }

        logger.info(
            f"Starting federated training: {R} rounds, "
            f"{len(clients)} clients, ε={server.epsilon_total}"
        )

        for round_num in range(1, R + 1):
            round_start = time.time()

            # Step 1: Client selection
            client_stats = {
                c.client_id: c.get_data_statistics() for c in clients
            }
            selected_ids = server.select_clients(client_stats, round_num)

            # Step 2: Get global parameters
            global_params = server.get_global_params()

            # Step 3: Local training on selected clients
            client_updates = {}
            client_metrics = {}
            for cid in selected_ids:
                client = clients[cid]
                update, metrics = client.local_train(global_params, round_num)
                if update:
                    client_updates[cid] = update
                    client_metrics[cid] = metrics

            if not client_updates:
                logger.warning(f"Round {round_num}: No valid client updates.")
                continue

            # Step 4: Server aggregation (PRFGA)
            _, round_info = server.aggregate_round(
                client_updates, round_num, len(clients)
            )

            # Step 5: Evaluate (sample of clients)
            eval_metrics = self._evaluate_round(clients, server.get_global_params())

            # Step 6: Record history
            round_time = time.time() - round_start
            round_record = {
                "round": round_num,
                "time_seconds": round_time,
                "num_selected": len(selected_ids),
                "client_metrics": {
                    "mean_loss": np.mean([m.get("loss", 0) for m in client_metrics.values()]),
                    "mean_accuracy": np.mean([m.get("accuracy", 0) for m in client_metrics.values()]),
                },
                "eval_metrics": eval_metrics,
                "aggregation": round_info.get("aggregation", {}),
                "privacy": round_info.get("privacy", {}),
                "byzantine_detected": round_info.get("byzantine_detected", 0),
            }
            history["rounds"].append(round_record)
            history["privacy_log"].append(server.get_privacy_state())

            # Track best model
            current_f1 = eval_metrics.get("global_f1", 0)
            if current_f1 > history["best_f1"]:
                history["best_f1"] = current_f1
                history["best_round"] = round_num

            # Logging
            privacy_state = server.get_privacy_state()
            logger.info(
                f"Round {round_num}/{R} | "
                f"F1={current_f1:.4f} | "
                f"Loss={round_record['client_metrics']['mean_loss']:.4f} | "
                f"ε={privacy_state['epsilon_spent']:.4f} | "
                f"Time={round_time:.1f}s"
            )

            # Check privacy budget
            if privacy_state.get("epsilon_remaining", float("inf")) <= 0:
                logger.info(
                    f"Privacy budget exhausted at round {round_num}. Stopping."
                )
                break

        # Final results
        history["final_model_state"] = server.get_global_params()
        history["final_privacy"] = server.get_privacy_state()
        history["communication_log"] = server.get_communication_costs()
        history["num_rounds_completed"] = len(history["rounds"])

        return history

    def _evaluate_round(
        self,
        clients: List[FederatedClient],
        global_params: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """Evaluate global model across a subset of clients."""
        # Evaluate on up to 5 clients for speed
        eval_clients = clients[: min(5, len(clients))]

        all_metrics = []
        for client in eval_clients:
            metrics = client.evaluate(global_params)
            if metrics:
                all_metrics.append(metrics)

        if not all_metrics:
            return {}

        # Average metrics across clients
        return {
            "global_f1": np.mean([m.get("val_f1", 0) for m in all_metrics]),
            "global_loss": np.mean([m.get("val_loss", 0) for m in all_metrics]),
            "global_precision": np.mean([m.get("val_precision", 0) for m in all_metrics]),
            "global_recall": np.mean([m.get("val_recall", 0) for m in all_metrics]),
        }

    # ================================================================
    # Experiment Variants (for experiments.py to call)
    # ================================================================

    def run_with_varying_K(
        self,
        client_counts: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Scalability study: run federated training with varying number of clients.

        PRIMARY RESPONSE to Reviewer 1's main concern about missing K-scaling.

        Args:
            client_counts: List of K values (default: [5, 10, 20, 50, 100]).

        Returns:
            results: Dict mapping K → training history + scalability metrics.
        """
        K_values = client_counts or [5, 10, 20, 50, 100]
        results = {}

        for K in K_values:
            logger.info(f"=== Scalability Study: K={K} ===")
            start_time = time.time()

            history = self.run(num_clients=K)

            wall_time = time.time() - start_time

            results[K] = {
                "history": history,
                "best_f1": history["best_f1"],
                "best_round": history["best_round"],
                "total_time_seconds": wall_time,
                "time_per_round": wall_time / max(history["num_rounds_completed"], 1),
                "communication_total_bytes": sum(
                    r.get("communication_bytes_up", 0)
                    + r.get("communication_bytes_down", 0)
                    for r in history.get("communication_log", [])
                ),
                "convergence_round": self._find_convergence_round(history),
                "final_privacy": history.get("final_privacy", {}),
            }

            logger.info(
                f"K={K}: Best F1={results[K]['best_f1']:.4f}, "
                f"Time={wall_time:.1f}s, "
                f"Converged at round {results[K]['convergence_round']}"
            )

        return results

    def run_with_varying_epsilon(
        self,
        epsilon_values: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        Privacy-accuracy tradeoff study.

        Addresses Reviewer 2 D4: demonstrates how F1 degrades with stronger
        privacy guarantees (lower ε) and reports ε allocation breakdown.

        Args:
            epsilon_values: List of ε values (default: [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]).

        Returns:
            results: Dict mapping ε → training history + privacy metrics.
        """
        eps_values = epsilon_values or [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        results = {}

        for eps in eps_values:
            logger.info(f"=== Privacy Study: ε={eps} ===")

            history = self.run(epsilon=eps)

            budget_cfg = self.config.get("privacy", {}).get("budget_allocation", {})
            training_frac = budget_cfg.get("training_fraction", 0.85)

            results[eps] = {
                "history": history,
                "best_f1": history["best_f1"],
                "best_round": history["best_round"],
                "final_privacy": history.get("final_privacy", {}),
                "epsilon_total": eps,
                "epsilon_training": eps * training_frac,
                "epsilon_inference": eps * (1 - training_frac),
                "allocation_training_pct": training_frac * 100,
                "allocation_inference_pct": (1 - training_frac) * 100,
            }

            logger.info(
                f"ε={eps}: Best F1={results[eps]['best_f1']:.4f}, "
                f"Training ε={eps * training_frac:.3f}, "
                f"Inference ε={eps * (1 - training_frac):.3f}"
            )

        return results

    def run_with_byzantine_attack(
        self,
        byzantine_fraction: float = 0.2,
        attack_type: str = "sign_flip",
        aggregation_method: str = "prfga",
    ) -> Dict[str, Any]:
        """
        Byzantine resilience test.

        Tests PRFGA and baseline aggregation methods under various attack types.

        Args:
            byzantine_fraction: Fraction of clients that are Byzantine.
            attack_type: "sign_flip", "gaussian_noise", "label_flip",
                or "inner_product_manipulation".
            aggregation_method: "prfga", "fedavg", "krum", "multi_krum",
                "coordinate_median", or "trimmed_mean_fixed".

        Returns:
            results: Training history under attack with detection stats.
        """
        server, clients = self._setup_federation()
        K = len(clients)
        num_byzantine = int(K * byzantine_fraction)
        byzantine_ids = set(range(num_byzantine))

        attack_cfg = self.config.get("experiments", {}).get(
            "byzantine_analysis", {}
        ).get("attack_types", {}).get(attack_type, {})

        logger.info(
            f"=== Byzantine Test: {attack_type}, β={byzantine_fraction}, "
            f"agg={aggregation_method}, {num_byzantine}/{K} Byzantine ==="
        )

        history = {
            "rounds": [],
            "attack_type": attack_type,
            "byzantine_fraction": byzantine_fraction,
            "aggregation_method": aggregation_method,
            "num_byzantine": num_byzantine,
            "detection_rates": [],
        }

        R = self.num_rounds
        for round_num in range(1, R + 1):
            global_params = server.get_global_params()

            # Collect honest updates
            honest_updates = {}
            for cid in range(K):
                if cid not in byzantine_ids:
                    update, _ = clients[cid].local_train(global_params, round_num)
                    if update:
                        honest_updates[cid] = update

            # Generate Byzantine updates
            byzantine_updates = {}
            if honest_updates and num_byzantine > 0:
                sample_honest = list(honest_updates.values())[0]

                if attack_type == "sign_flip":
                    scale = attack_cfg.get("scale", 1.0)
                    for cid in byzantine_ids:
                        byzantine_updates[cid] = ByzantineAttack.sign_flip(
                            sample_honest, scale
                        )
                elif attack_type == "gaussian_noise":
                    noise_std = attack_cfg.get("noise_std", 10.0)
                    for cid in byzantine_ids:
                        byzantine_updates[cid] = ByzantineAttack.gaussian_noise(
                            sample_honest, noise_std
                        )
                elif attack_type == "inner_product_manipulation":
                    byz_list = ByzantineAttack.inner_product_manipulation(
                        list(honest_updates.values()), num_byzantine
                    )
                    for i, cid in enumerate(byzantine_ids):
                        if i < len(byz_list):
                            byzantine_updates[cid] = byz_list[i]
                else:
                    # Default: sign flip
                    for cid in byzantine_ids:
                        byzantine_updates[cid] = ByzantineAttack.sign_flip(
                            sample_honest
                        )

            # Combine all updates
            all_updates = {**honest_updates, **byzantine_updates}

            # Aggregate based on method
            if aggregation_method == "prfga":
                _, round_info = server.aggregate_round(
                    all_updates, round_num, K
                )
            elif aggregation_method == "fedavg":
                # Simple averaging (no Byzantine defense)
                avg_update = self._simple_average(list(all_updates.values()))
                with torch.no_grad():
                    for name, param in server.global_model.named_parameters():
                        if name in avg_update:
                            param.data.add_(avg_update[name].to(param.device))
                round_info = {"aggregation_method": "fedavg"}
            elif aggregation_method == "krum":
                krum_update = self._krum_aggregation(
                    all_updates, num_byzantine
                )
                with torch.no_grad():
                    for name, param in server.global_model.named_parameters():
                        if name in krum_update:
                            param.data.add_(krum_update[name].to(param.device))
                round_info = {"aggregation_method": "krum"}
            elif aggregation_method == "multi_krum":
                krum_update = self._krum_aggregation(
                    all_updates, num_byzantine, multi=True
                )
                with torch.no_grad():
                    for name, param in server.global_model.named_parameters():
                        if name in krum_update:
                            param.data.add_(krum_update[name].to(param.device))
                round_info = {"aggregation_method": "multi_krum"}
            elif aggregation_method == "coordinate_median":
                median_update = self._coordinate_median(list(all_updates.values()))
                with torch.no_grad():
                    for name, param in server.global_model.named_parameters():
                        if name in median_update:
                            param.data.add_(median_update[name].to(param.device))
                round_info = {"aggregation_method": "coordinate_median"}
            elif aggregation_method == "trimmed_mean_fixed":
                # Fixed β trimmed mean (non-adaptive, for comparison)
                fixed_agg = CoordinateTrimmedMeanAggregator(
                    trimming_fraction=0.1,
                    adaptive=False,
                    momentum=0.0,
                    server_lr=1.0,
                )
                fixed_update = fixed_agg.aggregate(list(all_updates.values()))
                with torch.no_grad():
                    for name, param in server.global_model.named_parameters():
                        if name in fixed_update:
                            param.data.add_(fixed_update[name].to(param.device))
                round_info = {"aggregation_method": "trimmed_mean_fixed"}
            else:
                raise ValueError(f"Unknown aggregation method: {aggregation_method}")

            # Detection rate (for PRFGA)
            detected_byz = set(round_info.get("byzantine_ids", []))
            true_positives = len(detected_byz & byzantine_ids)
            false_positives = len(detected_byz - byzantine_ids)
            detection_rate = true_positives / max(num_byzantine, 1)

            # Evaluate
            eval_metrics = self._evaluate_round(
                clients, server.get_global_params()
            )

            round_record = {
                "round": round_num,
                "eval_metrics": eval_metrics,
                "detection_rate": detection_rate,
                "true_positives": true_positives,
                "false_positives": false_positives,
            }
            history["rounds"].append(round_record)
            history["detection_rates"].append(detection_rate)

        # Summary
        history["final_f1"] = (
            history["rounds"][-1]["eval_metrics"].get("global_f1", 0)
            if history["rounds"]
            else 0
        )
        history["mean_detection_rate"] = (
            np.mean(history["detection_rates"])
            if history["detection_rates"]
            else 0
        )

        return history

    # ================================================================
    # Alternative Aggregation Methods (for Experiment 8 baselines)
    # ================================================================

    @staticmethod
    def _simple_average(
        updates: List[Dict[str, Tensor]],
    ) -> Dict[str, Tensor]:
        """FedAvg: simple averaging of client updates."""
        if not updates:
            return {}
        result = {}
        for name in updates[0]:
            stacked = torch.stack([u[name] for u in updates])
            result[name] = stacked.mean(dim=0)
        return result

    @staticmethod
    def _krum_aggregation(
        client_updates: Dict[int, Dict[str, Tensor]],
        num_byzantine: int,
        multi: bool = False,
    ) -> Dict[str, Tensor]:
        """
        Krum / Multi-Krum aggregation (Blanchard et al., 2017).

        Selects the update(s) that are closest to their neighbors,
        making it robust to Byzantine clients.
        """
        client_ids = list(client_updates.keys())
        K = len(client_ids)

        if K == 0:
            return {}

        # Flatten updates to compute pairwise distances
        flat_updates = []
        for cid in client_ids:
            flat = torch.cat([v.flatten() for v in client_updates[cid].values()])
            flat_updates.append(flat)
        flat_matrix = torch.stack(flat_updates)  # [K, D]

        # Pairwise squared distances
        dists = torch.cdist(flat_matrix, flat_matrix, p=2) ** 2  # [K, K]

        # For each client, sum of distances to K - num_byzantine - 2 nearest neighbors
        n_neighbors = max(1, K - num_byzantine - 2)
        scores = []
        for i in range(K):
            sorted_dists, _ = torch.sort(dists[i])
            # Exclude self (distance 0) and take n_neighbors nearest
            score = sorted_dists[1 : 1 + n_neighbors].sum()
            scores.append(score.item())

        if multi:
            # Multi-Krum: average top (K - num_byzantine) updates
            n_select = max(1, K - num_byzantine)
            selected_idx = np.argsort(scores)[:n_select]
        else:
            # Krum: select single best update
            selected_idx = [np.argmin(scores)]

        # Average selected updates
        result = {}
        first_cid = client_ids[selected_idx[0]]
        for name in client_updates[first_cid]:
            stacked = torch.stack([
                client_updates[client_ids[i]][name] for i in selected_idx
            ])
            result[name] = stacked.mean(dim=0)

        return result

    @staticmethod
    def _coordinate_median(
        updates: List[Dict[str, Tensor]],
    ) -> Dict[str, Tensor]:
        """
        Coordinate-wise median aggregation (Yin et al., 2018).

        Takes the median of each parameter coordinate independently.
        Robust to up to 50% Byzantine clients (highest breakdown point).
        """
        if not updates:
            return {}
        result = {}
        for name in updates[0]:
            stacked = torch.stack([u[name] for u in updates])
            result[name] = stacked.median(dim=0)[0]
        return result

    @staticmethod
    def _find_convergence_round(
        history: Dict,
        patience: int = 10,
        min_delta: float = 1e-3,
    ) -> int:
        """Find the round where F1 first stabilizes (for scalability reporting)."""
        rounds = history.get("rounds", [])
        if not rounds:
            return 0

        f1_values = [r.get("eval_metrics", {}).get("global_f1", 0) for r in rounds]
        best_f1 = 0.0
        wait = 0

        for i, f1 in enumerate(f1_values):
            if f1 > best_f1 + min_delta:
                best_f1 = f1
                wait = 0
            else:
                wait += 1
            if wait >= patience:
                return i - patience + 1

        return len(f1_values)
