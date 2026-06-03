"""
================================================================================
privacy.py — Privacy Mechanisms and the Bounded-Sensitivity Defense
================================================================================

This module defines the privacy mechanism abstraction and four concrete
mechanisms. They are the *defender's* side of the Stackelberg game played
against the Strategic Temporal Adversary in ``adversary.py``.

The four mechanisms form a deliberate hierarchy that traces the paper's
analytical arc — vulnerability, a naïve defense that fails, and the
principled defense that succeeds:

    1.  ``StandardGaussianMechanism`` — reference baseline
        Worst-case global-sensitivity Gaussian noise. The reference of the
        DP-on-graphs literature. No temporal structure → invulnerable to
        STA (because the adversary's timing has no effect on σ) but with
        catastrophic utility loss at practical ε.

    2.  ``TemporalNeighborhoodPrivacy`` — the *attackable* mechanism
        Per-node sensitivity weighted by an exponential temporal kernel
        K(d) = exp(-α d). When a node's neighbours have temporally diverse
        timestamps the summed sensitivity S(v,t) is much smaller than the
        degree |N(v)| the standard mechanism calibrates to, so the per-node
        noise can be substantially smaller than the degree-calibrated baseline
        (the exact factor depends on the timestamp distribution and α; see the
        per-node-reduction caveat in :class:`BoundedTemporalPrivacy` for why a
        rigorous *privacy* statement about this reduction is non-trivial).
        Susceptible to the STA: an adversary who knows α (published with the
        mechanism) can provably amplify σ_v on their own nodes by clustering
        transaction timestamps near v's reference time.

    3.  ``RandomizedTemporalPrivacy`` — the *naïve defense that fails*
        Tries to invalidate the adversary's gray-box knowledge of α by
        sampling α from a public distribution Q at each round. **This
        approach is included as a negative result**: we prove (Prop. 1 in
        the paper) that randomizing α at fixed mean α₀ *strictly increases*
        the adversary's expected attack value relative to deterministic
        α₀. The proof is two lines: V(c) is monotone-increasing in c, and
        by Jensen on α (since exp(-α d) is convex in α),
        c̄ ≥ c(E[α]) pointwise, hence V(c̄) ≥ V(c(E[α])). Crucially, this
        also degrades honest-node utility for the same reason. Naïve
        randomisation is therefore *strictly Pareto-dominated*.

    4.  ``BoundedTemporalPrivacy`` — the *principled defense*
        Caps per-node sensitivity at a hyperparameter S_cap by setting
        σ_v = C · min(S(v,t), S_cap) · σ_base, with a unit lower floor for
        nodes that have any incoming edge. The unit floor is exactly the
        worst-case single-edge sensitivity C·K(0)=C, so σ_v never drops below
        the sound standard-Gaussian scale; the *robustness* claim — that the
        adversary can inflate S(v,t) only up to S_cap and no further, hard-
        capping σ_v_adv at C·S_cap·σ_base — is unconditional. The full
        (ε,δ)-DP statement for the per-node *reduction* is more delicate than a
        one-line argument because σ_v is data-dependent; see the
        "Privacy guarantee (scope and assumptions)" section of
        :class:`BoundedTemporalPrivacy` for the precise conditions and the two
        standard ways (uniform calibration, or smooth-sensitivity / PTR) to
        discharge it. Honest nodes with S ≤ S_cap retain the temporal-decay
        utility benefit; only nodes with extreme S forfeit some of it.

Privacy-accounting infrastructure (Rényi DP composition with subsampling
amplification) lives in :class:`RenyiAccountant`.

Design principles
-----------------
* **Mechanism-agnostic adversary integration.** Each mechanism exposes a
  ``get_public_kernel()`` returning an object with an ``evaluate(d)`` method.
  The adversary in ``adversary.py`` consumes this duck-typed interface, so
  the *same* adversary code attacks all four mechanisms unchanged.

* **Round semantics.** ``start_round()`` samples any per-round randomness
  (no-op for deterministic mechanisms). All subsequent calls within the
  round see the same realisation. ``step_accounting()`` accumulates the
  per-round Rényi cost and closes the round.

* **State isolation.** The mechanism's randomness uses its own
  ``np.random.Generator``. It does not read or write the global random
  state. Two mechanisms with the same seed produce identical α sequences.

* **No coupling to model code.** Mechanisms operate on tensors and return
  tensors. There is no reference to ``nn.Module``, no submodule hooks,
  no coupling to a particular GNN. This is the property that makes the
  experiments swappable and the paper's claims falsifiable.

Author: Anonymous (triple-blind review)
================================================================================
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

# PyTorch is used only inside the mechanisms' tensor operations
# (``compute_sensitivity`` / ``apply_noise``) and in the module self-test. It is
# imported lazily at those call sites so that the privacy *analysis* surface —
# the public kernels, the Renyi accountant, and the Jensen negative result used
# by the paper's theory curves — can be imported and exercised in a pure-NumPy
# environment (no PyTorch, no GPU). ``Tensor`` is referenced only in type
# annotations, which ``from __future__ import annotations`` keeps as strings, so
# it is imported under TYPE_CHECKING only.
if TYPE_CHECKING:  # pragma: no cover - typing only
    from torch import Tensor

logger = logging.getLogger(__name__)


# ============================================================================
# Section 1.  Abstract mechanism interface
# ============================================================================

class MechanismRole(Enum):
    """Conceptual role of the mechanism in the paper's narrative."""
    BASELINE_GLOBAL_SENSITIVITY = "baseline"     # standard Gaussian
    ATTACKABLE_TEMPORAL = "attackable"           # TNP
    NAIVE_DEFENSE_FAILS = "naive_defense"        # RandomizedTNP (negative result)
    PRINCIPLED_DEFENSE = "defense"               # BoundedTNP


@dataclass(frozen=True)
class PrivacyBudget:
    """A target (ε, δ)-DP budget for a training run.

    Attributes
    ----------
    epsilon : float
        Target cumulative ε.  Must be > 0.
    delta : float
        Target δ.  Must be in (0, 1).  Practical recommendation: δ < 1/N
        where N is the size of the private dataset.
    """
    epsilon: float
    delta: float

    def __post_init__(self) -> None:
        if self.epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")
        if not (0 < self.delta < 1):
            raise ValueError(f"delta must be in (0, 1), got {self.delta}")


class PrivacyMechanism(ABC):
    """Abstract base class for all privacy mechanisms.

    The contract every subclass must satisfy is intentionally narrow.

    Lifecycle of a single round
    ---------------------------
    1. ``start_round(round_idx)`` — sample per-round private parameters
       (e.g. α for the randomized defense).
    2. ``compute_sensitivity(...)`` — returns per-node sensitivity values
       under the current round's parameters.
    3. ``calibrate_noise(...)`` — returns per-node σ values.
    4. ``apply_noise(...)`` — perturbs node embeddings in-place (modulo
       the standard PyTorch idiom of returning a new tensor).
    5. ``step_accounting(...)`` — accumulates the per-round RDP cost and
       advances ``cumulative_epsilon``.

    The adversary interacts only with ``get_public_kernel()`` and
    ``get_public_parameters()`` — *anything else is private under the
    Kerckhoffs assumption*.
    """

    role: MechanismRole  # set by subclass

    def __init__(
        self,
        budget: PrivacyBudget,
        clipping_bound_init: float = 1.0,
        clipping_bound_min: float = 0.1,
        clipping_bound_max: float = 10.0,
        rng_seed: Optional[int] = None,
    ) -> None:
        self.budget = budget
        # Standard Gaussian DP noise multiplier σ = √(2 ln(1.25/δ)) / ε.
        # This is the *per-call* (ε, δ)-DP scale [Dwork & Roth, 2014, Thm 3.22].
        # Tighter cumulative cost across rounds is tracked separately by RDP.
        self._base_noise_multiplier = math.sqrt(
            2.0 * math.log(1.25 / budget.delta)
        ) / budget.epsilon

        # Adaptive-clipping state. Privacy-neutral (post-processing of the
        # private quantity), so we do not charge against the budget.
        self._clipping_bound = float(clipping_bound_init)
        self._clipping_min = float(clipping_bound_min)
        self._clipping_max = float(clipping_bound_max)
        self._grad_norm_ema = 1.0

        # Per-round private state. Subclasses fill it on start_round().
        self._round_idx: int = -1
        self._round_open: bool = False

        # Accountant tracking cumulative privacy cost.
        self.accountant = RenyiAccountant()

        # Reproducible mechanism RNG (NOT global). For the randomized
        # defense this drives the α sampling per round.
        self._rng = np.random.default_rng(rng_seed)

    # ------------------------------------------------------------------ API

    @property
    def base_noise_multiplier(self) -> float:
        """The standard Gaussian (ε, δ)-DP multiplier √(2 ln(1.25/δ))/ε."""
        return self._base_noise_multiplier

    @property
    def cumulative_epsilon(self) -> float:
        """ε spent so far under tight RDP accounting at the target δ."""
        return self.accountant.get_epsilon(self.budget.delta)

    @property
    def budget_exhausted(self) -> bool:
        return self.cumulative_epsilon >= self.budget.epsilon

    def start_round(self, round_idx: int) -> None:
        """Begin a new round. Subclasses may override to sample randomness;
        the base implementation just tracks the round counter.
        """
        if self._round_open:
            raise RuntimeError(
                f"start_round({round_idx}) called while round {self._round_idx} "
                f"is still open. Call step_accounting() first."
            )
        self._round_idx = round_idx
        self._round_open = True

    def step_accounting(
        self,
        noise_multiplier: float,
        sample_rate: float,
        steps: int = 1,
    ) -> None:
        """Close the current round; add its RDP cost to the accountant.

        Parameters
        ----------
        noise_multiplier : float
            The effective σ used in this round's Gaussian noise.
            (For RTP this is identical to the base multiplier; the per-bin
            scale variation is handled by the sensitivity computation, not
            by changing σ_base.)
        sample_rate : float
            The Poisson/uniform subsampling rate q ∈ (0, 1].
        steps : int
            Number of SGD steps within the round (typically equal to the
            number of minibatches consumed).
        """
        if not self._round_open:
            raise RuntimeError("step_accounting() called without an open round.")
        self.accountant.step(
            noise_multiplier=noise_multiplier,
            sample_rate=sample_rate,
            steps=steps,
        )
        self._round_open = False

    # ------------------------------------------------------------ abstract

    @abstractmethod
    def compute_sensitivity(
        self,
        edge_index: Tensor,
        timestamps: Tensor,
        target_time: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """Return [num_nodes] sensitivity values for the current round."""
        ...

    @abstractmethod
    def get_public_kernel(self) -> "PublicKernel":
        """Return an object the *adversary* can use to reason about the
        defender's sensitivity calibration. Must implement
        ``evaluate(distances: np.ndarray) -> np.ndarray``.
        """
        ...

    @abstractmethod
    def get_public_parameters(self) -> Dict[str, float]:
        """The mechanism's public hyperparameters (those visible to the
        adversary under Kerckhoffs).  Used for transparent threat-model
        documentation in the paper's tables.
        """
        ...

    # ------------------------------------------------------------ concrete

    def calibrate_noise(
        self,
        sensitivities: Tensor,
        clipping_bound: Optional[float] = None,
    ) -> Tensor:
        """Per-node Gaussian noise scale  σ_v = C · S(v,t) · σ_base."""
        C = clipping_bound if clipping_bound is not None else self._clipping_bound
        return C * sensitivities * self._base_noise_multiplier

    def apply_noise(
        self,
        node_embeddings: Tensor,
        noise_scales: Tensor,
        training: bool = True,
    ) -> Tensor:
        """Add per-node Gaussian noise scaled by ``noise_scales``."""
        import torch  # lazy (see module header)
        if not training:
            return node_embeddings
        if noise_scales.dim() != 1 or noise_scales.size(0) != node_embeddings.size(0):
            raise ValueError(
                f"noise_scales shape {tuple(noise_scales.shape)} incompatible with "
                f"embeddings shape {tuple(node_embeddings.shape)}."
            )
        noise = torch.randn_like(node_embeddings)
        return node_embeddings + noise * noise_scales.unsqueeze(-1)

    def update_clipping_bound(self, observed_norm: float, quantile: float = 0.95,
                              ema_decay: float = 0.99) -> float:
        """Adaptive quantile-based clipping update.

        The EMA-tracked observed gradient norm is post-processing of the
        already-noised quantity in the federated trainer, so this incurs
        no extra privacy cost (post-processing immunity of DP).
        """
        self._grad_norm_ema = ema_decay * self._grad_norm_ema + (1 - ema_decay) * observed_norm
        new_bound = self._grad_norm_ema  # ≈ quantile of recent norms when ema is small
        new_bound = max(self._clipping_min, min(self._clipping_max, new_bound))
        self._clipping_bound = new_bound
        return new_bound

    @property
    def clipping_bound(self) -> float:
        return self._clipping_bound


# ============================================================================
# Section 2.  Public-kernel adapters (for the adversary)
# ============================================================================

class PublicKernel(ABC):
    """Anything that exposes ``evaluate(d)`` for a non-negative distance
    array. The exact same interface as :class:`adversary.SensitivityKernel`,
    so any mechanism's public kernel can be passed directly to an adversary.
    """

    @abstractmethod
    def evaluate(self, distances: np.ndarray) -> np.ndarray: ...

    @property
    @abstractmethod
    def family(self) -> str:
        """Human-readable family identifier for logs and figures."""
        ...


class ConstantKernel(PublicKernel):
    """K(d) = 1 for all d. The public kernel for the standard Gaussian
    mechanism: timing has no effect on σ, so to the adversary the kernel
    is identically 1 — the attack objective ⟨x, c⟩ is constant in x, and
    *no temporal scheduling improves it*. Verified in the experimental
    Vulnerability Study (§V of the paper) as a null-effect baseline.
    """
    family = "constant"  # type: ignore[assignment]

    def evaluate(self, distances: np.ndarray) -> np.ndarray:
        return np.ones_like(np.asarray(distances, dtype=np.float64))


class ExponentialKernel(PublicKernel):
    """K(d) = exp(-α d). The public kernel of TNP."""
    family = "exponential"  # type: ignore[assignment]

    def __init__(self, alpha: float, cutoff: float = math.inf) -> None:
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.alpha = float(alpha)
        self.cutoff = float(cutoff)

    def evaluate(self, distances: np.ndarray) -> np.ndarray:
        d = np.asarray(distances, dtype=np.float64)
        d = np.where(d <= self.cutoff, d, np.inf)
        return np.exp(-self.alpha * d)


class UniformMixtureExponentialKernel(PublicKernel):
    """The expected exponential kernel under α ~ Uniform[α_lo, α_hi].

    Closed form (derived directly from the MGF of α):

        c̄(d) = E_{α ~ U[α_lo, α_hi]}[exp(-α d)]
             =  (exp(-α_lo d) - exp(-α_hi d)) / ((α_hi - α_lo) · d)    for d > 0
             =  1                                                       for d = 0.

    Robustness analysis (CRUCIAL — read this before using as a defense)
    -------------------------------------------------------------------
    This kernel is the *adversary-visible* kernel when the defender uses
    :class:`RandomizedTemporalPrivacy`, i.e. samples α from Q each round.
    A natural intuition says "randomising α should make the attack
    harder." That intuition is WRONG and we record the counter-example
    here so the negative-result experiment in §V is well-grounded.

    For each fixed d > 0, exp(-α d) is *convex* in α (second derivative
    d² exp(-α d) > 0). Hence by Jensen,

        c̄(d) = E_α[exp(-α d)]  ≥  exp(-E[α] · d)  =  c(d; α_mid).

    Componentwise c̄ ≥ c(α_mid). The attack value V(c) = max_x ⟨x, c⟩
    subject to KL(x ‖ p) ≤ τ is monotone-increasing in each coordinate
    of c (the optimum x has x_k ≥ 0). Therefore

        V(c̄)  ≥  V(c(α_mid)),                                          (Prop. 1)

    with strict inequality whenever Q has nonzero variance. **Naive
    randomisation strictly hurts the defender at fixed mean α.** It also
    increases honest-node sensitivity by the same Jensen argument, so it
    is Pareto-dominated by the deterministic mechanism at α = E[α].

    The principled defense is :class:`BoundedTemporalPrivacy` (a
    sensitivity cap), not randomisation of α.

    Numerical stability
    -------------------
    For very small d, the formula
        (e^{-α_lo d} − e^{-α_hi d}) / ((α_hi − α_lo) · d)
    is a 0/0 form. We use the equivalent identity
        c̄(d) = exp(-α̃ d) · sinh(w d / 2) / (w d / 2),  α̃ = (α_lo+α_hi)/2,
                                                       w  = α_hi − α_lo,
    with a 4th-order Taylor branch for sinh(u)/u at u → 0, giving full
    f64 precision in that regime.
    """
    family = "mixture_uniform_exp"  # type: ignore[assignment]

    def __init__(self, alpha_low: float, alpha_high: float) -> None:
        if not (alpha_low > 0 and alpha_high > 0):
            raise ValueError("alpha_low and alpha_high must both be > 0.")
        if alpha_low > alpha_high:
            alpha_low, alpha_high = alpha_high, alpha_low
        self.alpha_low = float(alpha_low)
        self.alpha_high = float(alpha_high)

    def evaluate(self, distances: np.ndarray) -> np.ndarray:
        d = np.asarray(distances, dtype=np.float64)
        if np.any(d < 0):
            raise ValueError("Distances must be non-negative.")
        out = np.empty_like(d)

        width = self.alpha_high - self.alpha_low
        # Stable branch via Taylor: c̄(d) = exp(-α̃ d) · sinh(w d / 2) / (w d / 2),
        # where α̃ = (α_lo + α_hi) / 2 and w = α_hi - α_lo. This form has
        # no 0/0 issue and is monotonically continuous as d → 0.
        if width == 0.0:
            # Degenerate: identical to ExponentialKernel(alpha_low).
            return np.exp(-self.alpha_low * d)
        alpha_mid = 0.5 * (self.alpha_low + self.alpha_high)
        u = 0.5 * width * d
        # sinh(u)/u = 1 + u²/6 + u⁴/120 + ...
        small = u < 1e-3
        with np.errstate(divide="ignore", invalid="ignore"):
            sinhc = np.where(
                small,
                1.0 + u**2 / 6.0 + u**4 / 120.0,
                np.sinh(u) / np.where(u == 0.0, 1.0, u),
            )
        out = np.exp(-alpha_mid * d) * sinhc
        return out


# ============================================================================
# Section 3.  Rényi DP accountant
# ============================================================================

class RenyiAccountant:
    """Tight Rényi DP accountant for Gaussian-mechanism SGD with Poisson
    subsampling.

    Implements:
      *  Mironov (2017) — RDP definition and Gaussian-mechanism RDP cost.
      *  Wang, Balle, Kasiviswanathan (2019) — subsampled-RDP amplification.
      *  Balle, Barthe, Gaboardi (2020) — optimal RDP → (ε, δ) conversion.

    Composition is *additive* in Rényi divergence (across rounds), so we
    keep a running RDP curve over a discrete set of orders α and convert
    to (ε, δ) on demand. The set of orders is wide enough to bound the
    optimal-order conversion for any practical (ε, δ) target.
    """

    # Orders chosen to cover the regime relevant for ε ∈ [0.1, 10] at
    # δ ∈ [10⁻⁸, 10⁻³]. Includes both small (capturing strong subsampling
    # amplification at small σ) and large orders (tight high-ε regime).
    DEFAULT_ORDERS: Tuple[float, ...] = (
        1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0,
        16.0, 20.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 256.0,
    )

    def __init__(self, orders: Optional[Sequence[float]] = None) -> None:
        self.orders = tuple(orders) if orders is not None else self.DEFAULT_ORDERS
        if any(a <= 1 for a in self.orders):
            raise ValueError("All Rényi orders must be > 1.")
        # Running RDP cost per order.
        self._rdp = np.zeros(len(self.orders), dtype=np.float64)
        self._total_steps: int = 0

    # ------------------------------------------------------------ stepping

    def step(self, noise_multiplier: float, sample_rate: float, steps: int = 1) -> None:
        """Accumulate the RDP cost of ``steps`` Gaussian SGD steps at the
        given noise multiplier and subsampling rate.
        """
        if noise_multiplier <= 0:
            raise ValueError(f"noise_multiplier must be > 0, got {noise_multiplier}.")
        if not (0 < sample_rate <= 1):
            raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate}.")
        if steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}.")
        if steps == 0:
            return

        per_step = np.array([
            _subsampled_gaussian_rdp(order, sample_rate, noise_multiplier)
            for order in self.orders
        ])
        self._rdp += steps * per_step
        self._total_steps += steps

    # ------------------------------------------------------------ queries

    def get_epsilon(self, delta: float) -> float:
        """Best ε at the given δ via optimal-order RDP→DP conversion.

        Uses the Balle-Barthe-Gaboardi tight conversion:

            ε(α) = ρ(α) + log(1/δ) / (α - 1)

        and takes the minimum over the order grid.
        """
        if not (0 < delta < 1):
            raise ValueError(f"delta must be in (0, 1), got {delta}.")
        log_inv_delta = math.log(1.0 / delta)
        eps_candidates = self._rdp + log_inv_delta / (np.array(self.orders) - 1.0)
        return float(eps_candidates.min())

    def total_steps(self) -> int:
        return self._total_steps

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {
            "orders": np.array(self.orders),
            "rdp": self._rdp.copy(),
            "total_steps": np.array([self._total_steps]),
        }

    def reset(self) -> None:
        self._rdp[:] = 0.0
        self._total_steps = 0


def _subsampled_gaussian_rdp(order: float, q: float, sigma: float) -> float:
    """Subsampled-Gaussian RDP at Rényi order ``order`` for one step
    (Wang, Balle, Kasiviswanathan 2019; the closed-form upper bound used
    in Opacus).

    Implemented in log-space for numerical safety up to σ ≈ 100.
    """
    if q == 0.0:
        return 0.0
    if q == 1.0:
        # No subsampling — standard Gaussian RDP per Mironov (2017).
        return order / (2.0 * sigma ** 2)

    # For non-integer orders, fall back to integer-order upper bound at
    # ceil(order). For integer orders, use the closed-form binomial sum.
    int_order = int(math.ceil(order))
    # Use the well-known result:
    # RDP_q,σ(α) ≤ (1/(α−1)) · log( Σ_{k=0..α} C(α,k) (1−q)^{α−k} q^k
    #                              · exp((k²−k) / (2σ²)) )
    log_terms = []
    for k in range(int_order + 1):
        # Log of one term:
        log_bin = (
            math.lgamma(int_order + 1)
            - math.lgamma(k + 1)
            - math.lgamma(int_order - k + 1)
        )
        log_q = k * math.log(q) if q > 0 else (-math.inf if k > 0 else 0.0)
        log_1mq = (int_order - k) * math.log1p(-q) if q < 1 else (-math.inf if k < int_order else 0.0)
        gauss_term = (k * k - k) / (2.0 * sigma * sigma)
        log_terms.append(log_bin + log_q + log_1mq + gauss_term)
    # Log-sum-exp.
    m = max(log_terms)
    lse = m + math.log(sum(math.exp(t - m) for t in log_terms))
    return lse / (int_order - 1)


# ============================================================================
# Section 4.  Mechanism 1 — Standard Gaussian (global sensitivity baseline)
# ============================================================================

class StandardGaussianMechanism(PrivacyMechanism):
    """The literature baseline. σ_v = C · |N(v)| · σ_base. Every node gets
    the same scale up to its degree, so the adversary's timing choices have
    no effect on σ.
    """

    role = MechanismRole.BASELINE_GLOBAL_SENSITIVITY

    def compute_sensitivity(
        self,
        edge_index: Tensor,
        timestamps: Tensor,
        target_time: Tensor,
        num_nodes: int,
    ) -> Tensor:
        import torch  # lazy (see module header)
        dst = edge_index[1]
        # Worst-case sensitivity = node degree (one edge perturbation
        # changes one neighbor; bound by all neighbors).
        ones = torch.ones_like(dst, dtype=torch.float32)
        degree = torch.zeros(num_nodes, device=edge_index.device, dtype=torch.float32)
        degree.index_add_(0, dst, ones)
        return degree.clamp(min=1.0)  # min 1 so isolated nodes still get noise

    def get_public_kernel(self) -> PublicKernel:
        return ConstantKernel()

    def get_public_parameters(self) -> Dict[str, float]:
        return {
            "epsilon_target": self.budget.epsilon,
            "delta_target": self.budget.delta,
            "base_noise_multiplier": self._base_noise_multiplier,
        }


# ============================================================================
# Section 5.  Mechanism 2 — Temporal Neighborhood Privacy (attackable)
# ============================================================================

class TemporalNeighborhoodPrivacy(PrivacyMechanism):
    """The attackable mechanism. Identical math to the original TNP in
    ``models.py`` but with privacy logic decoupled from model code so we
    can swap mechanisms freely in experiments.

    Public parameters (known to the adversary): epsilon, delta, alpha,
    clipping bounds. Private: per-round Gaussian noise samples.
    """

    role = MechanismRole.ATTACKABLE_TEMPORAL

    def __init__(
        self,
        budget: PrivacyBudget,
        decay_alpha: float = 0.1,
        cutoff: float = math.inf,
        clipping_bound_init: float = 1.0,
        clipping_bound_min: float = 0.1,
        clipping_bound_max: float = 10.0,
        rng_seed: Optional[int] = None,
    ) -> None:
        super().__init__(budget, clipping_bound_init, clipping_bound_min,
                         clipping_bound_max, rng_seed)
        if decay_alpha <= 0:
            raise ValueError(f"decay_alpha must be > 0, got {decay_alpha}.")
        self.decay_alpha = float(decay_alpha)
        self.cutoff = float(cutoff)

    def compute_sensitivity(
        self,
        edge_index: Tensor,
        timestamps: Tensor,
        target_time: Tensor,
        num_nodes: int,
    ) -> Tensor:
        import torch  # lazy (see module header)
        dst = edge_index[1]
        if target_time.dim() == 0:
            dist = (target_time - timestamps).abs()
        else:
            dist = (target_time[dst] - timestamps).abs()
        if math.isfinite(self.cutoff):
            dist = torch.where(
                dist <= self.cutoff, dist,
                torch.full_like(dist, float("inf"))
            )
        weights = torch.exp(-self.decay_alpha * dist)
        sens = torch.zeros(num_nodes, device=edge_index.device, dtype=weights.dtype)
        sens.index_add_(0, dst, weights)
        # Local-sensitivity floor: one edge changes the summed statistic by at
        # most K(0)=1, so any node with an incoming edge must receive at least
        # sigma = C * 1 * sigma_base of noise for the per-round (eps,delta)-DP
        # guarantee to hold (matching StandardGaussianMechanism's min=1.0 and
        # the proof in the paper). Isolated nodes carry no neighbour data and
        # stay at 0. (An earlier version floored at 1e-8, which under-noised
        # nodes whose single edge was far from t* and broke the guarantee.)
        has_in = torch.zeros(num_nodes, device=edge_index.device, dtype=weights.dtype)
        has_in.index_add_(0, dst, torch.ones_like(weights))
        sens = torch.where(has_in > 0, sens.clamp(min=1.0), sens)
        return sens

    def get_public_kernel(self) -> PublicKernel:
        return ExponentialKernel(alpha=self.decay_alpha, cutoff=self.cutoff)

    def get_public_parameters(self) -> Dict[str, float]:
        return {
            "epsilon_target": self.budget.epsilon,
            "delta_target": self.budget.delta,
            "alpha": self.decay_alpha,
            "cutoff": self.cutoff,
            "base_noise_multiplier": self._base_noise_multiplier,
        }


# ============================================================================
# Section 6.  Mechanism 3 — Randomized Temporal Privacy (THE DEFENSE)
# ============================================================================

class AlphaSamplingDistribution(Enum):
    """The publicly-known family from which the defender draws α each
    round. The *distribution* is public; the per-round *realization* is
    private to the defender.
    """
    UNIFORM = "uniform"
    LOG_UNIFORM = "log_uniform"


@dataclass(frozen=True)
class RandomizedAlphaConfig:
    """Specification of Q, the defender's α-sampling distribution.

    Attributes
    ----------
    alpha_low, alpha_high : float
        Support of α. Must satisfy 0 < alpha_low < alpha_high.
    distribution : AlphaSamplingDistribution
        Family of Q.
    """
    alpha_low: float
    alpha_high: float
    distribution: AlphaSamplingDistribution = AlphaSamplingDistribution.UNIFORM

    def __post_init__(self) -> None:
        if not (0 < self.alpha_low < self.alpha_high):
            raise ValueError(
                f"Require 0 < alpha_low < alpha_high; got "
                f"({self.alpha_low}, {self.alpha_high})."
            )


class RandomizedTemporalPrivacy(PrivacyMechanism):
    """The *naive* defense — the tempting move that provably fails.

    This mechanism implements the obvious response to the STA: each round,
    the defender draws α from a publicly-known distribution Q on
    (α_low, α_high) and computes the per-node temporal sensitivity using
    that round's α. The intuition is that an adversary who cannot observe
    the realised α must hedge across the support of Q.

    We include this mechanism *as a negative-result baseline*. The paper's
    Proposition 1 establishes that this mechanism is strictly Pareto-
    dominated by deterministic TNP at α = E[α]:

        Attack robustness:  V(c̄(Q))  ≥  V(c(E[α]))      [Prop. 1, eq. 7]
        Honest utility:     ⟨p_honest, c̄(Q)⟩  ≥  ⟨p_honest, c(E[α])⟩
                                                        [Prop. 1, eq. 8]

    Both inequalities follow from Jensen on the α-convex function
    exp(-α d): randomising α at fixed mean inflates the per-bin sensitivity
    expectation, which (a) gives the adversary a strictly larger attack
    objective, and (b) gives honest nodes strictly more noise. The
    detailed analysis lives in :class:`UniformMixtureExponentialKernel`.

    The principled defense is :class:`BoundedTemporalPrivacy`. We retain
    this class so the negative-result experiment ("Mechanism (3) does not
    help; mechanism (4) does") is implementable in the same harness.

    Privacy guarantee
    -----------------
    Conditioned on a realisation α this is exactly TNP-with-α, so it inherits
    TNP's per-round guarantee — *including the same data-dependent-scale caveat*
    documented in :class:`BoundedTemporalPrivacy` (the unit floor secures the
    sound noise lower bound; a rigorous statement about the per-node reduction
    needs the smooth-sensitivity / propose-test-release treatment described
    there). The α-randomisation adds nothing on top of that: Q is *public
    randomness*, so by post-processing immunity it does not change the per-round
    (ε, δ) guarantee, and RDP composition over rounds proceeds independently of α
    because σ_base is α-independent — only the per-node scale S(v, t; α) varies
    between rounds. (The purpose of this mechanism is the *negative* result of
    Prop. 1, not a privacy improvement.)
    """

    role = MechanismRole.NAIVE_DEFENSE_FAILS

    def __init__(
        self,
        budget: PrivacyBudget,
        alpha_config: RandomizedAlphaConfig,
        cutoff: float = math.inf,
        clipping_bound_init: float = 1.0,
        clipping_bound_min: float = 0.1,
        clipping_bound_max: float = 10.0,
        rng_seed: Optional[int] = None,
    ) -> None:
        super().__init__(budget, clipping_bound_init, clipping_bound_min,
                         clipping_bound_max, rng_seed)
        self.alpha_config = alpha_config
        self.cutoff = float(cutoff)
        # Private state — the realized α this round.
        self._current_alpha: Optional[float] = None
        # Trail of realized α values for the paper's diagnostics.
        self._alpha_history: List[float] = []

    # ----------------------------------------------------------- sampling

    def _sample_alpha(self) -> float:
        """Draw one α from Q using the mechanism's private RNG."""
        lo, hi = self.alpha_config.alpha_low, self.alpha_config.alpha_high
        kind = self.alpha_config.distribution
        if kind is AlphaSamplingDistribution.UNIFORM:
            return float(self._rng.uniform(lo, hi))
        if kind is AlphaSamplingDistribution.LOG_UNIFORM:
            return float(math.exp(self._rng.uniform(math.log(lo), math.log(hi))))
        raise AssertionError(f"Unhandled distribution {kind}")  # pragma: no cover

    # ----------------------------------------------------------- lifecycle

    def start_round(self, round_idx: int) -> None:
        super().start_round(round_idx)
        self._current_alpha = self._sample_alpha()
        self._alpha_history.append(self._current_alpha)
        logger.debug("RTP round %d: sampled α=%.6f", round_idx, self._current_alpha)

    def step_accounting(
        self,
        noise_multiplier: float,
        sample_rate: float,
        steps: int = 1,
    ) -> None:
        # Round-end housekeeping: clear the realized α so a subsequent
        # compute_sensitivity() call without start_round() would error.
        super().step_accounting(noise_multiplier, sample_rate, steps)
        self._current_alpha = None

    # ----------------------------------------------------------- mechanism

    def compute_sensitivity(
        self,
        edge_index: Tensor,
        timestamps: Tensor,
        target_time: Tensor,
        num_nodes: int,
    ) -> Tensor:
        import torch  # lazy (see module header)
        if self._current_alpha is None:
            raise RuntimeError(
                "compute_sensitivity() called outside an open round. Call "
                "start_round(round_idx) first so RTP can sample α."
            )
        alpha = self._current_alpha
        dst = edge_index[1]
        if target_time.dim() == 0:
            dist = (target_time - timestamps).abs()
        else:
            dist = (target_time[dst] - timestamps).abs()
        if math.isfinite(self.cutoff):
            dist = torch.where(
                dist <= self.cutoff, dist,
                torch.full_like(dist, float("inf"))
            )
        weights = torch.exp(-alpha * dist)
        sens = torch.zeros(num_nodes, device=edge_index.device, dtype=weights.dtype)
        sens.index_add_(0, dst, weights)
        # Apply the SAME unit local-sensitivity floor as TNP / BoundedTNP: one
        # edge changes the summed statistic by at most K(0)=1, so a node with an
        # incoming edge must receive at least sigma = C * 1 * sigma_base of noise.
        # A previous version floored at 1e-8 here, which under-noised nodes whose
        # single edge was far from t* and was inconsistent with the other
        # mechanisms. RTP is the *negative-result baseline*, but it must still be
        # a valid mechanism for the head-to-head comparison in the paper to be
        # fair (otherwise its losses could be attributed to a noise bug rather
        # than to the Jensen effect the experiment is designed to isolate).
        has_in = torch.zeros(num_nodes, device=edge_index.device, dtype=weights.dtype)
        has_in.index_add_(0, dst, torch.ones_like(weights))
        sens = torch.where(has_in > 0, sens.clamp(min=1.0), sens)
        return sens

    def get_public_kernel(self) -> PublicKernel:
        if self.alpha_config.distribution is AlphaSamplingDistribution.UNIFORM:
            return UniformMixtureExponentialKernel(
                alpha_low=self.alpha_config.alpha_low,
                alpha_high=self.alpha_config.alpha_high,
            )
        # For log-uniform we approximate the mixture by numerical
        # quadrature in the kernel itself (a separate adapter class would
        # also work; we keep this file modular by defining it inline).
        return _NumericalMixtureKernel(
            alpha_samples=np.exp(np.linspace(
                math.log(self.alpha_config.alpha_low),
                math.log(self.alpha_config.alpha_high),
                64,
            )),
            family_name="mixture_loguniform_exp",
        )

    def get_public_parameters(self) -> Dict[str, float]:
        return {
            "epsilon_target": self.budget.epsilon,
            "delta_target": self.budget.delta,
            "alpha_low": self.alpha_config.alpha_low,
            "alpha_high": self.alpha_config.alpha_high,
            "alpha_distribution": float(
                0.0 if self.alpha_config.distribution is AlphaSamplingDistribution.UNIFORM else 1.0
            ),
            "cutoff": self.cutoff,
            "base_noise_multiplier": self._base_noise_multiplier,
        }

    # ----------------------------------------------------------- diagnostics

    @property
    def realized_alpha(self) -> Optional[float]:
        """The α realized for the *currently open* round (None outside)."""
        return self._current_alpha

    @property
    def alpha_history(self) -> List[float]:
        """The full history of realized α's. Released only after the run
        terminates — exposing it mid-run would leak per-round randomness
        the adversary is meant not to know.
        """
        return list(self._alpha_history)


class _NumericalMixtureKernel(PublicKernel):
    """Adapter for kernels not expressible in closed form (e.g. log-uniform
    α). Evaluates the expected kernel by averaging over a fixed sample of
    α values. The samples are deterministic given construction, so this
    object is hashable / cacheable on the adversary side.
    """

    def __init__(self, alpha_samples: np.ndarray, family_name: str) -> None:
        if alpha_samples.ndim != 1 or alpha_samples.size == 0:
            raise ValueError("alpha_samples must be a non-empty 1-D array.")
        if np.any(alpha_samples <= 0):
            raise ValueError("alpha_samples must all be > 0.")
        self._alpha = alpha_samples.astype(np.float64)
        self._family = family_name

    @property
    def family(self) -> str:
        return self._family

    def evaluate(self, distances: np.ndarray) -> np.ndarray:
        d = np.asarray(distances, dtype=np.float64).reshape(-1)
        # Outer product avoids a Python loop: shape (K, A).
        contrib = np.exp(-np.outer(d, self._alpha))  # (K, A)
        return contrib.mean(axis=1).reshape(np.asarray(distances).shape)


# ============================================================================
# Section 7.  Mechanism 4 — Bounded Temporal Privacy (THE DEFENSE)
# ============================================================================

class BoundedTemporalPrivacy(PrivacyMechanism):
    """The principled defense (Contribution 2 of the paper).

    Identical to TNP except the per-node sensitivity is *capped from
    above* by a hyperparameter S_cap:

        σ_v  =  C · min( S(v, t),  S_cap ) · σ_base.                   (4)

    Privacy guarantee (scope and assumptions)
    ------------------------------------------
    Under edge-level adjacency (D, D' differ in a single transaction), the
    worst-case L2 sensitivity of a released node embedding to one edge is
    bounded by C·K(0) = C, *independent of the data*: a single edge contributes
    at most C·K(dist) ≤ C·K(0) to h_v. The unit floor (any node with an incoming
    edge gets sensitivity ≥ 1) therefore guarantees σ_v ≥ C·σ_base — at least the
    noise the standard Gaussian mechanism requires for that worst-case
    sensitivity. For a *fixed* scale, adding more noise than this never weakens
    privacy.

    Caveat — the per-node REDUCTION is not (ε,δ)-DP by the textbook argument.
    Because σ_v is a function of the private data (it scales with S(v,t)), the
    per-round mechanism is not automatically (ε,δ)-DP via the standard Gaussian-
    mechanism analysis: for adjacent D, D' the output laws
    N(h_v(D), σ_v(D)²) and N(h_v(D'), σ_v(D')²) differ in *variance* as well as
    in mean, and the privacy-loss random variable in the larger-σ → smaller-σ
    direction is heavy-tailed in the variance ratio (bounded only by ~S_cap).
    A rigorous (ε,δ)-DP statement for the data-dependent reduction therefore
    requires ONE of:
      (a) the conservative data-independent calibration σ_v = C·S_cap·σ_base for
          every node — sound, but it forfeits the per-node reduction (it is just
          the standard Gaussian mechanism at sensitivity S_cap); or
      (b) a smooth-sensitivity / propose-test-release construction in which the
          calibrating statistic S(v,t) — which has global sensitivity ≤ K(0)=1 —
          is itself released under a small DP budget and σ_v is calibrated to the
          noised value, after which the calibration is post-processing.
    Do NOT state a one-line "smooth sensitivity ≤ K(0)=1 ⇒ DP" proof: that bounds
    the sensitivity of the scalar S, not the leakage from a data-dependent noise
    scale on h_v. RDP composition over rounds (via :class:`RenyiAccountant`) is
    orthogonal and applies once a sound per-round guarantee under (a) or (b) is
    fixed. The robustness guarantee below is unconditional and holds regardless
    of which of (a)/(b) is adopted.

    Robustness guarantee
    --------------------
    The adversary's attack can inflate S(v_adv, t) by clustering
    transactions near v_adv's reference time, but min(·, S_cap) hard-caps
    σ_v_adv at C · S_cap · σ_base regardless of attack budget. Formally,
    for any STA schedule with budget B and stealth τ,

        E[ σ_v_adv ]  ≤  C · S_cap · σ_base.                            (5)

    Compare to unbounded TNP where the right-hand side grows linearly
    in B. The defender's robustness budget is precisely S_cap.

    Utility guarantee
    -----------------
    For honest nodes with S(v, t) ≤ S_cap the mechanism is identical to
    TNP — the noise reduction from temporal decay is preserved. Only
    nodes whose honest sensitivity exceeds S_cap forfeit some noise
    reduction. In practice S_cap is calibrated to the upper quantile of
    the honest-S distribution (e.g. the 95th percentile observed during
    a held-out warmup phase), so this fraction is small.

    Choosing S_cap
    --------------
    Larger S_cap ⇒ more utility, weaker attack cap.
    Smaller S_cap ⇒ tighter attack cap, more honest-node noise.
    The (utility, robustness) Pareto frontier is reported in Fig. 4 of
    the paper.
    """

    role = MechanismRole.PRINCIPLED_DEFENSE

    def __init__(
        self,
        budget: PrivacyBudget,
        decay_alpha: float = 0.1,
        sensitivity_cap: float = 8.0,
        cutoff: float = math.inf,
        clipping_bound_init: float = 1.0,
        clipping_bound_min: float = 0.1,
        clipping_bound_max: float = 10.0,
        rng_seed: Optional[int] = None,
    ) -> None:
        super().__init__(budget, clipping_bound_init, clipping_bound_min,
                         clipping_bound_max, rng_seed)
        if decay_alpha <= 0:
            raise ValueError(f"decay_alpha must be > 0, got {decay_alpha}.")
        if sensitivity_cap <= 0:
            raise ValueError(f"sensitivity_cap must be > 0, got {sensitivity_cap}.")
        self.decay_alpha = float(decay_alpha)
        self.sensitivity_cap = float(sensitivity_cap)
        self.cutoff = float(cutoff)

    def compute_sensitivity(
        self,
        edge_index: Tensor,
        timestamps: Tensor,
        target_time: Tensor,
        num_nodes: int,
    ) -> Tensor:
        import torch  # lazy (see module header)
        dst = edge_index[1]
        if target_time.dim() == 0:
            dist = (target_time - timestamps).abs()
        else:
            dist = (target_time[dst] - timestamps).abs()
        if math.isfinite(self.cutoff):
            dist = torch.where(
                dist <= self.cutoff, dist,
                torch.full_like(dist, float("inf"))
            )
        weights = torch.exp(-self.decay_alpha * dist)
        sens = torch.zeros(num_nodes, device=edge_index.device, dtype=weights.dtype)
        sens.index_add_(0, dst, weights)
        # The defense clamps BOTH sides:
        #   * lower clamp = K(0) = 1.0 — the maximum contribution of a single
        #     edge (distance 0), i.e. the data-independent worst-case single-edge
        #     L2 sensitivity. Flooring here ensures sigma_v = C * 1 * sigma_base
        #     at minimum — the sound standard-Gaussian scale. Flooring at 1e-8
        #     (as an earlier version did) would give a node with a single
        #     far-away edge near-zero noise, dropping below that sound minimum.
        #     Nodes with no incoming edge are absent from `dst`, so they keep
        #     sens = 0 and are not perturbed (no private neighbour information).
        #     NB: this floor secures the *lower bound* on noise only; the full
        #     (eps,delta)-DP argument for the per-node reduction is the data-
        #     dependent-scale issue discussed in this class's docstring.
        #   * upper clamp = S_cap — the attack ceiling (robustness guarantee).
        sens = sens.clamp(max=self.sensitivity_cap)
        # Apply the unit floor only to nodes that actually have >=1 incoming
        # edge; isolated nodes stay at 0 (no neighbour data => no noise needed).
        has_in = torch.zeros(num_nodes, device=edge_index.device, dtype=weights.dtype)
        has_in.index_add_(0, dst, torch.ones_like(weights))
        sens = torch.where(has_in > 0, sens.clamp(min=1.0), sens)
        return sens

    def get_public_kernel(self) -> PublicKernel:
        # The adversary still sees the *base* exponential kernel — the cap
        # operates after summation, not on the per-edge contribution. This
        # is exactly why the cap defends: the adversary can still inflate
        # the sum up to S_cap, but no further, regardless of their schedule.
        return ExponentialKernel(alpha=self.decay_alpha, cutoff=self.cutoff)

    def get_public_parameters(self) -> Dict[str, float]:
        return {
            "epsilon_target": self.budget.epsilon,
            "delta_target": self.budget.delta,
            "alpha": self.decay_alpha,
            "sensitivity_cap": self.sensitivity_cap,
            "cutoff": self.cutoff,
            "base_noise_multiplier": self._base_noise_multiplier,
        }


# ============================================================================
# Section 8.  Factory
# ============================================================================

MECHANISM_REGISTRY: Dict[str, type] = {
    "standard":           StandardGaussianMechanism,
    "tnp":                TemporalNeighborhoodPrivacy,
    "randomized_tnp":     RandomizedTemporalPrivacy,     # naive defense (fails)
    "bounded_tnp":        BoundedTemporalPrivacy,        # principled defense
}


def build_mechanism(name: str, **kwargs) -> PrivacyMechanism:
    """Construct a mechanism by short name. Stable names are used in
    ``config.yaml`` and in the paper's tables and figure captions.
    """
    key = name.lower().strip()
    if key not in MECHANISM_REGISTRY:
        raise ValueError(
            f"Unknown mechanism {name!r}. Valid: {sorted(MECHANISM_REGISTRY)}"
        )
    return MECHANISM_REGISTRY[key](**kwargs)


# ============================================================================
# Section 9.  Module self-test
# ============================================================================

if __name__ == "__main__":
    import torch  # self-test only; the module imports without PyTorch

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # ---- 9.1: PublicKernel sanity --------------------------------------
    d = np.array([0.0, 1.0, 5.0, 20.0])
    k_const = ConstantKernel()
    k_exp = ExponentialKernel(alpha=0.1)
    k_mix = UniformMixtureExponentialKernel(alpha_low=0.05, alpha_high=0.2)

    assert np.allclose(k_const.evaluate(d), 1.0)
    assert np.all(k_exp.evaluate(d) <= 1.0 + 1e-12) and k_exp.evaluate(d)[0] == 1.0
    # Mixture must be bounded between the two extreme exponentials.
    k_lo = ExponentialKernel(alpha=0.05).evaluate(d)
    k_hi = ExponentialKernel(alpha=0.20).evaluate(d)
    mix = k_mix.evaluate(d)
    assert np.all(mix <= k_lo + 1e-12) and np.all(mix >= k_hi - 1e-12), \
        f"mixture not in [k_hi, k_lo]: mix={mix}, lo={k_lo}, hi={k_hi}"
    logger.info("[kernels] ConstantKernel, ExponentialKernel, UniformMixtureExp OK")

    # ---- 9.2: Prop. 1 — mixture dominates midpoint-α (negative result) -
    # The naïve "randomise α" defense provably FAILS: c̄(d) ≥ c(d; E[α])
    # pointwise by Jensen on the α-convex function exp(-α d). This is the
    # counter-example that motivates BoundedTemporalPrivacy.
    D = 10.0
    alpha_mid = 0.125
    c_mid = math.exp(-alpha_mid * D)               # c(D; mid α)
    c_bar = float(k_mix.evaluate(np.array([D]))[0])  # c̄(D) under U[0.05, 0.20]
    assert c_bar >= c_mid, (
        f"Jensen inequality violated: c̄(D)={c_bar}, c(D; mid)={c_mid}"
    )
    logger.info(
        "[neg result] c̄(D=%g) = %.4f  ≥  c(D; α_mid) = %.4f  →  "
        "randomising α STRICTLY INCREASES adversary objective (Prop. 1)",
        D, c_bar, c_mid,
    )

    # ---- 9.3: RDP accountant returns sane (ε, δ) -----------------------
    acct = RenyiAccountant()
    # 1000 steps at σ=2, q=0.01 — a typical DP-SGD setting.
    acct.step(noise_multiplier=2.0, sample_rate=0.01, steps=1000)
    eps = acct.get_epsilon(delta=1e-5)
    assert 0.1 < eps < 10.0, f"unreasonable ε: {eps}"
    logger.info("[accountant] 1000 steps, σ=2, q=0.01, δ=1e-5  →  ε = %.4f", eps)
    # Sanity: more steps ⇒ larger ε.
    acct2 = RenyiAccountant()
    acct2.step(noise_multiplier=2.0, sample_rate=0.01, steps=10_000)
    eps2 = acct2.get_epsilon(delta=1e-5)
    assert eps2 > eps, f"ε did not grow with steps: {eps} → {eps2}"
    logger.info("[accountant] 10000 steps                       →  ε = %.4f", eps2)

    # ---- 9.4: Mechanism lifecycle round-trip (all four mechanisms) -----
    budget = PrivacyBudget(epsilon=1.0, delta=1e-5)

    for name, kwargs in [
        ("standard", {"budget": budget, "rng_seed": 0}),
        ("tnp", {"budget": budget, "decay_alpha": 0.1, "rng_seed": 0}),
        ("randomized_tnp", {
            "budget": budget,
            "alpha_config": RandomizedAlphaConfig(
                alpha_low=0.05, alpha_high=0.2,
                distribution=AlphaSamplingDistribution.UNIFORM,
            ),
            "rng_seed": 0,
        }),
        ("bounded_tnp", {
            "budget": budget, "decay_alpha": 0.1,
            "sensitivity_cap": 2.0, "rng_seed": 0,
        }),
    ]:
        mech = build_mechanism(name, **kwargs)
        mech.start_round(round_idx=0)
        # Build a tiny synthetic graph: 5 nodes, 6 edges, 4-dim embeddings.
        ei = torch.tensor([[0, 0, 1, 2, 3, 4],
                           [1, 2, 3, 3, 4, 0]], dtype=torch.long)
        ts = torch.tensor([0.0, 1.0, 5.0, 10.0, 20.0, 50.0])
        t_star = torch.tensor(50.0)
        N = 5
        sens = mech.compute_sensitivity(ei, ts, t_star, num_nodes=N)
        assert sens.shape == (N,)
        sigma = mech.calibrate_noise(sens)
        assert sigma.shape == (N,)
        embeddings = torch.zeros(N, 4)
        noised = mech.apply_noise(embeddings, sigma, training=True)
        assert noised.shape == embeddings.shape
        mech.step_accounting(noise_multiplier=mech.base_noise_multiplier,
                             sample_rate=0.5, steps=1)
        logger.info(
            "[%-15s] sens=%.4f ± %.4f  σ=%.4f  cum_ε=%.4f  public_kernel=%s",
            name,
            float(sens.mean()), float(sens.std()),
            float(sigma.mean()),
            mech.cumulative_epsilon,
            mech.get_public_kernel().family,
        )

    # ---- 9.5: RTP α actually varies across rounds ----------------------
    rtp = build_mechanism(
        "randomized_tnp",
        budget=budget,
        alpha_config=RandomizedAlphaConfig(
            alpha_low=0.05, alpha_high=0.20,
            distribution=AlphaSamplingDistribution.UNIFORM,
        ),
        rng_seed=42,
    )
    sampled = []
    for r in range(8):
        rtp.start_round(r)
        sampled.append(rtp.realized_alpha)
        rtp.step_accounting(
            noise_multiplier=rtp.base_noise_multiplier, sample_rate=0.5, steps=1,
        )
    sampled_arr = np.array(sampled)
    assert sampled_arr.min() >= 0.05 - 1e-12
    assert sampled_arr.max() <= 0.20 + 1e-12
    assert sampled_arr.std() > 1e-3, "α did not vary across rounds"
    logger.info("[RTP] α sequence: %s  std=%.4f", np.round(sampled_arr, 4).tolist(),
                float(sampled_arr.std()))

    # ---- 9.6: Out-of-order calls produce explicit errors ----------------
    rtp2 = build_mechanism(
        "randomized_tnp", budget=budget,
        alpha_config=RandomizedAlphaConfig(0.05, 0.2),
        rng_seed=0,
    )
    try:
        rtp2.compute_sensitivity(ei, ts, t_star, num_nodes=N)
    except RuntimeError as e:
        logger.info("[lifecycle] no-round error raised: %s", str(e).split('.')[0])
    else:
        raise AssertionError("RTP did not require start_round() before use.")

    # ---- 9.7: BoundedTNP cap actually saturates under attack ------------
    # Compare uncapped TNP vs. BoundedTNP on a graph where ONE node has
    # an extreme number of recent edges (simulating an STA attack outcome).
    # The cap must hold σ_v bounded; uncapped TNP must blow up.
    n_attack_edges = 200
    target_node = 0
    # Construct: target_node has 200 incoming edges all at t ≈ t*=50,
    # plus the small honest graph.
    attack_dst = torch.full((n_attack_edges,), target_node, dtype=torch.long)
    attack_src = torch.arange(5, 5 + n_attack_edges, dtype=torch.long)
    attack_ts = torch.full((n_attack_edges,), 49.9)
    ei_atk = torch.cat([
        ei,
        torch.stack([attack_src, attack_dst], dim=0),
    ], dim=1)
    ts_atk = torch.cat([ts, attack_ts], dim=0)
    N_atk = 5 + n_attack_edges

    tnp = build_mechanism("tnp", budget=budget, decay_alpha=0.1, rng_seed=0)
    tnp.start_round(0)
    sens_tnp = tnp.compute_sensitivity(ei_atk, ts_atk, t_star, N_atk)
    tnp.step_accounting(tnp.base_noise_multiplier, 0.5, 1)

    btnp = build_mechanism(
        "bounded_tnp", budget=budget,
        decay_alpha=0.1, sensitivity_cap=2.0, rng_seed=0,
    )
    btnp.start_round(0)
    sens_btnp = btnp.compute_sensitivity(ei_atk, ts_atk, t_star, N_atk)
    btnp.step_accounting(btnp.base_noise_multiplier, 0.5, 1)

    s_tnp_target = float(sens_tnp[target_node])
    s_btnp_target = float(sens_btnp[target_node])
    assert s_tnp_target > 100.0, (
        f"attack should inflate TNP sensitivity; got only {s_tnp_target}"
    )
    assert s_btnp_target <= 2.0 + 1e-6, (
        f"BoundedTNP cap violated: {s_btnp_target} > 2.0"
    )
    inflation_factor = s_tnp_target / s_btnp_target
    logger.info(
        "[defense] under STA attack (B=%d at d=0.1):  "
        "TNP S=%.1f,  BoundedTNP S=%.2f,  cap-reduction = %.1fx",
        n_attack_edges, s_tnp_target, s_btnp_target, inflation_factor,
    )

    logger.info("All self-tests passed.")
