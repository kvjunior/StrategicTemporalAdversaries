"""
================================================================================
adversary.py — The Strategic Temporal Adversary (STA) Framework
================================================================================

This module formalizes a previously unstudied vulnerability of temporal-decay
differential privacy mechanisms (TNP, time-decayed Laplace/Gaussian, exponential
sliding-window mechanisms, etc.) in privacy-preserving graph fraud detection.

Threat model — the Strategic Temporal Adversary
------------------------------------------------
The adversary controls a set of accounts ``A_adv ⊂ V``. The adversary cannot
modify which transactions they make (the structural pattern of fraud is fixed by
their objective), but they CAN freely choose *when* to schedule each
transaction within a tolerated time window.

The adversary's goal is NOT to corrupt the model directly (that is a Byzantine
or poisoning threat, addressed elsewhere). Instead, the adversary exploits the
defender's published privacy mechanism. Concretely, since every temporal-decay
DP mechanism calibrates noise to a *temporal sensitivity*

        S(v, t) = Σ_{(u,v,t_uv) ∈ E}  K(|t - t_uv|)             (1)

with K(·) a public, monotonically-decreasing kernel (TNP uses K(d)=exp(-α d)),
the adversary can *amplify the defender's own noise injection on their own
accounts* by clustering their outgoing transaction timestamps near each adv
node's reference time. The result: σ_v on adversary nodes is inflated, the
detector's signal at those nodes is buried in the defender-chosen noise, and
the F1 of fraud detection collapses *without changing the privacy budget ε*.

This module is intentionally mechanism-agnostic. The kernel K is a parameter
(``SensitivityKernel``), and any future temporal-decay mechanism is attacked
by the same machinery.

Knowledge models
----------------
Three knowledge models are realized as subclasses of ``StrategicAdversary``:

    * ``ObliviousTimingAdversary``  — knows nothing; uniform timing (control).
    * ``GreedyTimingAdversary``     — knows K and α; sequential best-slot
                                       allocation (heuristic baseline).
    * ``OptimalSchedulingAdversary``— knows K, α, and the empirical background
                                       timing distribution; solves the convex
                                       KL-constrained sensitivity-maximization
                                       program in closed form (Stackelberg
                                       best-response).

A ``WhiteBoxGradientAdversary`` is provided as an extension hook for the
federated-time adaptive setting (`federated.py` integrates it).

Mathematical core (the contribution this file enables)
------------------------------------------------------
Let p ∈ Δ^{K-1} be the empirical timing distribution of honest transactions
discretised over K time bins, and let c ∈ ℝ^K be c_k = K(|t* - t_k|) the
per-bin sensitivity contribution. The adversary, with budget B transactions
and stealth budget τ (max KL-divergence from p), solves

        maximise   ⟨x, c⟩                                       (2)
        x ∈ Δ^{K-1}
        s.t.       KL(x ‖ p) ≤ τ.

This is a convex program. Its unique solution is the tilted distribution

        x_k(λ*) = p_k · exp(c_k / λ*) / Z(λ*)                   (3)

where Z(λ) = Σ_k p_k exp(c_k / λ) and λ* > 0 is the unique scalar with
KL(x(λ*) ‖ p) = τ (when the constraint is active; else λ* = ∞ and x = c-argmax).

The KL function of λ is monotonically decreasing, so λ* is found by a single
1-D bisection. We implement this in log-domain (LSE) for full numerical
stability across the four-decade time-decay regimes used in the paper.

Reproducibility
---------------
Every adversary accepts a deterministic ``rng_seed``. All sampling is via
``numpy.random.Generator`` (PCG64) — no global random state is read or written.

Author: Anonymous (triple-blind review)
================================================================================
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import numpy as np

# ``torch`` is needed only by :meth:`StrategicAdversary.inject`, which builds a
# new graph-tensor container, and by :func:`_empirical_sensitivity` only insofar
# as it reads tensors that are already materialised by the caller. We therefore
# import ``torch`` lazily inside ``inject`` so that the adversary's convex-program
# math — the analytic core consumed by the paper's theory curves — imports and
# runs in a pure-NumPy environment (no PyTorch, no GPU). ``TemporalGraphData`` is
# likewise imported lazily inside ``inject`` to avoid an import cycle with
# ``data.py``.
if TYPE_CHECKING:  # pragma: no cover - typing only
    from data import TemporalGraphData

logger = logging.getLogger(__name__)


class KernelLike(Protocol):
    """Structural type shared by :class:`SensitivityKernel` (this module) and
    :class:`privacy.PublicKernel`.

    Any object exposing a vectorised ``evaluate(distances) -> np.ndarray`` can be
    attacked by the adversaries defined here. This is precisely what lets the
    *same* adversary code attack every privacy mechanism unchanged — including
    the (non-exponential) mixture kernel advertised by the naive-defense
    baseline ``RandomizedTemporalPrivacy``.
    """

    def evaluate(self, distances: np.ndarray) -> np.ndarray: ...


# ============================================================================
# Section 1.  Threat-Model Specification
# ============================================================================

class KnowledgeLevel(Enum):
    """Adversary's knowledge of the defender's privacy mechanism.

    OBLIVIOUS  — adversary knows nothing; provides the null-attack baseline.
    GRAY_BOX   — adversary knows mechanism parameters (K, α, window W) which
                 are public under Kerckhoffs' principle, and the empirical
                 timing distribution of honest transactions. Does NOT know
                 model weights or per-round private state.
    WHITE_BOX  — gray-box plus access to model weights / gradients.

    The paper's main vulnerability result is established under GRAY_BOX,
    which is the *realistic* attacker (mechanism parameters are public; model
    weights are not).
    """
    OBLIVIOUS = "oblivious"
    GRAY_BOX = "gray_box"
    WHITE_BOX = "white_box"


@dataclass(frozen=True)
class SensitivityKernel:
    """The temporal-decay kernel K used by the *defender's* privacy mechanism.

    Mechanism-agnostic interface: any monotonically-decreasing function of
    temporal distance can be plugged in. TNP corresponds to
    ``kind="exponential", alpha=0.1``.

    Attributes
    ----------
    kind : str
        One of {"exponential", "rational", "gaussian"}.
    alpha : float
        Decay rate (> 0). Larger ⇒ faster decay ⇒ tighter sensitivity locality.
    cutoff : float
        Truncation beyond which K is treated as 0. In seconds. Avoids
        ill-conditioning when working over windows with timestamps far in the
        past. ``math.inf`` disables truncation.
    """
    kind: str = "exponential"
    alpha: float = 0.1
    cutoff: float = math.inf

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError(f"SensitivityKernel.alpha must be > 0, got {self.alpha}")
        if self.kind not in {"exponential", "rational", "gaussian"}:
            raise ValueError(f"Unknown kernel kind: {self.kind!r}")

    def evaluate(self, temporal_distance: np.ndarray) -> np.ndarray:
        """Evaluate K(d) on a vector of non-negative temporal distances.

        All implementations are vectorised and numerically stable
        (exp underflow returns 0 — desired). Output is in [0, 1].
        """
        d = np.asarray(temporal_distance, dtype=np.float64)
        if np.any(d < 0):
            raise ValueError("Temporal distance must be non-negative.")
        d_eff = np.where(d <= self.cutoff, d, np.inf)
        if self.kind == "exponential":
            return np.exp(-self.alpha * d_eff)
        if self.kind == "rational":
            return 1.0 / (1.0 + self.alpha * d_eff)
        if self.kind == "gaussian":
            return np.exp(-self.alpha * d_eff ** 2)
        raise AssertionError("unreachable")  # pragma: no cover


@dataclass
class AdversaryConfig:
    """Specification of a single attack instance.

    Attributes
    ----------
    controlled_nodes : Sequence[int]
        Node IDs the adversary controls in the local graph being attacked.
    transaction_budget : int
        Total number of malicious transactions the adversary may schedule.
        Drawn from the operating-cost / detection-risk model: cannot exceed
        the natural traffic of the controlled identities in a comparable
        time window (the *base-rate budget*).
    time_window : Tuple[float, float]
        Half-open interval [t_lo, t_hi) over which the adversary may schedule
        transactions, in the same units as ``timestamps``.
    reference_time : float
        The "now" timestamp t* relative to which sensitivities are evaluated.
        Typically the latest known global timestamp at attack time.
    stealth_kl_budget : float
        τ in (2). Maximum allowed KL(x ‖ p) of the adversary's timing
        distribution from the empirical honest distribution. τ → ∞ disables
        stealth (worst-case attack); τ → 0 forces the adversary to imitate
        honest traffic (null attack). Must be > 0.
    num_time_bins : int
        Discretisation granularity K of the time window. 256 suffices for
        2-3 digit accuracy in the resulting sensitivity-amplification ratio.
    rng_seed : Optional[int]
        Deterministic seed for the adversary's randomised choices.
    """
    controlled_nodes: Sequence[int]
    transaction_budget: int
    time_window: Tuple[float, float]
    reference_time: float
    stealth_kl_budget: float = math.inf
    num_time_bins: int = 256
    rng_seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.transaction_budget <= 0:
            raise ValueError("transaction_budget must be positive.")
        t_lo, t_hi = self.time_window
        if not (t_lo < t_hi):
            raise ValueError(f"Invalid time_window: {self.time_window}")
        if self.stealth_kl_budget <= 0:
            raise ValueError("stealth_kl_budget must be > 0.")
        if self.num_time_bins < 8:
            raise ValueError("num_time_bins must be ≥ 8 for stable discretisation.")
        if len(self.controlled_nodes) == 0:
            raise ValueError("At least one controlled node is required.")


@dataclass
class Schedule:
    """The adversary's chosen scheduling decision.

    Attributes
    ----------
    timestamps : np.ndarray  shape [B]
        The chosen timestamps for the B malicious transactions.
    src_nodes : np.ndarray  shape [B]
        The source (adversary-controlled) node for each transaction.
    dst_nodes : np.ndarray  shape [B]
        The destination (target) node for each transaction. Destinations are
        chosen by the adversary's *structural* policy (out of scope for this
        attack); we only specify timing here.
    bin_distribution : np.ndarray  shape [K]
        The continuous schedule x ∈ Δ^{K-1} prior to multinomial rounding
        into B integer transactions. Kept for diagnostics and figure 3 of
        the paper.
    bin_centres : np.ndarray  shape [K]
        Centres of the K time bins, in the same units as ``timestamps``.
    """
    timestamps: np.ndarray
    src_nodes: np.ndarray
    dst_nodes: np.ndarray
    bin_distribution: np.ndarray
    bin_centres: np.ndarray

    @property
    def budget(self) -> int:
        return int(self.timestamps.shape[0])


@dataclass
class AttackOutcome:
    """Quantitative diagnostics of an executed attack.

    These are the numbers the paper's tables and figures consume.

    Attributes
    ----------
    sensitivity_before : np.ndarray  shape [|A_adv|]
        S(v, t*) for each adversary node *before* attack.
    sensitivity_after : np.ndarray  shape [|A_adv|]
        S(v, t*) for each adversary node *after* schedule injection.
    inflation_ratio : np.ndarray  shape [|A_adv|]
        Per-node inflation S_after / S_before. The mean of this is the
        headline "noise amplification factor" reported in §V of the paper.
    achieved_kl : float
        KL(x ‖ p) actually attained — for verifying the stealth constraint.
    lagrangian_lambda : float
        The dual variable λ* solving (3). Reported in the supplement as a
        sanity check (a finite λ* means the stealth constraint was active).
    objective_value : float
        ⟨x, c⟩ — the analytic attack objective.
    upper_bound_unconstrained : float
        max_k c_k — the attack ceiling if τ = ∞. The closeness of
        ``objective_value`` to this bound quantifies how much the stealth
        constraint cost the adversary.
    """
    sensitivity_before: np.ndarray
    sensitivity_after: np.ndarray
    inflation_ratio: np.ndarray
    achieved_kl: float
    lagrangian_lambda: float
    objective_value: float
    upper_bound_unconstrained: float


# ============================================================================
# Section 2.  Abstract base class
# ============================================================================

class StrategicAdversary(ABC):
    """Abstract base class for all strategic temporal adversaries.

    The class encodes the contract every adversary must satisfy:

        1. ``schedule(...)`` chooses timestamps subject to the threat model.
        2. ``inject(...)`` produces a new TemporalGraphData with the
            scheduled edges merged in, *without touching the honest edges*.
        3. ``diagnose(...)`` returns an ``AttackOutcome`` for analysis.

    A central design property: the adversary is *pure* — given the same
    inputs and the same seed, it returns the same schedule. This is what
    makes the paper's experiments reproducible.
    """

    knowledge: KnowledgeLevel  # set by subclass

    def __init__(
        self,
        config: AdversaryConfig,
        kernel: KernelLike,
    ) -> None:
        self.config = config
        self.kernel = kernel
        self._rng = np.random.default_rng(config.rng_seed)
        # Pre-compute bin centres (cheap; reused across calls).
        t_lo, t_hi = config.time_window
        self._bin_edges = np.linspace(t_lo, t_hi, config.num_time_bins + 1)
        self._bin_centres = 0.5 * (self._bin_edges[:-1] + self._bin_edges[1:])
        # Pre-compute per-bin sensitivity contributions c_k = K(|t* - t_k|).
        self._bin_sensitivity = self.kernel.evaluate(
            np.abs(config.reference_time - self._bin_centres)
        )

    # ------------------------------------------------------------------ API

    @abstractmethod
    def _bin_distribution(self, background: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Return (x, λ*, objective_value) for this adversary.

        Subclasses implement the knowledge-specific scheduling logic here.
        ``background`` is the K-dim empirical timing distribution p of honest
        transactions in the same time window (always supplied; oblivious
        adversaries ignore it).
        """
        ...

    # --------------------------------------------------------- public solve

    @property
    def bin_sensitivity(self) -> np.ndarray:
        """Per-bin sensitivity contributions c_k = K(|t* - t_k|) (read-only)."""
        return self._bin_sensitivity.copy()

    def solve(self, background_timestamps: np.ndarray) -> Dict[str, Any]:
        """Estimate the honest timing distribution p and solve the adversary's
        timing optimisation, *without* materialising a schedule or touching any
        graph tensors.

        This is the analytic core that ``game.VulnerabilityTheorem`` consumes to
        draw the paper's theory curve. Exposing it publicly means downstream code
        never has to reach into this class's private methods.

        Returns
        -------
        dict with keys:
            ``x``           : np.ndarray [K]  — optimal timing distribution x*.
            ``p``           : np.ndarray [K]  — Laplace-smoothed background p.
            ``c``           : np.ndarray [K]  — per-bin sensitivity c.
            ``lambda``      : float           — dual variable λ* (inf/0/nan per
                                                the degenerate-regime conventions
                                                documented on each adversary).
            ``objective``   : float           — ⟨x*, c⟩.
            ``achieved_kl`` : float           — KL(x* ‖ p).
        """
        p = self._estimate_background(
            np.asarray(background_timestamps, dtype=np.float64)
        )
        x, lam, objective = self._bin_distribution(p)
        return {
            "x": x,
            "p": p,
            "c": self._bin_sensitivity.copy(),
            "lambda": float(lam),
            "objective": float(objective),
            "achieved_kl": float(_kl_divergence_safe(x, p)),
        }

    def schedule(
        self,
        background_timestamps: np.ndarray,
        target_nodes: Sequence[int],
    ) -> Tuple[Schedule, AttackOutcome]:
        """Produce a Schedule and an AttackOutcome.

        Parameters
        ----------
        background_timestamps : np.ndarray  shape [E_local]
            All honest edge timestamps observed in the local graph. Used to
            estimate p, the background timing distribution. Need not be sorted.
        target_nodes : Sequence[int]
            Candidate destination nodes for the adversary's transactions.
            The pairing of (controlled_src, target_dst) is decided here by a
            simple cyclic policy — the adversary's structural objective is
            outside the scope of this attack.
        """
        # ---- Estimate background distribution p over the K bins -----------
        p = self._estimate_background(background_timestamps)
        c = self._bin_sensitivity

        # ---- Solve the adversary's optimisation problem -------------------
        x, lam, objective = self._bin_distribution(p)
        achieved_kl = _kl_divergence_safe(x, p)

        # ---- Multinomial rounding into B integer transactions -------------
        B = self.config.transaction_budget
        # ``np.random.Generator.multinomial`` requires a valid probability
        # vector: non-negative and summing to (at most) 1. Floating-point drift
        # in the tilted-distribution / greedy solvers can leave x summing to
        # 1 ± 1e-15, which raises "sum(pvals[:-1]) > 1.0". Renormalise defensively.
        x = np.clip(np.asarray(x, dtype=np.float64), 0.0, None)
        x_sum = x.sum()
        x = x / x_sum if x_sum > 0 else np.full(x.shape, 1.0 / x.size)
        bin_counts = self._rng.multinomial(B, x)
        ts = self._sample_within_bins(bin_counts)

        # ---- Pair sources with destinations (cyclic; structure is fixed) --
        src_nodes = np.array(
            [self.config.controlled_nodes[i % len(self.config.controlled_nodes)]
             for i in range(B)],
            dtype=np.int64,
        )
        if len(target_nodes) == 0:
            raise ValueError("target_nodes must be non-empty.")
        dst_nodes = np.array(
            [target_nodes[i % len(target_nodes)] for i in range(B)],
            dtype=np.int64,
        )

        # Permute so consecutive transactions don't share a deterministic
        # (src, dst, t) pattern that would itself be a detection signal.
        perm = self._rng.permutation(B)
        ts = ts[perm]
        src_nodes = src_nodes[perm]
        dst_nodes = dst_nodes[perm]

        schedule = Schedule(
            timestamps=ts,
            src_nodes=src_nodes,
            dst_nodes=dst_nodes,
            bin_distribution=x,
            bin_centres=self._bin_centres.copy(),
        )

        n_adv = len(self.config.controlled_nodes)
        # The empirical sensitivity fields are populated by ``diagnose`` once the
        # attacked graph exists. We initialise them to NaN (not 0 / 1) so that a
        # caller who forgets to call ``diagnose`` gets visibly-missing values
        # rather than a plausible-looking zero sensitivity or unit inflation that
        # could silently contaminate a figure.
        outcome = AttackOutcome(
            sensitivity_before=np.full(n_adv, np.nan),
            sensitivity_after=np.full(n_adv, np.nan),
            inflation_ratio=np.full(n_adv, np.nan),
            achieved_kl=float(achieved_kl),
            lagrangian_lambda=float(lam),
            objective_value=float(objective),
            upper_bound_unconstrained=float(c.max()),
        )
        return schedule, outcome

    def inject(
        self,
        graph: "TemporalGraphData",        # type: ignore[name-defined]
        schedule: Schedule,
        edge_attr_policy: str = "empirical",
    ) -> "TemporalGraphData":               # type: ignore[name-defined]
        """Return a new TemporalGraphData with scheduled edges injected.

        Parameters
        ----------
        graph : TemporalGraphData
            The honest local graph.
        schedule : Schedule
            The adversary's choice from ``schedule(...)``.
        edge_attr_policy : str
            How to fill in edge_attr for malicious edges:
                "empirical" — sample with replacement from existing edge_attr
                              (defeats attribute-distribution defences).
                "zero"      — fill with zeros (diagnostic / debug only).

        Notes
        -----
        Honest edges are NOT modified. The label tensor y is not modified
        either — labels for adv-controlled nodes are set by the experimental
        protocol (they remain "fraud" — that is, after all, what the attack
        is hiding).
        """
        from data import TemporalGraphData  # local import to avoid cycles
        import torch  # lazy: only inject() needs PyTorch (see module header)

        device = graph.edge_index.device
        B = schedule.budget

        # Build new edge_index, timestamps, edge_attr tensors for adv edges.
        new_ei = torch.from_numpy(
            np.stack([schedule.src_nodes, schedule.dst_nodes], axis=0)
        ).to(device=device, dtype=graph.edge_index.dtype)

        new_ts = torch.from_numpy(schedule.timestamps).to(
            device=device, dtype=graph.timestamps.dtype
        )

        if edge_attr_policy == "empirical":
            if graph.edge_attr.size(0) == 0:
                raise ValueError("Cannot sample empirical attrs from an empty graph.")
            idx = self._rng.integers(0, graph.edge_attr.size(0), size=B)
            new_attr = graph.edge_attr[torch.from_numpy(idx).to(device)].clone()
        elif edge_attr_policy == "zero":
            new_attr = torch.zeros(
                (B, graph.edge_attr.size(1)),
                dtype=graph.edge_attr.dtype, device=device,
            )
        else:
            raise ValueError(f"Unknown edge_attr_policy: {edge_attr_policy!r}")

        merged_ei = torch.cat([graph.edge_index, new_ei], dim=1)
        merged_ts = torch.cat([graph.timestamps, new_ts], dim=0)
        merged_attr = torch.cat([graph.edge_attr, new_attr], dim=0)

        # Re-sort edges by timestamp to preserve the convention that edges are
        # in temporal order (most downstream samplers rely on this).
        sort_idx = torch.argsort(merged_ts, stable=True)
        merged_ei = merged_ei[:, sort_idx]
        merged_ts = merged_ts[sort_idx]
        merged_attr = merged_attr[sort_idx]

        # Inject edges only among existing nodes (controlled sources / chosen
        # targets), so the node set — and hence ``num_nodes`` — is unchanged.
        # We pass it explicitly rather than relying on a default. We deliberately
        # do NOT carry over the honest graph's per-node reference timestamps:
        # injecting edges changes each affected node's latest-incoming-edge time,
        # so the old ``node_timestamps`` would be stale. Leaving it at its default
        # (None) lets the model layer recompute it from the merged edge stream
        # (STADPGraph's MultiScaleTemporalAttention does this when it is None). We
        # pass exactly the constructor kwargs used elsewhere in the codebase
        # (data.py, privacy.py) so this call cannot drift from that contract.
        new_graph = TemporalGraphData(
            x=graph.x.clone(),
            y=graph.y.clone(),
            edge_index=merged_ei,
            edge_attr=merged_attr,
            timestamps=merged_ts,
            num_nodes=int(graph.num_nodes),
        )
        return new_graph

    def diagnose(
        self,
        graph_before: "TemporalGraphData",   # type: ignore[name-defined]
        graph_after: "TemporalGraphData",    # type: ignore[name-defined]
        outcome: AttackOutcome,
    ) -> AttackOutcome:
        """Populate sensitivity-before/after fields by *empirically* evaluating
        the defender's kernel on the actual graph (not the analytic objective).

        This validates that the analytic optimisation translated into a real
        increase in S(v, t*) for adversary nodes. It also yields the headline
        inflation ratio that drives the paper's main empirical claim.
        """
        adv = list(self.config.controlled_nodes)
        t_star = self.config.reference_time

        s_before = _empirical_sensitivity(
            graph_before, adv, t_star, self.kernel,
        )
        s_after = _empirical_sensitivity(
            graph_after, adv, t_star, self.kernel,
        )
        # Inflation is S_after / S_before. For a node with no honest incoming
        # edges S_before is 0 and the ratio is mathematically undefined; report
        # +inf there rather than dividing by an epsilon (which would fabricate a
        # spuriously enormous, mesh-dependent finite ratio).
        inflation = np.where(
            s_before > 0.0,
            s_after / np.where(s_before > 0.0, s_before, 1.0),
            np.inf,
        )

        return AttackOutcome(
            sensitivity_before=s_before,
            sensitivity_after=s_after,
            inflation_ratio=inflation,
            achieved_kl=outcome.achieved_kl,
            lagrangian_lambda=outcome.lagrangian_lambda,
            objective_value=outcome.objective_value,
            upper_bound_unconstrained=outcome.upper_bound_unconstrained,
        )

    # --------------------------------------------------------- helpers ----

    def _estimate_background(self, ts: np.ndarray) -> np.ndarray:
        """Histogram of honest timestamps over the K bins, with Laplace
        smoothing so that p_k > 0 everywhere (required for KL to be finite).
        """
        ts = np.asarray(ts, dtype=np.float64)
        t_lo, t_hi = self.config.time_window
        mask = (ts >= t_lo) & (ts < t_hi)
        in_window = ts[mask]
        counts, _ = np.histogram(in_window, bins=self._bin_edges)
        # Add one pseudo-count per bin (Laplace / add-one smoothing).
        counts = counts.astype(np.float64) + 1.0
        p = counts / counts.sum()
        return p

    def _sample_within_bins(self, bin_counts: np.ndarray) -> np.ndarray:
        """Place each transaction uniformly within its chosen bin.

        Returns
        -------
        np.ndarray of shape [B] of timestamps.
        """
        times = np.empty(int(bin_counts.sum()), dtype=np.float64)
        cursor = 0
        widths = np.diff(self._bin_edges)
        for k, n_k in enumerate(bin_counts):
            if n_k == 0:
                continue
            lo = self._bin_edges[k]
            w = widths[k]
            times[cursor:cursor + n_k] = lo + self._rng.uniform(0.0, w, size=int(n_k))
            cursor += int(n_k)
        return times


# ============================================================================
# Section 3.  Adversary realisations
# ============================================================================

class ObliviousTimingAdversary(StrategicAdversary):
    """Knowledge-free baseline. Schedules timestamps uniformly at random
    over the time window. Provided as the *null-attack control* — any
    observed F1 degradation under this adversary indicates noise that is
    *inherent* to injecting B extra transactions, independent of any
    knowledge of the privacy mechanism.
    """

    knowledge = KnowledgeLevel.OBLIVIOUS

    def _bin_distribution(self, background: np.ndarray) -> Tuple[np.ndarray, float, float]:
        K = self.config.num_time_bins
        x = np.full(K, 1.0 / K)
        objective = float(np.dot(x, self._bin_sensitivity))
        return x, math.inf, objective


class GreedyTimingAdversary(StrategicAdversary):
    """Sequential best-bin allocation with a KL stealth ceiling.

    Allocates B unit masses one at a time, each to the bin with currently
    highest marginal contribution to ⟨x, c⟩ subject to not exceeding the
    KL budget. Computationally cheap (O(B·K)) and surprisingly strong, but
    suboptimal: it is a 1-greedy approximation of the convex program (2).

    Used as a strong heuristic baseline in §V to demonstrate that the
    *optimal* attack is provably tighter — and to validate the convex
    solver's superiority empirically.
    """

    knowledge = KnowledgeLevel.GRAY_BOX

    # Granularity of the greedy step. Smaller ⇒ finer schedule, more steps.
    # 4096 gives 4 significant figures of objective fidelity at K ≤ 256.
    _N_STEPS: int = 4096

    def _bin_distribution(self, background: np.ndarray) -> Tuple[np.ndarray, float, float]:
        c = self._bin_sensitivity
        tau = self.config.stealth_kl_budget
        # The greedy adversary starts blended into honest traffic and
        # iteratively shifts mass toward the most sensitive bin (argmax c),
        # drawing from the *least* sensitive currently-funded bin. Each
        # micro-shift is accepted only if it keeps KL ≤ τ.
        x = background.copy()
        i_recv = int(np.argmax(c))                     # always the same receiver
        step = 1.0 / self._N_STEPS

        # We rebuild the candidate-donor list only when the current donor runs
        # out of mass (much cheaper than re-sorting every iteration).
        donor_order = np.argsort(c)                    # ascending c
        donor_ptr = 0
        for _ in range(self._N_STEPS * 4):             # generous upper bound
            # Advance donor pointer past the receiver and past empty bins.
            while donor_ptr < donor_order.size and (
                donor_order[donor_ptr] == i_recv
                or x[donor_order[donor_ptr]] < step
            ):
                donor_ptr += 1
            if donor_ptr >= donor_order.size:
                break
            i_donor = int(donor_order[donor_ptr])
            x_trial = x.copy()
            x_trial[i_recv] += step
            x_trial[i_donor] -= step
            if _kl_divergence_safe(x_trial, background) > tau:
                break
            x = x_trial

        x = x / x.sum()                                # numerical safety
        objective = float(np.dot(x, c))
        return x, math.nan, objective                  # no λ for the heuristic


class OptimalSchedulingAdversary(StrategicAdversary):
    """The main contribution. Solves (2) exactly via the tilted-distribution
    closed form (3) and a 1-D bisection on λ.

    Properties (proved in §IV):
        * The solution is unique whenever τ ∈ (0, KL(δ_{k*} ‖ p)).
        * The map λ ↦ KL(x(λ) ‖ p) is strictly monotonically decreasing on
          (0, ∞), so bisection converges geometrically.
        * The numerical implementation operates entirely in log-space and is
          stable across α ∈ [10⁻³, 10⁰] and W ∈ [10¹, 10⁵] seconds.

    This adversary is the strongest one realisable under the GRAY_BOX
    knowledge model. The white-box adversary may achieve marginal additional
    gains by *also* optimising the structural choice of destinations using
    gradient information, but this is left to `WhiteBoxGradientAdversary`.
    """

    knowledge = KnowledgeLevel.GRAY_BOX

    # Bisection parameters. Defaults chosen so that KL is solved to ~1e-6,
    # which is more precise than τ values used in the paper (typically 0.05).
    _LAMBDA_LO_INIT: float = 1e-6
    _LAMBDA_HI_INIT: float = 1e6
    _BISECT_TOL: float = 1e-6
    _BISECT_MAX_ITER: int = 80

    def _bin_distribution(self, background: np.ndarray) -> Tuple[np.ndarray, float, float]:
        c = self._bin_sensitivity
        tau = self.config.stealth_kl_budget

        # ---- Edge cases ----------------------------------------------------
        if tau == math.inf:
            # Unconstrained: place all mass on argmax c_k.
            x = np.zeros_like(c)
            x[int(np.argmax(c))] = 1.0
            return x, 0.0, float(c.max())

        # The largest KL the adversary could ever justify: KL(point mass ‖ p).
        k_star = int(np.argmax(c))
        max_kl = _kl_point_mass(k_star, background)
        if tau >= max_kl:
            x = np.zeros_like(c)
            x[k_star] = 1.0
            return x, 0.0, float(c.max())

        # The smallest KL is 0 at x = p (λ = ∞). If τ ≈ 0 we just return p.
        if tau <= 1e-12:
            x = background.copy()
            return x, math.inf, float(np.dot(x, c))

        # ---- Bisection on λ to enforce KL(x(λ) ‖ p) = τ --------------------
        lam = _bisect_lambda_for_kl(
            c=c, p=background, tau=tau,
            lam_lo=self._LAMBDA_LO_INIT, lam_hi=self._LAMBDA_HI_INIT,
            tol=self._BISECT_TOL, max_iter=self._BISECT_MAX_ITER,
        )
        x = _tilted_distribution(c=c, p=background, lam=lam)
        objective = float(np.dot(x, c))

        # ---- Corner-optimum sanity check (reading-report Action #4) --------
        # The Cao et al. (ICDE'17) Theorem 4 result for the linear-fractional
        # leakage program shows the optimum lies at corner points (mass
        # concentrated on bins with high sensitivity). The convex KL-tilted
        # program here is its analogue: x*_k ∝ p_k · exp(c_k / λ*) places
        # MORE mass on high-c bins than the honest baseline p does, so the
        # weighted average ⟨x*, c⟩ must exceed the unweighted ⟨p, c⟩
        # whenever the stealth constraint is not vacuous. A failure here
        # signals a numerical regression in the bisection / LSE pipeline.
        honest_baseline = float(np.dot(background, c))
        if objective + 1e-9 < honest_baseline:
            logger.error(
                "Corner-optimum invariant FAILED: objective=%.6e < "
                "honest_baseline=%.6e (lam=%.3e, achieved_kl=%.3e). "
                "This indicates a numerical error in the convex solver.",
                objective, honest_baseline, lam,
                _kl_divergence_safe(x, background),
            )
            raise RuntimeError(
                f"Adversary objective ({objective:.6e}) below honest baseline "
                f"({honest_baseline:.6e}) — the optimal tilted distribution is "
                f"strictly Pareto-worse than no attack. This is mathematically "
                f"impossible at a true optimum; investigate the bisection."
            )
        return x, lam, objective


class WhiteBoxGradientAdversary(OptimalSchedulingAdversary):
    """White-box extension: also has access to model weights and may use
    gradient information about *which* destinations are most sensitive.

    The timing optimisation reuses the optimal scheduling solution from the
    parent class (timing is independent of weights under temporal-decay
    mechanisms — a finding we report explicitly). The white-box advantage
    manifests only in destination choice and federated-round adaptation,
    both of which are handled by hooks invoked from `federated.py`. Here
    we provide an extension surface ``select_targets`` that ranks candidate
    destinations by a model-dependent score.
    """

    knowledge = KnowledgeLevel.WHITE_BOX

    def select_targets(
        self,
        candidate_targets: Sequence[int],
        target_scores: np.ndarray,
        top_k: int,
    ) -> np.ndarray:
        """Return the top-k candidate destinations by externally-supplied
        ``target_scores`` (e.g. one-step gradient norms w.r.t. the embedding
        of each candidate, computed by the calling federated trainer).

        Decoupling the score computation from this module keeps the
        adversary unit-testable and the dependency direction clean.
        """
        if len(candidate_targets) != target_scores.shape[0]:
            raise ValueError("Length mismatch between candidates and scores.")
        if top_k <= 0 or top_k > len(candidate_targets):
            raise ValueError(f"Invalid top_k={top_k}.")
        order = np.argsort(-target_scores)[:top_k]
        return np.asarray(candidate_targets, dtype=np.int64)[order]


# ============================================================================
# Section 4.  Convex-program solver utilities
# ============================================================================

def _tilted_distribution(
    c: np.ndarray, p: np.ndarray, lam: float,
) -> np.ndarray:
    """Compute x_k ∝ p_k exp(c_k / λ) in numerically-stable log-space.

    Returns a probability vector of the same shape as p.
    """
    if lam <= 0:
        raise ValueError(f"lambda must be > 0, got {lam}")
    # log x ∝ log p + c/λ, then normalise via log-sum-exp.
    log_p = np.log(np.clip(p, 1e-300, None))
    z = log_p + c / lam
    z_max = z.max()
    log_x = z - z_max - math.log(float(np.exp(z - z_max).sum()))
    return np.exp(log_x)


def _kl_divergence_safe(x: np.ndarray, p: np.ndarray) -> float:
    """KL(x ‖ p) with safe handling of x_k = 0 (term contributes 0 by
    convention 0 log 0 = 0) and p_k → 0 (input is required positive after
    Laplace smoothing in ``_estimate_background``).
    """
    x = np.clip(x, 0.0, 1.0)
    mask = x > 0
    return float(np.sum(x[mask] * (np.log(x[mask]) - np.log(np.clip(p[mask], 1e-300, None)))))


def _kl_point_mass(k_star: int, p: np.ndarray) -> float:
    """KL(δ_{k*} ‖ p) = -log p_{k*}. This is the KL of placing all mass on a
    single bin — the maximum KL any feasible adversary distribution can have.
    """
    return float(-math.log(max(p[k_star], 1e-300)))


def _bisect_lambda_for_kl(
    c: np.ndarray,
    p: np.ndarray,
    tau: float,
    lam_lo: float,
    lam_hi: float,
    tol: float,
    max_iter: int,
) -> float:
    """Find λ > 0 such that KL(x(λ) ‖ p) = τ via bisection.

    Uses the monotonicity property: KL(x(λ) ‖ p) is strictly decreasing in λ
    on (0, ∞), with KL → KL(δ_{argmax c} ‖ p) as λ → 0⁺ and KL → 0 as
    λ → ∞. Bracketing therefore requires only that
    ``KL(x(lam_lo)) ≥ τ ≥ KL(x(lam_hi))``.

    Returns
    -------
    λ* : float
        The bisected lambda. If the target τ falls outside the bracket, the
        nearest endpoint is returned (the calling adversary checks for the
        degenerate regimes first, so this branch is only hit on numerical
        edge cases).
    """
    def kl_at(lam: float) -> float:
        return _kl_divergence_safe(_tilted_distribution(c, p, lam), p)

    # Try to expand the bracket if it is not valid. KL is decreasing in λ, so we
    # push lam_lo DOWN until KL(lam_lo) ≥ τ and lam_hi UP until KL(lam_hi) ≤ τ.
    # Each direction gets its own iteration budget (a shared counter could let a
    # long low-side expansion starve the high-side expansion).
    kl_lo = kl_at(lam_lo)
    kl_hi = kl_at(lam_hi)
    for _ in range(60):
        if kl_lo >= tau:
            break
        lam_lo *= 0.1
        kl_lo = kl_at(lam_lo)
    for _ in range(60):
        if kl_hi <= tau:
            break
        lam_hi *= 10.0
        kl_hi = kl_at(lam_hi)
    if not (kl_lo >= tau >= kl_hi):
        logger.debug(
            "Bracket failed: kl_lo=%.3e (λ=%.3e), tau=%.3e, kl_hi=%.3e (λ=%.3e). "
            "Returning nearest endpoint.", kl_lo, lam_lo, tau, kl_hi, lam_hi,
        )
        return lam_lo if abs(kl_lo - tau) < abs(kl_hi - tau) else lam_hi

    for _ in range(max_iter):
        lam_mid = math.sqrt(lam_lo * lam_hi)  # geometric mean: KL roughly
                                              # log-linear in λ.
        kl_mid = kl_at(lam_mid)
        if abs(kl_mid - tau) < tol:
            return lam_mid
        if kl_mid > tau:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid
    return math.sqrt(lam_lo * lam_hi)


# ============================================================================
# Section 5.  Empirical sensitivity evaluation (defender-side validation)
# ============================================================================

def _empirical_sensitivity(
    graph: "TemporalGraphData",   # type: ignore[name-defined]
    nodes: Sequence[int],
    reference_time: float,
    kernel: KernelLike,
) -> np.ndarray:
    """Compute S(v, t*) = Σ K(|t* - t_uv|) for v ∈ nodes by direct evaluation
    on the actual edge_index / timestamps. This is what the defender's
    privacy mechanism *will* compute — so it is the ground-truth attack
    target, not the discretised analytic objective.

    Implementation note: edges are sorted once by destination so each node's
    incoming edges form a contiguous block located via ``searchsorted``,
    avoiding an O(|V|·E) double loop. The single argsort dominates the cost and
    is linearithmic in the edge count; on multi-hundred-million-edge graphs it
    is a one-off CPU pass that is small relative to training. (Note this returns
    the *raw* kernel sum; the defender mechanism additionally applies a unit
    floor for nodes with ≥1 incoming edge — see privacy.py — which only matters
    for very small S and does not affect the before/after inflation ratio.)
    """
    dst = graph.edge_index[1].detach().cpu().numpy()
    ts = graph.timestamps.detach().cpu().numpy()
    nodes_arr = np.asarray(list(nodes), dtype=np.int64)

    out = np.zeros(nodes_arr.shape[0], dtype=np.float64)
    # For each adversary node, find its incoming edges and sum the kernel.
    # We avoid an O(|V| · E) double loop by sorting edges by dst.
    order = np.argsort(dst, kind="stable")
    dst_s = dst[order]
    ts_s = ts[order]
    # Locate each adv node's contiguous block of incoming edges.
    left = np.searchsorted(dst_s, nodes_arr, side="left")
    right = np.searchsorted(dst_s, nodes_arr, side="right")
    for i, (lo, hi) in enumerate(zip(left, right)):
        if hi == lo:
            continue
        d = np.abs(reference_time - ts_s[lo:hi])
        out[i] = kernel.evaluate(d).sum()
    return out


# ============================================================================
# Section 6.  Factory
# ============================================================================

ADVERSARY_REGISTRY: Dict[str, type] = {
    "oblivious": ObliviousTimingAdversary,
    "greedy":    GreedyTimingAdversary,
    "optimal":   OptimalSchedulingAdversary,
    "white_box": WhiteBoxGradientAdversary,
}


def build_adversary(
    name: str,
    config: AdversaryConfig,
    kernel: KernelLike,
) -> StrategicAdversary:
    """Construct an adversary by short name. The names are stable and used
    in the paper's tables and config.yaml.
    """
    key = name.lower().strip()
    if key not in ADVERSARY_REGISTRY:
        raise ValueError(
            f"Unknown adversary {name!r}. Valid: {sorted(ADVERSARY_REGISTRY)}"
        )
    return ADVERSARY_REGISTRY[key](config, kernel)


# ============================================================================
# Section 7.  Module self-test
# ============================================================================

if __name__ == "__main__":
    # Tiny self-contained sanity check: verify the convex solver matches the
    # closed-form on a small instance, and that the optimal adversary
    # strictly dominates greedy and oblivious in ⟨x, c⟩. Intended to be run
    # as `python adversary.py` during development.
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = np.random.default_rng(0)

    K = 64
    t_lo, t_hi = 0.0, 100.0
    t_star = 100.0
    kernel = SensitivityKernel(kind="exponential", alpha=0.1)
    cfg = AdversaryConfig(
        controlled_nodes=[0, 1, 2],
        transaction_budget=500,
        time_window=(t_lo, t_hi),
        reference_time=t_star,
        stealth_kl_budget=0.20,
        num_time_bins=K,
        rng_seed=0,
    )
    # Honest transactions throughout the window (realistic real-time setting).
    honest_ts = rng.uniform(0.0, 100.0, size=10_000)

    results: Dict[str, float] = {}
    for name in ("oblivious", "greedy", "optimal"):
        adv = build_adversary(name, cfg, kernel)
        sched, outcome = adv.schedule(honest_ts, target_nodes=[10, 11, 12, 13])
        results[name] = outcome.objective_value
        logger.info(
            "[%-10s] objective=%.4f  achieved_KL=%.4f  lambda=%.3e  ceiling=%.4f",
            name, outcome.objective_value, outcome.achieved_kl,
            outcome.lagrangian_lambda, outcome.upper_bound_unconstrained,
        )

    # The convex optimum must dominate the heuristic and the null attack.
    assert results["optimal"] >= results["greedy"] - 1e-9, results
    assert results["optimal"] >= results["oblivious"] - 1e-9, results
    logger.info("Self-test passed: optimal ≥ greedy and optimal ≥ oblivious.")
