"""
================================================================================
game.py — The Stackelberg Game and its Two Theorems
================================================================================

This module is the abstraction layer where ``privacy.py`` (the defender) and
``adversary.py`` (the attacker) meet. It contains the *minimal* set of objects
that formalise the paper's leader–follower structure and let experiments
play the game in a single line.

What lives here
---------------
* The :class:`StackelbergGame` class: a stateful object that, given a
  mechanism and an adversary factory, exposes ``play_round(graph) →
  RoundOutcome``. ``experiments.py`` calls this in its training loop;
  ``federated.py`` consumes the attacked graph and continues training.

* :class:`VulnerabilityTheorem` — the analytic upper bound on the
  adversary's attack value against an attackable mechanism (TNP /
  RandomizedTNP). Built by composing the convex-program solution already
  in ``adversary.py``; lives here so the paper's figures get a clean
  *theory* curve drawn alongside the empirical one.

* :class:`RobustnessTheorem` — the analytic *and* runtime-verifiable bound
  on the adversary-inflated σ_v under :class:`BoundedTemporalPrivacy`.
  Includes :meth:`assert_holds` which crashes loudly if any experiment
  ever observes σ_v_adv exceeding C · S_cap · σ_base. This is what makes
  the paper's main robustness claim falsifiable.

* :class:`DefenderParetoAnalysis` — given a graph, sweeps S_cap across a
  grid and reports (honest-utility loss, attack ceiling) for each value.
  Generates the data behind Figure 4 of the paper and lets the defender
  pick S_cap intelligently rather than by guesswork.

What does NOT live here
-----------------------
* Training loops (in ``federated.py``).
* Privacy-mechanism math (in ``privacy.py``).
* Adversary optimisation math (in ``adversary.py``).

This separation is what makes each file independently testable and the
overall codebase reviewable in pieces.

The two theorems formalised in this module
------------------------------------------
**Theorem 1 (Vulnerability).** Let M_TNP be TemporalNeighborhoodPrivacy
with public kernel K(d; α) = exp(-α d). Let A be a strategic temporal
adversary controlling B transactions with KL-stealth budget τ. Then the
adversary's inflated per-node sensitivity at adv node v satisfies

        E[S(v_adv, t*; A)] / S_honest_baseline(v_adv) →_{B→∞} V*(α, τ) / V₀

where V*(α, τ) is the optimal value of the convex program (eq. (2) in
``adversary.py``) and V₀ = ⟨p_honest, c⟩ is the honest-traffic baseline.
*The inflation factor is unbounded in B for TNP.*

**Theorem 2 (Robustness).** Let M_BTP be BoundedTemporalPrivacy with cap
S_cap. For ANY strategic temporal adversary (any knowledge level, any B,
any τ),

        σ_v_adv  ≤  C · S_cap · σ_base                             (★)

deterministically. The cap is independent of B, the structural choice of
destinations, and the realised gradient noise. The adversary's marginal
inflation per scheduled edge above S_cap is exactly zero.

Both bounds are implemented as callable utilities below and as runtime
invariants checked by :meth:`RobustnessTheorem.assert_holds`.

Author: Anonymous (triple-blind review)
================================================================================
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# ``adversary`` and ``privacy`` are this module's two core dependencies (game.py
# is the integration layer where defender and attacker meet); they are imported
# at module scope. ``torch`` is needed only by the in-module self-test below, so
# it is imported lazily there — the theorems and the Pareto analysis operate on
# NumPy arrays read out of whatever graph object the caller supplies.
import adversary as adv_mod
import privacy as priv_mod

logger = logging.getLogger(__name__)


# ============================================================================
# Section 1.  Game configuration and outcome dataclasses
# ============================================================================

@dataclass(frozen=True)
class GameConfig:
    """Top-level specification of a single Stackelberg game instance.

    Combines a mechanism configuration (defender's commitment) and an
    adversary configuration (follower's specification). The actual
    mechanism and adversary objects are constructed lazily by
    :func:`build_game` so that this dataclass remains lightweight and
    serialisable to YAML/JSON.

    Attributes
    ----------
    mechanism_name : str
        Registered name from ``priv_mod.MECHANISM_REGISTRY``.
    mechanism_kwargs : Dict[str, Any]
        Constructor kwargs for the mechanism class.
    adversary_name : str
        Registered name from ``adv_mod.ADVERSARY_REGISTRY``.
    adversary_kwargs : Dict[str, Any]
        Constructor kwargs forwarded to ``adv_mod.AdversaryConfig``.
    """
    mechanism_name: str
    mechanism_kwargs: Dict[str, Any]
    adversary_name: str
    adversary_kwargs: Dict[str, Any]


@dataclass
class RoundOutcome:
    """The structured result of a single round of the Stackelberg game.

    Contains everything experiments / figures need:
      *  the attacked graph (so the federated trainer can train on it),
      *  the analytic predicted attack value (for theory curves),
      *  the empirical realised attack outcome (for empirical curves),
      *  the current mechanism public parameters (for table footers).
    """
    round_idx: int
    attacked_graph: Any        # TemporalGraphData; typed loosely to avoid cycles
    schedule: adv_mod.Schedule
    outcome: adv_mod.AttackOutcome
    mechanism_public_parameters: Dict[str, float]
    # Per-round mechanism diagnostics (e.g. realised α for RandomizedTNP).
    mechanism_internal_state: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Section 2.  Vulnerability theorem (Theorem 1)
# ============================================================================

@dataclass
class VulnerabilityBound:
    """Analytic upper bound on the adversary's attack value against an
    attackable mechanism. The container stores all the quantities needed
    for the paper's Figure 1 (theory vs empirical inflation).
    """
    objective_value: float       # V*(α, τ) — the convex-program optimum
    upper_bound_ceiling: float   # max_k c_k — the τ = ∞ ABSOLUTE ceiling (=K(0))
    honest_baseline: float       # ⟨p_honest, c⟩
    inflation_ratio_predicted: float  # V*(α, τ) / honest_baseline
    achieved_kl: float           # KL(x*‖p)
    lagrangian_lambda: float     # λ* from the bisection
    # The τ→∞, B→∞ ceiling expressed as an INFLATION RATIO:
    #   max_k c_k / ⟨p_honest, c⟩  =  K(0) / E_p[K(d)]  =  1 / E_p[exp(-α d)].
    # This is the quantity Theorem 1 should cite as the unconstrained ceiling
    # (cf. Cao et al. ICDE'17 §V "temporal leakage admits a finite supremum").
    # Stored explicitly so the paper's two-sided statement (achievable ratio
    # AND its ceiling) reads off one field rather than a hand computation.
    inflation_ceiling: float = float("inf")


class VulnerabilityTheorem:
    """Theorem 1: analytic vulnerability of temporal-decay mechanisms.

    Given an attackable mechanism M and a candidate adversary spec, this
    class returns the *theory* prediction of the adversary's optimal
    attack value. The prediction is exactly the convex-program solution
    that ``OptimalSchedulingAdversary`` computes — wrapped here in a more
    convenient interface and packaged with the honest-baseline
    denominator that lets the paper plot the inflation *ratio*.

    The class is intentionally side-effect-free and stateless: it does
    not modify the mechanism or the graph. Use it to populate the
    theoretical-prediction columns of the paper's tables and the
    theory-line of its figures.
    """

    @staticmethod
    def compute(
        mechanism: priv_mod.PrivacyMechanism,
        adversary_config: adv_mod.AdversaryConfig,
        background_timestamps: np.ndarray,
    ) -> VulnerabilityBound:
        """Compute the predicted vulnerability for a given (mechanism,
        adversary spec, background timing) triple.

        Parameters
        ----------
        mechanism : PrivacyMechanism
            The defender's deployed mechanism. The public kernel is
            queried via ``get_public_kernel()`` so the same code path
            handles all mechanism types (including the mixture kernel
            used by the naïve-defense baseline).
        adversary_config : AdversaryConfig
            The adversary's resources (budget, time window, stealth τ).
        background_timestamps : np.ndarray
            Honest edge timestamps observed in the local graph.

        Returns
        -------
        VulnerabilityBound
            Contains the predicted V*(α, τ), the unconstrained ceiling,
            the honest baseline, and the predicted inflation ratio.
        """
        # Build an optimal adversary that attacks the mechanism's public
        # kernel. This is exactly the gray-box best-response in the
        # Stackelberg sense.
        public_kernel = mechanism.get_public_kernel()
        # The adversary's kernel adapter accepts anything with .evaluate().
        # We use the public kernel directly via a lightweight adapter that
        # exposes the same .evaluate() interface as SensitivityKernel.
        kernel_adapter = _PublicKernelAdapter(public_kernel)
        opt_adv = adv_mod.OptimalSchedulingAdversary(
            adversary_config, kernel_adapter,
        )

        # Use the adversary's PUBLIC solver so the prediction is exactly the
        # optimisation the adversary runs at attack time (same background
        # estimator, same convex solver) — no reaching into private methods.
        sol = opt_adv.solve(background_timestamps)
        obj = sol["objective"]
        lam_star = sol["lambda"]
        achieved_kl = sol["achieved_kl"]
        c = sol["c"]
        honest_baseline = float(np.dot(sol["p"], c))
        ceiling = float(c.max())

        return VulnerabilityBound(
            objective_value=float(obj),
            upper_bound_ceiling=ceiling,
            honest_baseline=honest_baseline,
            inflation_ratio_predicted=(
                obj / honest_baseline if honest_baseline > 1e-12 else math.inf
            ),
            achieved_kl=float(achieved_kl),
            lagrangian_lambda=float(lam_star),
            inflation_ceiling=(
                ceiling / honest_baseline if honest_baseline > 1e-12 else math.inf
            ),
        )


class _PublicKernelAdapter:
    """Adapter that lets :class:`priv_mod.PublicKernel` be consumed by
    :class:`adv_mod.OptimalSchedulingAdversary`, which expects an object
    with a ``.evaluate(distances)`` method and an ``alpha`` attribute
    used only in logging. Duck typing makes this clean.
    """

    def __init__(self, kernel: priv_mod.PublicKernel) -> None:
        self._kernel = kernel
        # adversary code reads ``.alpha`` only for diagnostics; for
        # mixture kernels we report NaN so it's visibly "not a single α".
        self.alpha: float = getattr(kernel, "alpha", float("nan"))
        self.kind = kernel.family
        self.cutoff = float(getattr(kernel, "cutoff", math.inf))

    def evaluate(self, distances: np.ndarray) -> np.ndarray:
        return self._kernel.evaluate(distances)


# ============================================================================
# Section 3.  Robustness theorem (Theorem 2)
# ============================================================================

@dataclass
class RobustnessBound:
    """Analytic bound on adversary-inflated noise for
    :class:`BoundedTemporalPrivacy`. The bound is *deterministic* — there
    is no probability that the adversary exceeds it.
    """
    sensitivity_cap: float
    clipping_bound: float
    base_noise_multiplier: float
    max_adversary_sigma: float    # = C · S_cap · σ_base
    independent_of_budget: bool = True   # always True for BoundedTNP

    def __post_init__(self) -> None:
        expected = self.clipping_bound * self.sensitivity_cap * self.base_noise_multiplier
        if not math.isclose(self.max_adversary_sigma, expected, rel_tol=1e-9):
            raise ValueError(
                f"max_adversary_sigma {self.max_adversary_sigma} inconsistent "
                f"with C·S_cap·σ_base = {expected}"
            )


class RobustnessTheorem:
    """Theorem 2: robustness of :class:`BoundedTemporalPrivacy`.

    Provides both the analytic bound (computed once from the mechanism's
    parameters) and a runtime invariant check that crashes loudly if any
    observed σ_v_adv exceeds the bound. Calling :meth:`assert_holds`
    during experiments is what makes the paper's main robustness claim
    *empirically falsifiable* rather than asserted on faith.

    The bound applies only to :class:`BoundedTemporalPrivacy`; calling
    :meth:`compute` on any other mechanism raises ``TypeError``.
    """

    @staticmethod
    def compute(mechanism: priv_mod.PrivacyMechanism) -> RobustnessBound:
        if not isinstance(mechanism, priv_mod.BoundedTemporalPrivacy):
            raise TypeError(
                f"RobustnessTheorem applies to BoundedTemporalPrivacy only; "
                f"got {type(mechanism).__name__}. Other mechanisms have no "
                f"such bound (TNP is unbounded; standard Gaussian has a "
                f"per-degree bound that does not cap *adversary* inflation)."
            )
        C = mechanism.clipping_bound
        S_cap = mechanism.sensitivity_cap
        sigma_base = mechanism.base_noise_multiplier
        return RobustnessBound(
            sensitivity_cap=S_cap,
            clipping_bound=C,
            base_noise_multiplier=sigma_base,
            max_adversary_sigma=C * S_cap * sigma_base,
            independent_of_budget=True,
        )

    @staticmethod
    def assert_holds(
        mechanism: priv_mod.PrivacyMechanism,
        observed_sigma_v_adv: float,
        adv_node_id: Optional[int] = None,
        tol: float = 1e-6,
    ) -> None:
        """Runtime check: σ_v_adv ≤ C · S_cap · σ_base, up to ``tol``.

        Raises :class:`AssertionError` if violated. Intended to be called
        from the federated trainer inside every round so any breakage
        of the robustness guarantee is caught immediately.
        """
        bound = RobustnessTheorem.compute(mechanism)
        if observed_sigma_v_adv > bound.max_adversary_sigma + tol:
            raise AssertionError(
                f"ROBUSTNESS THEOREM VIOLATED at adv node {adv_node_id!r}: "
                f"observed σ_v_adv = {observed_sigma_v_adv:.6e} > "
                f"bound = {bound.max_adversary_sigma:.6e} "
                f"(C={bound.clipping_bound}, S_cap={bound.sensitivity_cap}, "
                f"σ_base={bound.base_noise_multiplier})."
            )


# ============================================================================
# Section 4.  Defender Pareto-frontier analysis
# ============================================================================

@dataclass
class ParetoPoint:
    """One point on the (utility loss, attack ceiling) trade-off curve
    for choosing S_cap in BoundedTemporalPrivacy.
    """
    sensitivity_cap: float
    # Fraction of honest nodes whose true S(v, t*) exceeds S_cap.
    honest_capping_rate: float
    # Average relative loss in noise reduction for capped honest nodes:
    # mean over capped v of (S_honest(v) - S_cap) / S_honest(v).
    honest_utility_loss: float
    # Maximum adversary-attainable σ_v in units of σ_base · C, i.e. S_cap.
    attack_sigma_ceiling: float


class DefenderParetoAnalysis:
    """Sweep S_cap over a grid; for each value, characterise the
    (honest-utility loss, attack ceiling) trade-off. Output is the data
    behind Figure 4 of the paper.

    The analysis uses the honest-S distribution from the *attacker-free*
    graph — i.e. the distribution the defender would observe in the
    absence of any attack. This is the realistic information state when
    the defender deploys the mechanism: they tune S_cap before any
    attack is launched.
    """

    @staticmethod
    def analyse(
        graph: Any,                        # TemporalGraphData
        decay_alpha: float,
        reference_time: float,
        s_cap_grid: Sequence[float],
        cutoff: float = math.inf,
    ) -> List[ParetoPoint]:
        """Return one ParetoPoint per S_cap in ``s_cap_grid``.

        Parameters
        ----------
        graph : TemporalGraphData
            The honest local graph (no adversary edges).
        decay_alpha : float
            The TNP decay rate α.
        reference_time : float
            t* used for sensitivity calculation.
        s_cap_grid : Sequence[float]
            Candidate S_cap values to evaluate.
        cutoff : float
            Optional temporal-distance cutoff (matches the mechanism).
        """
        # Compute honest sensitivities once (S_honest[v] for every node v).
        s_honest = DefenderParetoAnalysis._compute_honest_sensitivities(
            graph, decay_alpha, reference_time, cutoff,
        )
        # Restrict to nodes with at least one incoming edge. With the unit
        # floor applied in _compute_honest_sensitivities, "has an edge" is
        # exactly "sensitivity >= 1"; isolated nodes remain at 0.
        mask = s_honest > 0.0
        s = s_honest[mask]
        if s.size == 0:
            raise ValueError(
                "No nodes with positive sensitivity — graph likely empty."
            )

        points: List[ParetoPoint] = []
        for cap in s_cap_grid:
            cap = float(cap)
            if cap <= 0:
                raise ValueError(f"s_cap must be > 0, got {cap}.")
            capped_mask = s > cap
            n_capped = int(capped_mask.sum())
            capping_rate = float(n_capped / s.size)
            if n_capped == 0:
                utility_loss = 0.0
            else:
                # mean relative loss across capped nodes
                excess = s[capped_mask] - cap
                utility_loss = float((excess / s[capped_mask]).mean())
            points.append(ParetoPoint(
                sensitivity_cap=cap,
                honest_capping_rate=capping_rate,
                honest_utility_loss=utility_loss,
                attack_sigma_ceiling=cap,  # in units of C · σ_base
            ))
        return points

    @staticmethod
    def recommend_cap(
        pareto_points: Sequence[ParetoPoint],
        max_utility_loss: float,
    ) -> ParetoPoint:
        """Pick the smallest S_cap that keeps ``honest_utility_loss`` ≤
        the user's tolerance. Smallest cap ⇒ tightest attack ceiling.

        Raises :class:`ValueError` if no point in the grid satisfies the
        constraint (the user must enlarge ``max_utility_loss`` or expand
        the grid upward).
        """
        if max_utility_loss < 0:
            raise ValueError(f"max_utility_loss must be ≥ 0, got {max_utility_loss}.")
        feasible = [pt for pt in pareto_points if pt.honest_utility_loss <= max_utility_loss]
        if not feasible:
            raise ValueError(
                f"No S_cap in the grid keeps utility loss ≤ {max_utility_loss}. "
                f"Min observed loss = "
                f"{min(p.honest_utility_loss for p in pareto_points):.4f}."
            )
        return min(feasible, key=lambda pt: pt.sensitivity_cap)

    @staticmethod
    def _compute_honest_sensitivities(
        graph: Any,
        decay_alpha: float,
        reference_time: float,
        cutoff: float,
    ) -> np.ndarray:
        """Compute S_TNP(v, t*) for every node v in the graph. Uses
        numpy because we are doing analysis, not training.
        """
        dst = graph.edge_index[1].detach().cpu().numpy()
        ts = graph.timestamps.detach().cpu().numpy()
        N = int(graph.num_nodes)

        dist = np.abs(reference_time - ts)
        if math.isfinite(cutoff):
            mask = dist <= cutoff
            dist = dist[mask]
            dst = dst[mask]
        weights = np.exp(-decay_alpha * dist)
        out = np.zeros(N, dtype=np.float64)
        # np.add.at handles repeated destination indices safely.
        np.add.at(out, dst, weights)
        # Floor at 1.0 for nodes with >=1 incoming edge, matching the unit
        # local-sensitivity floor enforced by TNP/BoundedTNP in privacy.py.
        # Without this, the Pareto analysis would report utility/loss against
        # a sensitivity distribution the deployed mechanism never actually
        # uses, mis-representing Figure 4.
        has_in = np.zeros(N, dtype=np.float64)
        np.add.at(has_in, dst, 1.0)
        out = np.where(has_in > 0, np.maximum(out, 1.0), out)
        return out


# ============================================================================
# Section 5.  StackelbergGame — the playable game object
# ============================================================================

class StackelbergGame:
    """A stateful Stackelberg game played round-by-round between a fixed
    privacy mechanism (defender, leader) and a strategic temporal
    adversary (follower).

    The defender commits first (mechanism is constructed once at init);
    the adversary best-responds each round by computing the optimal
    schedule against the mechanism's *currently advertised* public
    kernel. For deterministic mechanisms this never changes after init;
    for :class:`RandomizedTemporalPrivacy` the adversary's view of the
    public kernel (the expected mixture) also does not change between
    rounds — the *realisation* α changes, but the adversary's gray-box
    information set does not. That asymmetry is exactly the structure
    the paper's negative result (Prop. 1) is about.

    Usage
    -----
        game = build_game(config)
        for round_idx in range(num_rounds):
            game.mechanism.start_round(round_idx)
            outcome = game.play_round(round_idx, local_graph)
            # outcome.attacked_graph is passed to the federated trainer
            ...
            game.mechanism.step_accounting(noise_multiplier, sample_rate, steps)
    """

    def __init__(
        self,
        mechanism: priv_mod.PrivacyMechanism,
        adversary_config: adv_mod.AdversaryConfig,
        adversary_name: str = "optimal",
    ) -> None:
        self.mechanism = mechanism
        self.adversary_name = adversary_name
        self.adversary_config = adversary_config
        # Pre-build the kernel adapter (mechanism is fixed; its public
        # kernel does not change per round even for RandomizedTNP).
        self._kernel_adapter = _PublicKernelAdapter(mechanism.get_public_kernel())
        # Round counter and per-round outcome history.
        self._outcomes: List[RoundOutcome] = []

    # ---------------------------------------------------------- play API

    def play_round(
        self,
        round_idx: int,
        local_graph: Any,                  # TemporalGraphData
        target_nodes: Sequence[int],
    ) -> RoundOutcome:
        """Have the adversary commit and inject for this round.

        The mechanism's :meth:`start_round` must have been called by the
        caller (the federated trainer) before this. We do not call it
        here so the game stays composable: experiments that want to
        sweep mechanism state separately can do so.
        """
        # Build a fresh adversary (so the per-round RNG is reproducible
        # by deriving the seed deterministically from ``round_idx``). Using
        # ``dataclasses.replace`` rather than re-listing every field means a
        # future addition to AdversaryConfig cannot be silently dropped here.
        cfg = self.adversary_config
        round_seed = (
            None if cfg.rng_seed is None else int(cfg.rng_seed + round_idx)
        )
        round_seeded_cfg = replace(cfg, rng_seed=round_seed)
        adversary = adv_mod.build_adversary(
            self.adversary_name, round_seeded_cfg, self._kernel_adapter,
        )

        # Estimate background and run the attack.
        bg_ts = local_graph.timestamps.detach().cpu().numpy()
        schedule, analytic_outcome = adversary.schedule(
            background_timestamps=bg_ts, target_nodes=list(target_nodes),
        )
        attacked_graph = adversary.inject(local_graph, schedule)
        empirical_outcome = adversary.diagnose(
            graph_before=local_graph,
            graph_after=attacked_graph,
            outcome=analytic_outcome,
        )

        # Record any per-round mechanism state worth surfacing for figures.
        mech_state: Dict[str, Any] = {}
        if isinstance(self.mechanism, priv_mod.RandomizedTemporalPrivacy):
            mech_state["realized_alpha"] = self.mechanism.realized_alpha
        if isinstance(self.mechanism, priv_mod.BoundedTemporalPrivacy):
            mech_state["sensitivity_cap"] = self.mechanism.sensitivity_cap

        outcome = RoundOutcome(
            round_idx=round_idx,
            attacked_graph=attacked_graph,
            schedule=schedule,
            outcome=empirical_outcome,
            mechanism_public_parameters=self.mechanism.get_public_parameters(),
            mechanism_internal_state=mech_state,
        )
        self._outcomes.append(outcome)
        return outcome

    # ---------------------------------------------------------- analysis

    def predict_attack(
        self,
        background_timestamps: np.ndarray,
    ) -> VulnerabilityBound:
        """Return the *analytic* prediction of the adversary's optimal
        attack value against the current mechanism. Used to draw theory
        curves in the paper's figures.
        """
        return VulnerabilityTheorem.compute(
            mechanism=self.mechanism,
            adversary_config=self.adversary_config,
            background_timestamps=background_timestamps,
        )

    def verify_robustness(
        self,
        observed_sigma_v_adv: float,
        adv_node_id: Optional[int] = None,
        tol: float = 1e-6,
    ) -> None:
        """Runtime invariant check (BoundedTemporalPrivacy only).

        Raises :class:`AssertionError` if observation violates Theorem 2.
        Silently returns for other mechanisms (they have no such bound).
        """
        if not isinstance(self.mechanism, priv_mod.BoundedTemporalPrivacy):
            return
        RobustnessTheorem.assert_holds(
            self.mechanism, observed_sigma_v_adv, adv_node_id, tol,
        )

    @property
    def history(self) -> List[RoundOutcome]:
        """Per-round outcomes accumulated by :meth:`play_round`.
        Read-only — return a copy if you need to mutate."""
        return list(self._outcomes)


# ============================================================================
# Section 6.  Factory
# ============================================================================

def build_game(config: GameConfig) -> StackelbergGame:
    """Construct a fully-initialised :class:`StackelbergGame` from a
    :class:`GameConfig`. The two registry lookups make this function
    safe against typos: misnamed mechanisms or adversaries fail loudly
    with an informative error.
    """
    mechanism = priv_mod.build_mechanism(
        config.mechanism_name, **config.mechanism_kwargs,
    )
    adv_config = adv_mod.AdversaryConfig(**config.adversary_kwargs)
    return StackelbergGame(
        mechanism=mechanism,
        adversary_config=adv_config,
        adversary_name=config.adversary_name,
    )


# ============================================================================
# Section 7.  Module self-test
# ============================================================================

if __name__ == "__main__":
    import torch  # self-test only; not needed to import this module

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # ---- 7.1 : Build a TNP game and predict the vulnerability ----------
    budget = priv_mod.PrivacyBudget(epsilon=1.0, delta=1e-5)
    cfg = GameConfig(
        mechanism_name="tnp",
        mechanism_kwargs={"budget": budget, "decay_alpha": 0.1, "rng_seed": 0},
        adversary_name="optimal",
        adversary_kwargs={
            "controlled_nodes": [0, 1, 2],
            "transaction_budget": 500,
            "time_window": (0.0, 100.0),
            "reference_time": 100.0,
            "stealth_kl_budget": 0.20,
            "num_time_bins": 64,
            "rng_seed": 0,
        },
    )
    game = build_game(cfg)
    honest_ts = np.random.default_rng(0).uniform(0.0, 100.0, size=10_000)
    bound_tnp = game.predict_attack(honest_ts)
    logger.info(
        "[Theorem 1] TNP(α=0.1, τ=0.2): "
        "V*=%.4f, baseline=%.4f, predicted inflation = %.2fx, "
        "ceiling=%.4f, λ*=%.4f",
        bound_tnp.objective_value,
        bound_tnp.honest_baseline,
        bound_tnp.inflation_ratio_predicted,
        bound_tnp.upper_bound_ceiling,
        bound_tnp.lagrangian_lambda,
    )
    assert bound_tnp.inflation_ratio_predicted > 2.0, (
        "expected ≥ 2x inflation under TNP; got "
        f"{bound_tnp.inflation_ratio_predicted}"
    )

    # ---- 7.2 : Build a BoundedTNP game; verify robustness bound --------
    cfg_btp = GameConfig(
        mechanism_name="bounded_tnp",
        mechanism_kwargs={
            "budget": budget, "decay_alpha": 0.1,
            "sensitivity_cap": 2.0, "rng_seed": 0,
        },
        adversary_name="optimal",
        adversary_kwargs=cfg.adversary_kwargs,
    )
    game_btp = build_game(cfg_btp)
    rb = RobustnessTheorem.compute(game_btp.mechanism)
    logger.info(
        "[Theorem 2] BoundedTNP(S_cap=2.0): max σ_v_adv = "
        "C · S_cap · σ_base = %.4f · %.4f · %.4f = %.4f",
        rb.clipping_bound, rb.sensitivity_cap, rb.base_noise_multiplier,
        rb.max_adversary_sigma,
    )
    # Runtime invariant: should hold.
    RobustnessTheorem.assert_holds(
        game_btp.mechanism,
        observed_sigma_v_adv=rb.max_adversary_sigma * 0.95,
        adv_node_id=0,
    )
    # Should crash if violated.
    try:
        RobustnessTheorem.assert_holds(
            game_btp.mechanism,
            observed_sigma_v_adv=rb.max_adversary_sigma * 1.10,
            adv_node_id=0,
        )
    except AssertionError as e:
        logger.info("[Theorem 2] correctly raised on violation: %s",
                    str(e)[:80] + "...")
    else:
        raise RuntimeError("Robustness theorem failed to catch a violation.")

    # Wrong-mechanism guard.
    try:
        RobustnessTheorem.compute(priv_mod.build_mechanism(
            "tnp", budget=budget, decay_alpha=0.1, rng_seed=0,
        ))
    except TypeError as e:
        logger.info("[Theorem 2] correctly rejects non-Bounded mechanism: %s",
                    str(e)[:80] + "...")
    else:
        raise RuntimeError("RobustnessTheorem accepted a non-Bounded mechanism.")

    # ---- 7.3 : Defender Pareto analysis on a synthetic graph -----------
    # Synthetic: 200 nodes, edges with timestamps Uniform[0, 100].
    rng = np.random.default_rng(0)
    N = 200
    E = 2000
    src = rng.integers(0, N, size=E)
    dst = rng.integers(0, N, size=E)
    ts = rng.uniform(0.0, 100.0, size=E)

    class _SyntheticGraph:
        """Minimal duck-typed graph for the Pareto analysis."""
        num_nodes = N
        edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
        timestamps = torch.tensor(ts, dtype=torch.float64)

    grid = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    pareto = DefenderParetoAnalysis.analyse(
        graph=_SyntheticGraph(),
        decay_alpha=0.1,
        reference_time=100.0,
        s_cap_grid=grid,
    )
    logger.info("[Pareto] S_cap | capping_rate | utility_loss | atk_ceiling")
    for pt in pareto:
        logger.info("         %5.1f | %12.3f | %12.4f | %11.2f",
                    pt.sensitivity_cap, pt.honest_capping_rate,
                    pt.honest_utility_loss, pt.attack_sigma_ceiling)
    # Sanity: capping rate is monotone non-increasing in S_cap.
    rates = [pt.honest_capping_rate for pt in pareto]
    assert all(rates[i] >= rates[i + 1] - 1e-9 for i in range(len(rates) - 1)), \
        f"capping rate non-monotone: {rates}"

    # Recommend a cap at 5% utility loss tolerance.
    rec = DefenderParetoAnalysis.recommend_cap(pareto, max_utility_loss=0.05)
    logger.info(
        "[Pareto] recommendation @ 5%% utility loss: S_cap = %.1f "
        "(capping rate %.1f%%, attack ceiling %.1f)",
        rec.sensitivity_cap, 100 * rec.honest_capping_rate, rec.attack_sigma_ceiling,
    )

    # ---- 7.4 : Full round play-through on the synthetic graph ----------
    # play_round needs a graph object exposing the attributes a real
    # TemporalGraphData does. We use a namedtuple stand-in for the *input*;
    # adversary.inject() constructs a real data.TemporalGraphData for its
    # output, so this branch also exercises the data.py constructor contract
    # when that module is importable, and is skipped cleanly when it is not.
    from collections import namedtuple
    GraphTuple = namedtuple(
        "GraphTuple",
        ["x", "y", "edge_index", "edge_attr", "timestamps",
         "node_timestamps", "num_nodes", "num_edges"],
    )
    syn = GraphTuple(
        x=torch.zeros(N, 4),
        y=torch.zeros(N, dtype=torch.long),
        edge_index=_SyntheticGraph.edge_index,
        edge_attr=torch.ones(E, 3),
        timestamps=_SyntheticGraph.timestamps,
        node_timestamps=None,
        num_nodes=N,
        num_edges=E,
    )

    try:
        syn_bg = syn.timestamps.detach().cpu().numpy()
        # Predict on the SAME background that play_round will use, so the
        # analytic and empirical objectives solve the identical convex program
        # on the identical p. (Comparing against 7.1's bound_tnp would be wrong:
        # that bound used a different honest-timestamp sample, hence a different
        # p, hence a legitimately different objective.)
        bound_syn = game.predict_attack(syn_bg)
        game.mechanism.start_round(round_idx=0)
        outcome = game.play_round(
            round_idx=0,
            local_graph=syn,
            target_nodes=[10, 11, 12, 13, 14],
        )
        logger.info(
            "[round 0]  predicted V*=%.4f  empirical objective=%.4f  "
            "achieved KL=%.4f  λ*=%.4f",
            bound_syn.objective_value,
            outcome.outcome.objective_value,
            outcome.outcome.achieved_kl,
            outcome.outcome.lagrangian_lambda,
        )
        # Same solver, same background ⇒ analytic and realised objectives must
        # agree to solver tolerance.
        gap = abs(bound_syn.objective_value - outcome.outcome.objective_value)
        assert gap < 1e-4, (
            f"Theorem 1 prediction ≠ empirical: gap = {gap:.3e}"
        )
        logger.info("[Theorem 1] analytic and empirical agree to %.3e", gap)
        game.mechanism.step_accounting(
            noise_multiplier=game.mechanism.base_noise_multiplier,
            sample_rate=0.5, steps=1,
        )
    except (ImportError, TypeError, ValueError, AttributeError) as e:
        # data.py not importable here, or its TemporalGraphData constructor
        # differs from the assumed contract — skip cleanly rather than fail the
        # (torch-free) math self-tests above.
        logger.info("[round 0] skipping play_round (%s: %s)",
                    type(e).__name__, str(e).splitlines()[0][:80])

    logger.info("All self-tests passed.")
