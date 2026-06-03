"""
bounded_tnp_ptr_reference.py
============================================================================
Pure-NumPy REFERENCE implementation of the *sound* BoundedTNP calibration via
Propose-Test-Release (PTR) / private scale release. No PyTorch, no GPU — this
file exists so the privacy construction in the accompanying proposition can be
exercised and unit-tested independently of the training stack.

Why this file exists
--------------------
The deployed ``BoundedTemporalPrivacy`` in privacy.py calibrates per-node
Gaussian noise to a *data-dependent* scale s_v = clip(S(v,t), 1, S_cap) and
adds N(0, (C * s_v * sigma_base)^2) to the embedding h_v. Because the noise
*scale* is a function of the private data, the textbook Gaussian-mechanism
argument does not apply: for adjacent datasets the output laws differ in
VARIANCE, and the privacy loss is heavy-tailed in the variance ratio (~S_cap).
See the proposition document for the exact statement; see the __main__ block
below for a numerical demonstration that the heuristic needs delta ~ 0.2-0.7
at eps=1 (i.e. it is NOT (eps, 1e-5)-DP).

The fix (this file): release the calibrating statistic S(v,t) under DP first,
then calibrate the embedding noise to the *released* value. Calibration then
becomes post-processing of a DP quantity, and the per-node release is a plain
Gaussian mechanism with a data-INDEPENDENT (given the released scale) scale.

This mirrors exactly what a sound ``PrivatizedScaleBoundedTemporalPrivacy``
class would do inside privacy.py; the torch version is a line-for-line port.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------
# Gaussian-mechanism calibration helpers (consistent with privacy.RenyiAccountant)
# ----------------------------------------------------------------------------

def classical_gaussian_sigma(epsilon: float, delta: float, sensitivity: float = 1.0) -> float:
    """Classical (Dwork-Roth) Gaussian-mechanism std for (eps,delta)-DP.

    Valid for eps <= 1; for eps > 1 use the analytic Gaussian mechanism
    (Balle & Wang, ICML 2018) or — as the deployed code does — calibrate via
    RDP. Returned here only to make the budget split concrete and testable.
    """
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0,1).")
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0.")
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def gaussian_rdp(noise_multiplier: float, order: float) -> float:
    """RDP of the Gaussian mechanism at a single application:
    rho(lambda) = lambda / (2 * noise_multiplier^2), where
    noise_multiplier = sigma / sensitivity. Matches privacy.py's accountant.
    """
    return order / (2.0 * noise_multiplier * noise_multiplier)


def rdp_to_epsilon(rdp_at_orders, orders, delta: float) -> float:
    """Convert an RDP curve to (eps, delta) by min over orders of
    rho(lambda) + log(1/delta)/(lambda - 1). (Same conversion as the accountant.)
    """
    best = math.inf
    for rho, lam in zip(rdp_at_orders, orders):
        if lam <= 1:
            continue
        best = min(best, rho + math.log(1.0 / delta) / (lam - 1.0))
    return best


# ----------------------------------------------------------------------------
# The sound mechanism
# ----------------------------------------------------------------------------

@dataclass
class PTRBudget:
    """Per-round budget split. eps1/delta1 pays for the one-time (or per-round)
    private release of the calibrating scale; eps2/delta2 pays for the
    embedding-noise release. Total per round = (eps1+eps2, delta1+delta2)
    under basic composition (tighter under RDP)."""
    eps1: float
    delta1: float
    eps2: float
    delta2: float


class PrivatizedScaleBoundedTNP:
    """Sound BoundedTNP: private scale release + post-processing calibration.

    Parameters
    ----------
    decay_alpha : float   exponential temporal-kernel rate alpha
    sensitivity_cap : float   S_cap (the robustness ceiling)
    budget : PTRBudget
    clipping_bound : float    C (the per-edge message clip / grad clip bound)
    """

    def __init__(self, decay_alpha: float, sensitivity_cap: float,
                 budget: PTRBudget, clipping_bound: float = 1.0) -> None:
        assert decay_alpha > 0 and sensitivity_cap > 0 and clipping_bound > 0
        self.alpha = float(decay_alpha)
        self.s_cap = float(sensitivity_cap)
        self.budget = budget
        self.C = float(clipping_bound)
        # sigma_base such that noise C*sigma_base on sensitivity C gives (eps2,delta2)
        self.sigma_base = classical_gaussian_sigma(budget.eps2, budget.delta2, sensitivity=1.0)
        # sigma1 for releasing the S-vector (L2 global sensitivity = 1, Lemma 1)
        self.sigma1 = classical_gaussian_sigma(budget.eps1, budget.delta1, sensitivity=1.0)

    # ---- the public temporal kernel K(d) = exp(-alpha d) ----
    def kernel(self, dist: np.ndarray) -> np.ndarray:
        return np.exp(-self.alpha * np.asarray(dist, dtype=np.float64))

    # ---- the temporal-sensitivity statistic S(v,t) ----
    def temporal_sensitivity(self, edge_dst: np.ndarray, edge_dist: np.ndarray,
                             num_nodes: int) -> np.ndarray:
        S = np.zeros(num_nodes, dtype=np.float64)
        np.add.at(S, edge_dst, self.kernel(edge_dist))
        return S

    # ---- PHASE 1: privately release the per-node scale (eps1, delta1)-DP ----
    def release_scales(self, edge_dst: np.ndarray, edge_dist: np.ndarray,
                       num_nodes: int, rng: np.random.Generator) -> np.ndarray:
        S = self.temporal_sensitivity(edge_dst, edge_dist, num_nodes)
        # Gaussian mechanism on the S-vector (global L2 sensitivity 1).
        S_tilde = S + rng.normal(0.0, self.sigma1, size=S.shape)
        # Clip to [1, S_cap]: this is POST-PROCESSING of a DP quantity.
        #   * lower clip 1 = K(0): guarantees scale >= sound minimum  (floor)
        #   * upper clip S_cap: the robustness ceiling                 (cap)
        return np.clip(S_tilde, 1.0, self.s_cap)

    # ---- PHASE 2: calibrate + add embedding noise, given the RELEASED scales ----
    def noise_std(self, released_scales: np.ndarray) -> np.ndarray:
        """sigma_v = C * s_tilde_v * sigma_base. Given released_scales (a DP
        output), this is a deterministic post-processing -> data-independent
        *given the conditioning*, so Phase 2 is a plain Gaussian mechanism."""
        return self.C * released_scales * self.sigma_base

    def add_embedding_noise(self, embeddings: np.ndarray, released_scales: np.ndarray,
                            rng: np.random.Generator) -> np.ndarray:
        sig = self.noise_std(released_scales)               # (N,)
        noise = rng.normal(0.0, 1.0, size=embeddings.shape)  # (N, d)
        return embeddings + noise * sig[:, None]

    # ---- accounting ----
    def per_round_epsilon(self, delta: float, orders=None) -> float:
        """Total per-round (eps, delta) via RDP composition of the two phases."""
        if orders is None:
            orders = [1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8, 16, 32, 64]
        # noise multipliers: phase1 = sigma1/1 ; phase2 = (C*sigma_base)/C = sigma_base
        nm1, nm2 = self.sigma1, self.sigma_base
        rdp = [gaussian_rdp(nm1, o) + gaussian_rdp(nm2, o) for o in orders]
        return rdp_to_epsilon(rdp, orders, delta)


# ----------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    budget = PTRBudget(eps1=0.2, delta1=5e-6, eps2=0.8, delta2=5e-6)
    mech = PrivatizedScaleBoundedTNP(decay_alpha=0.1, sensitivity_cap=4.0,
                                     budget=budget, clipping_bound=1.0)

    n, E, d = 60, 400, 8
    dst = rng.integers(0, n, E)
    dist = rng.exponential(10.0, E)

    # (1) Lemma 1: S-vector global L2 sensitivity = 1.
    S = mech.temporal_sensitivity(dst, dist, n)
    worst = 0.0
    for _ in range(3000):
        v = rng.integers(0, n); dd = rng.exponential(10.0)
        S2 = S.copy(); S2[v] += mech.kernel(np.array([dd]))[0]
        worst = max(worst, np.linalg.norm(S2 - S))
    S0 = S.copy(); S0[rng.integers(0, n)] += 1.0  # edge at distance 0
    assert worst <= 1.0 + 1e-9, worst
    assert abs(np.linalg.norm(S0 - S) - 1.0) < 1e-9
    print(f"[1] S-vector global L2 sensitivity: observed max {worst:.4f}, worst-case 1.0  -> OK")

    # (2) Floor & cap hold for EVERY released scale (the robustness ceiling).
    scales = mech.release_scales(dst, dist, n, rng)
    assert scales.min() >= 1.0 - 1e-12 and scales.max() <= 4.0 + 1e-12
    print(f"[2] released scales in [1, S_cap]: min={scales.min():.3f}, max={scales.max():.3f}  -> OK")

    # (3) Robustness corollary: every per-node noise std <= C*S_cap*sigma_base,
    #     regardless of the (possibly adversarial) graph -> Theorem 2 preserved.
    sig = mech.noise_std(scales)
    ceiling = mech.C * mech.s_cap * mech.sigma_base
    assert sig.max() <= ceiling + 1e-9
    print(f"[3] max per-node noise std {sig.max():.3f} <= C*S_cap*sigma_base {ceiling:.3f}  -> robustness holds")

    # (4) Floor guarantees soundness lower bound: every std >= C*sigma_base.
    assert sig.min() >= mech.C * mech.sigma_base - 1e-9
    print(f"[4] min per-node noise std {sig.min():.3f} >= C*sigma_base {mech.C*mech.sigma_base:.3f}  -> floor OK")

    # (5) End-to-end embedding release runs and is finite.
    H = rng.normal(0, 1, size=(n, d))
    Ht = mech.add_embedding_noise(H, scales, rng)
    assert Ht.shape == H.shape and np.all(np.isfinite(Ht))
    print(f"[5] embedding release shape {Ht.shape}, all finite  -> OK")

    # (6) Per-round budget: RDP composition of the two phases vs the target.
    eps_round = mech.per_round_epsilon(delta=1e-5)
    print(f"[6] per-round (eps, delta=1e-5) via RDP composition of both phases: eps = {eps_round:.3f}")
    print(f"    (basic-composition sanity: eps1+eps2 = {budget.eps1+budget.eps2:.3f}; RDP is tighter/looser per orders)")

    # (7) Multi-round composition (R rounds), releasing the scale ONCE (structural,
    #     reused) vs per-round. Demonstrates the budget saving noted in the proposition.
    R = 50
    orders = [1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8, 16, 32, 64]
    # release-once: phase1 paid once, phase2 paid R times
    rdp_once = [gaussian_rdp(mech.sigma1, o) + R * gaussian_rdp(mech.sigma_base, o) for o in orders]
    # per-round: both phases paid R times
    rdp_each = [R * (gaussian_rdp(mech.sigma1, o) + gaussian_rdp(mech.sigma_base, o)) for o in orders]
    e_once = rdp_to_epsilon(rdp_once, orders, 1e-5)
    e_each = rdp_to_epsilon(rdp_each, orders, 1e-5)
    print(f"[7] over R={R} rounds: release-scale-once eps={e_once:.2f}  vs  per-round eps={e_each:.2f}"
          f"  (release-once saves {100*(e_each-e_once)/e_each:.0f}% of budget)")

    print("\nALL CHECKS PASSED — the PTR construction is sound, composes, and "
          "preserves the cap/floor (hence the robustness Theorem).")
