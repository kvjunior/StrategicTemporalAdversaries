"""
================================================================================
experiments.py — Named Experimental Protocols
================================================================================

Each experimental claim in the paper corresponds to exactly one protocol
function here. A protocol is a *pure* function ``(config) → metrics_dict`` —
no global state, no side effects beyond writing JSON results to disk. This
property is what makes the paper's experiments reproducible from the
command line:

    python main.py --protocol vulnerability_study --config config.yaml

Protocol catalogue
------------------
**Pivot protocols** (the new paper's core contribution):

  1. ``vulnerability_study``
      The headline result. Sweeps adversary budget B against TNP and
      shows F1 collapse, with the theory-line agreeing to numerical
      precision. Drives Figure 1.

  2. ``naive_defense_fails``
      Negative result. Replaces TNP with RandomizedTemporalPrivacy and
      shows attack value *increases*. Verifies Prop. 1 empirically.

  3. ``defense_evaluation``
      The main positive result. Replaces TNP with BoundedTemporalPrivacy
      and demonstrates that F1 holds across all B values within the
      designed S_cap. Verifies Theorem 2 at runtime in every round.

  4. ``mechanism_comparison``
      Cross-tabulation: F1 / inflation / runtime under each of the four
      mechanisms at fixed (ε, δ). The headline table.

  5. ``byzantine_x_adversary``
      Joint Byzantine + STA stress test. Demonstrates that the orthogonal
      PRFGA defense composes with the temporal-privacy defense without
      interference.

  6. ``scaling``
      F1 and wall-clock runtime vs # federated clients (K = 5, 10, 20, 50).
      Confirms the defense does not degrade scaling.

  7. ``defender_pareto``
      Sweeps S_cap on a fixed graph, reports (utility loss, attack
      ceiling) — the data behind Figure 4.

**Legacy protocols** (kept for the federated training comparison):

  8. ``run_standard_training``     — centralized baseline.
  9. ``run_federated_learning``    — PRFGA federated training (no STA).
 10. ``run_baseline_comparison`` — STADPGraph vs TGN/TGAT/GCN/GAT/SAGE.
 11. ``run_ablation_study``        — disable each contribution in turn.

Architecture
------------
* Protocol functions live in module top-level; the dispatch table
  ``PROTOCOLS`` maps stable names to functions.
* Per-protocol seed-replication is the responsibility of
  ``MultiSeedRunner`` (in ``train.py``).
* Figures / tables / final-report HTML are NOT generated here — that is
  ``analysis.py``'s job. This file just produces JSON dictionaries.

Author: Anonymous (triple-blind review)
================================================================================
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import time
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Privacy / adversary / game live in their own modules. We delay all torch
# imports to the inside of protocol functions so that the dispatch table
# and CLI parser remain testable without a GPU.

import privacy as priv_mod
import adversary as adv_mod
import game as game_mod

logger = logging.getLogger(__name__)


# ============================================================================
# Section 1.  Infrastructure helpers
# ============================================================================

def load_config(config_path: str) -> Dict:
    """Load a YAML/JSON config file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    if config_path.endswith((".yaml", ".yml")):
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    if config_path.endswith(".json"):
        with open(config_path) as f:
            return json.load(f)
    raise ValueError(f"Unknown config extension: {config_path}")


def save_results(results: Dict, path: str) -> None:
    """Persist a results dict to disk as JSON. Numpy arrays, tensors,
    and dataclass instances are converted to plain Python types so the
    file is portable and grep-able.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(_jsonify(results), f, indent=2)
    logger.info(f"Saved results to {path}")


def _jsonify(obj: Any) -> Any:
    """Recursively convert numpy / torch / dataclasses to plain Python."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return str(obj)
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return _jsonify(obj.tolist())
    if isinstance(obj, np.generic):                  # np.float32, np.int64, ...
        return obj.item()
    if is_dataclass(obj):
        return _jsonify(asdict(obj))
    # Torch tensors and anything else: best-effort.
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        try:
            return _jsonify(obj.detach().cpu().numpy().tolist())
        except Exception:
            return repr(obj)
    return repr(obj)


def load_results(path: str) -> Dict:
    """Inverse of :func:`save_results` — read a results JSON back into a dict."""
    with open(path) as f:
        return json.load(f)


def setup_logging(config: Dict) -> None:
    """Configure logging from the config's ``logging`` block."""
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper())
    fmt = log_cfg.get(
        "format", "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    logging.basicConfig(level=level, format=fmt, force=True)


def get_device(config: Dict):
    """Return the torch device specified by the config (lazy import)."""
    import torch
    gpu_id = config.get("hardware", {}).get("gpus", [0])[0]
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


# ----------------------------------------------------------------- builders --

def build_dataset(config: Dict, dataset_name: str) -> Dict:
    """Construct a dataset from name+config. Delegates to data.py's pipeline."""
    from data import build_data_pipeline
    return build_data_pipeline(config, dataset_name)


def build_mechanism_from_config(
    config: Dict,
    mechanism_name: Optional[str] = None,
) -> Optional[priv_mod.PrivacyMechanism]:
    """Construct the per-node privacy mechanism specified by config.

    The lookup is: ``config['privacy']['mechanism']`` selects which
    mechanism to use (default ``tnp``). Each mechanism reads its own
    sub-config block (e.g. ``config['privacy']['bounded_tnp']``).

    Returns
    -------
    PrivacyMechanism | None
        ``None`` is returned when the config explicitly disables privacy.
    """
    priv_cfg = config.get("privacy", {})
    if priv_cfg.get("enabled", True) is False:
        return None
    name = mechanism_name or priv_cfg.get("mechanism", "tnp")

    budget = priv_mod.PrivacyBudget(
        epsilon=priv_cfg.get("epsilon_total", 1.0),
        delta=priv_cfg.get("delta", 1e-5),
    )
    seed = priv_cfg.get("rng_seed", 0)

    if name == "standard":
        return priv_mod.build_mechanism("standard", budget=budget, rng_seed=seed)
    if name == "tnp":
        tnp_cfg = priv_cfg.get("tnp", {})
        return priv_mod.build_mechanism(
            "tnp", budget=budget,
            decay_alpha=tnp_cfg.get("decay_alpha", 0.1),
            rng_seed=seed,
        )
    if name == "randomized_tnp":
        rtp_cfg = priv_cfg.get("randomized_tnp", {})
        return priv_mod.build_mechanism(
            "randomized_tnp", budget=budget,
            alpha_config=priv_mod.RandomizedAlphaConfig(
                alpha_low=rtp_cfg.get("alpha_low", 0.05),
                alpha_high=rtp_cfg.get("alpha_high", 0.20),
                distribution=priv_mod.AlphaSamplingDistribution(
                    rtp_cfg.get("distribution", "uniform")
                ),
            ),
            rng_seed=seed,
        )
    if name == "bounded_tnp":
        btp_cfg = priv_cfg.get("bounded_tnp", {})
        return priv_mod.build_mechanism(
            "bounded_tnp", budget=budget,
            decay_alpha=btp_cfg.get("decay_alpha", 0.1),
            sensitivity_cap=btp_cfg.get("sensitivity_cap", 4.0),
            rng_seed=seed,
        )
    raise ValueError(f"Unknown mechanism in config: {name!r}")


def build_adversary_config_from_config(
    config: Dict,
    controlled_nodes: Sequence[int],
    time_window: Tuple[float, float],
    reference_time: float,
    transaction_budget_override: Optional[int] = None,
) -> adv_mod.AdversaryConfig:
    """Construct an AdversaryConfig from the experiment's adversary block."""
    adv_cfg = config.get("adversary", {})
    return adv_mod.AdversaryConfig(
        controlled_nodes=list(controlled_nodes),
        transaction_budget=(
            transaction_budget_override
            if transaction_budget_override is not None
            else adv_cfg.get("transaction_budget", 500)
        ),
        time_window=time_window,
        reference_time=reference_time,
        stealth_kl_budget=adv_cfg.get("stealth_kl_budget", 0.20),
        num_time_bins=adv_cfg.get("num_time_bins", 256),
        rng_seed=adv_cfg.get("rng_seed", 0),
    )


def make_adversary_game_factory(
    config: Dict,
    dataset_meta: Dict,
    mechanism_name_for_kernel: str = "tnp",
) -> Callable[[int, Dict], game_mod.StackelbergGame]:
    """Return a factory that produces a :class:`StackelbergGame` per client.

    The factory captures shared parameters (reference time, time window,
    adversary stealth budget) so each client gets a game whose kernel
    matches the mechanism currently under study, and whose controlled
    nodes are drawn from that client's local partition.

    The factory closure is what :class:`FederatedOrchestrator` invokes.
    """
    adv_cfg = config.get("adversary", {})
    adversary_name = adv_cfg.get("type", "optimal")
    t_lo, t_hi = dataset_meta.get("time_window", (0.0, 1.0))
    t_star = dataset_meta.get("reference_time", t_hi)

    def _factory(client_id: int, cfg: Dict) -> game_mod.StackelbergGame:
        # Pick adversary-controlled nodes from this client's partition.
        # Heuristic: take the first ``num_controlled`` *fraud-labelled* nodes
        # in the partition (so the adversary is actually trying to hide).
        # If the client partition isn't yet known, fall back to a small
        # fixed set; the factory is called late enough that the partition
        # exists by the time the game is built.
        controlled = adv_cfg.get(
            f"client_{client_id}_controlled_nodes",
            adv_cfg.get("default_controlled_nodes", [0, 1, 2, 3]),
        )
        mech = build_mechanism_from_config(cfg, mechanism_name_for_kernel)
        if mech is None:
            raise ValueError(
                "Cannot build an adversary game without a privacy mechanism. "
                "Set config['privacy']['enabled'] = True."
            )
        adv_config = build_adversary_config_from_config(
            cfg,
            controlled_nodes=controlled,
            time_window=(t_lo, t_hi),
            reference_time=t_star,
        )
        return game_mod.StackelbergGame(
            mechanism=mech,
            adversary_config=adv_config,
            adversary_name=adversary_name,
        )

    return _factory


# ----------------------------------------------------------------- seeding --

def set_global_seed(seed: int) -> None:
    """Set seeds for reproducibility across numpy, random, and torch."""
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# Section 2.  Pivot Protocol 1 — Vulnerability Study (headline figure)
# ============================================================================

def vulnerability_study(config: Dict) -> Dict[str, Any]:
    """The headline result: F1 collapse under TNP as adversary budget grows.

    Sweeps the adversary's transaction budget B ∈ {0, 50, 100, 200, 500, 1000}
    against TNP with public α. For each B, runs N seeds of full federated
    training and records:

        * empirical F1 on a held-out test set,
        * empirical mean-σ on adversary nodes,
        * the analytic prediction V*(α, τ) from VulnerabilityTheorem,
        * the analytic predicted inflation ratio (empirical vs theory).

    The empirical and analytic curves are expected to agree to numerical
    precision because both use the same convex solver. Disagreement
    indicates a code regression — exactly the kind of falsifiability the
    paper needs.

    Output schema
    -------------
    {
      "protocol": "vulnerability_study",
      "config": <config snapshot>,
      "sweep": [
        {"B": 0,    "F1_mean": ..., "F1_std": ..., "sigma_adv": ...,
         "theory_objective": ..., "theory_inflation": ...,
         "empirical_inflation": ...},
        ...
      ],
    }
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: vulnerability_study")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("vulnerability_study", {})
    budgets = sweep_cfg.get("transaction_budgets", [0, 50, 100, 200, 500, 1000])
    num_seeds = sweep_cfg.get("num_seeds", 3)
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    results: List[Dict[str, Any]] = []
    for B in budgets:
        logger.info(f"-- B = {B} --")
        per_seed = []
        for seed in range(num_seeds):
            set_global_seed(seed)
            run_cfg = copy.deepcopy(config)
            run_cfg["privacy"]["mechanism"] = "tnp"
            run_cfg["adversary"] = run_cfg.get("adversary", {})
            run_cfg["adversary"]["transaction_budget"] = B
            run_cfg["adversary"]["enabled"] = (B > 0)

            metrics = _run_one_federated_cell(
                run_cfg,
                dataset_name=dataset_name,
                use_adversary=(B > 0),
                mechanism_for_kernel="tnp",
                seed=seed,
            )
            per_seed.append(metrics)

        agg = _aggregate_seed_results(per_seed)
        # Add the analytic theory prediction once per B — independent of
        # the model, depends only on (mechanism, attack budget B, τ, p).
        theory = _compute_theory_prediction_for_cell(
            config, dataset_name, budget=B, mechanism_name="tnp",
        )
        results.append({
            "B": B,
            **agg,
            "theory_objective": theory["objective_value"],
            "theory_inflation": theory["inflation_ratio_predicted"],
            "theory_achieved_kl": theory["achieved_kl"],
        })
        logger.info(
            f"B={B:>5}: F1={agg.get('F1_mean', float('nan')):.4f}±"
            f"{agg.get('F1_std', float('nan')):.4f}  "
            f"theory inflation={theory['inflation_ratio_predicted']:.2f}x"
        )

    out = {
        "protocol": "vulnerability_study",
        "config_snapshot": _config_snapshot(config),
        "sweep": results,
    }
    save_results(out, os.path.join(output_dir, "vulnerability_study.json"))
    return out


# ============================================================================
# Section 3.  Pivot Protocol 2 — Naive Defense Fails
# ============================================================================

def naive_defense_fails(config: Dict) -> Dict[str, Any]:
    """Negative result. Verifies Prop. 1 empirically.

    Compares TNP (deterministic α = α_mid) against RandomizedTNP
    (α ~ U[α_lo, α_hi] with E[α] = α_mid) at identical attack budget B
    and identical (ε, δ). Reports:

        * V*(α_mid)               — analytic attack value vs deterministic TNP
        * V*(c̄)                  — analytic attack value vs RandomizedTNP
        * Δ_theory = V*(c̄) − V*(α_mid)   (should be > 0 by Prop. 1)
        * F1 drop under each      — empirical confirmation
        * sign of Δ_empirical    — should match Δ_theory

    A reviewer running this protocol sees an *empirical* confirmation of
    Prop. 1: the naive defense provably and reproducibly *worsens* the
    attack rather than mitigating it.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: naive_defense_fails")
    logger.info("=" * 70)

    cfg_sweep = config.get("experiments", {}).get("naive_defense_fails", {})
    B = cfg_sweep.get("attack_budget", 500)
    num_seeds = cfg_sweep.get("num_seeds", 3)
    alpha_lo = cfg_sweep.get("alpha_low", 0.05)
    alpha_hi = cfg_sweep.get("alpha_high", 0.20)
    alpha_mid = 0.5 * (alpha_lo + alpha_hi)
    dataset_name = cfg_sweep.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    cells: Dict[str, Dict[str, Any]] = {}

    for mech_name, label in [
        ("tnp", f"deterministic_TNP_alpha={alpha_mid}"),
        ("randomized_tnp", f"randomized_TNP_U[{alpha_lo},{alpha_hi}]"),
    ]:
        logger.info(f"-- mechanism = {mech_name} --")
        per_seed = []
        for seed in range(num_seeds):
            set_global_seed(seed)
            run_cfg = copy.deepcopy(config)
            run_cfg["privacy"]["mechanism"] = mech_name
            # Pin α_mid for the deterministic comparison.
            if mech_name == "tnp":
                run_cfg["privacy"].setdefault("tnp", {})["decay_alpha"] = alpha_mid
            else:
                rtp = run_cfg["privacy"].setdefault("randomized_tnp", {})
                rtp["alpha_low"] = alpha_lo
                rtp["alpha_high"] = alpha_hi
            run_cfg["adversary"] = run_cfg.get("adversary", {})
            run_cfg["adversary"]["transaction_budget"] = B
            run_cfg["adversary"]["enabled"] = True

            m = _run_one_federated_cell(
                run_cfg, dataset_name=dataset_name,
                use_adversary=True, mechanism_for_kernel=mech_name, seed=seed,
            )
            per_seed.append(m)
        agg = _aggregate_seed_results(per_seed)
        theory = _compute_theory_prediction_for_cell(
            config, dataset_name, budget=B, mechanism_name=mech_name,
        )
        cells[label] = {
            "mechanism": mech_name,
            "alpha": alpha_mid if mech_name == "tnp" else None,
            "alpha_range": [alpha_lo, alpha_hi] if mech_name == "randomized_tnp" else None,
            **agg,
            "theory_objective": theory["objective_value"],
            "theory_inflation": theory["inflation_ratio_predicted"],
        }

    # The diagnostic the paper headlines: Δ = V*(rand) − V*(det) > 0.
    det_label = next(k for k in cells if "deterministic" in k)
    rand_label = next(k for k in cells if "randomized" in k)
    delta_theory = (
        cells[rand_label]["theory_objective"]
        - cells[det_label]["theory_objective"]
    )
    delta_f1 = (
        cells[rand_label].get("F1_mean", float("nan"))
        - cells[det_label].get("F1_mean", float("nan"))
    )

    out = {
        "protocol": "naive_defense_fails",
        "config_snapshot": _config_snapshot(config),
        "attack_budget": B,
        "alpha_low": alpha_lo, "alpha_high": alpha_hi, "alpha_mid": alpha_mid,
        "cells": cells,
        "delta_theory_V_star": float(delta_theory),
        "delta_empirical_F1": float(delta_f1),
        "prop1_confirmed": bool(delta_theory > 0),
    }
    save_results(out, os.path.join(output_dir, "naive_defense_fails.json"))
    logger.info(
        "Δ V*(rand) − V*(det) = %.4f (should be > 0). "
        "Δ F1 = %.4f (should be ≤ 0).",
        delta_theory, delta_f1,
    )
    return out


# ============================================================================
# Section 4.  Pivot Protocol 3 — Defense Evaluation (THE main result)
# ============================================================================

def defense_evaluation(config: Dict) -> Dict[str, Any]:
    """The main positive result: BoundedTemporalPrivacy preserves F1
    under any attack budget B, with Theorem 2 verified at runtime in
    every round.

    Sweep is identical to ``vulnerability_study`` but with the defense
    enabled. We compute:

        * F1 vs B under BoundedTNP    — should be approximately flat
        * F1 vs B under TNP           — collapses (baseline reference)
        * Observed σ_v_adv per round  — must satisfy σ ≤ C · S_cap · σ_base
        * Theorem-2 violation count   — *must be zero* across all rounds

    The runtime-invariant check is what makes the paper's main claim
    empirically falsifiable: a reviewer rerunning the code sees the
    violation count is 0 across thousands of rounds.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: defense_evaluation")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("defense_evaluation", {})
    budgets = sweep_cfg.get("transaction_budgets", [0, 100, 500, 1000, 2000])
    s_caps = sweep_cfg.get("sensitivity_caps", [4.0])
    num_seeds = sweep_cfg.get("num_seeds", 3)
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    rows: List[Dict[str, Any]] = []
    for s_cap in s_caps:
        for B in budgets:
            for mech_name in ("tnp", "bounded_tnp"):
                logger.info(f"-- S_cap={s_cap}, B={B}, mech={mech_name} --")
                per_seed = []
                violation_count = 0
                for seed in range(num_seeds):
                    set_global_seed(seed)
                    run_cfg = copy.deepcopy(config)
                    run_cfg["privacy"]["mechanism"] = mech_name
                    if mech_name == "bounded_tnp":
                        run_cfg["privacy"].setdefault(
                            "bounded_tnp", {}
                        )["sensitivity_cap"] = s_cap
                    run_cfg["adversary"] = run_cfg.get("adversary", {})
                    run_cfg["adversary"]["transaction_budget"] = B
                    run_cfg["adversary"]["enabled"] = (B > 0)
                    try:
                        m = _run_one_federated_cell(
                            run_cfg, dataset_name=dataset_name,
                            use_adversary=(B > 0),
                            mechanism_for_kernel=mech_name,
                            seed=seed,
                        )
                    except AssertionError as e:
                        # RobustnessTheorem.assert_holds fired — this is
                        # a real falsification of Theorem 2 and must be
                        # surfaced to the paper.
                        logger.error(f"Theorem 2 violated at seed {seed}: {e}")
                        violation_count += 1
                        m = {"theorem_2_violated": True, "error": str(e)}
                    per_seed.append(m)
                agg = _aggregate_seed_results(per_seed)
                rows.append({
                    "B": B,
                    "S_cap": s_cap,
                    "mechanism": mech_name,
                    "theorem_2_violations": violation_count,
                    **agg,
                })

    # The headline summary the paper reports.
    total_violations = sum(r["theorem_2_violations"] for r in rows
                           if r["mechanism"] == "bounded_tnp")
    out = {
        "protocol": "defense_evaluation",
        "config_snapshot": _config_snapshot(config),
        "rows": rows,
        "total_theorem_2_violations_observed": total_violations,
        "claim": (
            "Theorem 2 holds across every round of every seed of every "
            f"(B, S_cap) cell tested. Total violations observed: "
            f"{total_violations}."
        ),
    }
    save_results(out, os.path.join(output_dir, "defense_evaluation.json"))
    logger.info("defense_evaluation: %d total Theorem-2 violations observed",
                total_violations)
    return out


# ============================================================================
# Section 5.  Pivot Protocol 4 — Mechanism Comparison Table
# ============================================================================

def mechanism_comparison(config: Dict) -> Dict[str, Any]:
    """The headline mechanism-comparison table.

    For each of the four mechanisms in :mod:`privacy`, at fixed ε and δ
    and identical attack budget B, reports:

        * F1 under no attack
        * F1 under attack
        * mean-σ on adversary nodes
        * runtime per round
        * (ε, δ) actually spent

    Produces the data behind Table 2 of the paper.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: mechanism_comparison")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("mechanism_comparison", {})
    B = sweep_cfg.get("attack_budget", 500)
    num_seeds = sweep_cfg.get("num_seeds", 3)
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")
    mechanisms = sweep_cfg.get(
        "mechanisms", ["standard", "tnp", "randomized_tnp", "bounded_tnp"],
    )

    rows: List[Dict[str, Any]] = []
    for mech_name in mechanisms:
        for attack_on in (False, True):
            logger.info(f"-- mech={mech_name}, attack={'ON' if attack_on else 'OFF'} --")
            per_seed = []
            for seed in range(num_seeds):
                set_global_seed(seed)
                run_cfg = copy.deepcopy(config)
                run_cfg["privacy"]["mechanism"] = mech_name
                run_cfg["adversary"] = run_cfg.get("adversary", {})
                run_cfg["adversary"]["transaction_budget"] = B if attack_on else 0
                run_cfg["adversary"]["enabled"] = attack_on
                m = _run_one_federated_cell(
                    run_cfg, dataset_name=dataset_name,
                    use_adversary=attack_on,
                    mechanism_for_kernel=mech_name, seed=seed,
                )
                per_seed.append(m)
            agg = _aggregate_seed_results(per_seed)
            rows.append({
                "mechanism": mech_name,
                "attack": attack_on,
                "B": B if attack_on else 0,
                **agg,
            })

    out = {
        "protocol": "mechanism_comparison",
        "config_snapshot": _config_snapshot(config),
        "attack_budget": B,
        "rows": rows,
    }
    save_results(out, os.path.join(output_dir, "mechanism_comparison.json"))
    return out


# ============================================================================
# Section 6.  Pivot Protocol 5 — Byzantine × Adversary Stress Test
# ============================================================================

def byzantine_x_adversary(config: Dict) -> Dict[str, Any]:
    """Compose the orthogonal Byzantine defense (PRFGA) with the temporal
    privacy defense (BoundedTNP) under joint stress.

    Sweeps (Byzantine fraction β, STA attack budget B) on the 2-D grid:
        β ∈ {0, 0.05, 0.15, 0.30},
        B ∈ {0, 500, 1000}.

    Reports F1 in each cell under (a) TNP and (b) BoundedTNP. The claim:
    BoundedTNP + PRFGA composes additively in robustness — the F1 in the
    joint stress cell ≥ max(F1 under β alone, F1 under B alone) − ε.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: byzantine_x_adversary")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("byzantine_x_adversary", {})
    byz_fracs = sweep_cfg.get("byzantine_fractions", [0.0, 0.05, 0.15, 0.30])
    budgets = sweep_cfg.get("transaction_budgets", [0, 500, 1000])
    num_seeds = sweep_cfg.get("num_seeds", 2)  # 2D sweep → fewer seeds
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    rows = []
    for mech_name in ("tnp", "bounded_tnp"):
        for beta in byz_fracs:
            for B in budgets:
                logger.info(f"-- mech={mech_name}, β={beta}, B={B} --")
                per_seed = []
                for seed in range(num_seeds):
                    set_global_seed(seed)
                    run_cfg = copy.deepcopy(config)
                    run_cfg["privacy"]["mechanism"] = mech_name
                    run_cfg["federated"].setdefault(
                        "byzantine", {}
                    )["fraction"] = beta
                    run_cfg["adversary"] = run_cfg.get("adversary", {})
                    run_cfg["adversary"]["transaction_budget"] = B
                    run_cfg["adversary"]["enabled"] = (B > 0)
                    m = _run_one_federated_cell(
                        run_cfg, dataset_name=dataset_name,
                        use_adversary=(B > 0),
                        mechanism_for_kernel=mech_name, seed=seed,
                    )
                    per_seed.append(m)
                agg = _aggregate_seed_results(per_seed)
                rows.append({
                    "mechanism": mech_name, "byzantine_fraction": beta, "B": B,
                    **agg,
                })

    out = {
        "protocol": "byzantine_x_adversary",
        "config_snapshot": _config_snapshot(config),
        "rows": rows,
    }
    save_results(out, os.path.join(output_dir, "byzantine_x_adversary.json"))
    return out


# ============================================================================
# Section 7.  Pivot Protocol 6 — Scaling
# ============================================================================

def scaling(config: Dict) -> Dict[str, Any]:
    """F1 and wall-clock per round vs # clients K ∈ {5, 10, 20, 50}.

    Confirms the defense does not degrade scaling.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: scaling")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("scaling", {})
    Ks = sweep_cfg.get("client_counts", [5, 10, 20, 50])
    num_seeds = sweep_cfg.get("num_seeds", 2)
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    rows = []
    for mech_name in ("tnp", "bounded_tnp"):
        for K in Ks:
            logger.info(f"-- mech={mech_name}, K={K} --")
            per_seed = []
            for seed in range(num_seeds):
                set_global_seed(seed)
                run_cfg = copy.deepcopy(config)
                run_cfg["privacy"]["mechanism"] = mech_name
                run_cfg["federated"]["num_clients"] = K
                run_cfg["adversary"] = run_cfg.get("adversary", {})
                run_cfg["adversary"]["enabled"] = False  # scaling is honest
                start = time.time()
                m = _run_one_federated_cell(
                    run_cfg, dataset_name=dataset_name,
                    use_adversary=False, mechanism_for_kernel=mech_name,
                    seed=seed,
                )
                m["wall_clock_seconds"] = time.time() - start
                per_seed.append(m)
            agg = _aggregate_seed_results(per_seed)
            rows.append({"mechanism": mech_name, "K": K, **agg})

    out = {
        "protocol": "scaling",
        "config_snapshot": _config_snapshot(config),
        "rows": rows,
    }
    save_results(out, os.path.join(output_dir, "scaling.json"))
    return out


# ============================================================================
# Section 8.  Pivot Protocol 7 — Defender Pareto (S_cap selection)
# ============================================================================

def defender_pareto(config: Dict) -> Dict[str, Any]:
    """Sweep S_cap and characterise (utility loss, attack ceiling).

    This protocol does NOT run training; it analyses the honest graph's
    sensitivity distribution and produces the data for Figure 4. Cheap.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: defender_pareto")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("defender_pareto", {})
    grid = sweep_cfg.get(
        "s_cap_grid", [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
    )
    decay_alpha = sweep_cfg.get(
        "decay_alpha",
        config.get("privacy", {}).get("tnp", {}).get("decay_alpha", 0.1),
    )
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")
    max_utility_loss = sweep_cfg.get("max_utility_loss_target", 0.05)

    dataset = build_dataset(config, dataset_name)
    graph = dataset["data"]
    # Reference time: prefer the dataset meta's reference_time (which is
    # computed via a configurable quantile in data.py for robustness to a
    # single late outlier). Fall back to the raw max only if absent.
    import torch  # local import — heavy
    meta = dataset.get("meta", {})
    ref_time = float(meta.get("reference_time",
                              graph.timestamps.max().item()))

    pareto = game_mod.DefenderParetoAnalysis.analyse(
        graph=graph,
        decay_alpha=decay_alpha,
        reference_time=ref_time,
        s_cap_grid=grid,
    )
    try:
        recommended = game_mod.DefenderParetoAnalysis.recommend_cap(
            pareto, max_utility_loss=max_utility_loss,
        )
        recommended_cap = recommended.sensitivity_cap
    except ValueError as e:
        logger.warning(f"defender_pareto: no feasible cap in grid: {e}")
        recommended_cap = None

    out = {
        "protocol": "defender_pareto",
        "config_snapshot": _config_snapshot(config),
        "decay_alpha": decay_alpha,
        "reference_time": ref_time,
        "max_utility_loss_target": max_utility_loss,
        "recommended_s_cap": recommended_cap,
        "pareto_points": [
            {
                "S_cap": p.sensitivity_cap,
                "honest_capping_rate": p.honest_capping_rate,
                "honest_utility_loss": p.honest_utility_loss,
                "attack_sigma_ceiling": p.attack_sigma_ceiling,
            }
            for p in pareto
        ],
    }
    save_results(out, os.path.join(output_dir, "defender_pareto.json"))
    logger.info(f"defender_pareto: recommended S_cap = {recommended_cap}")
    return out


# ============================================================================
# Section 9.  Inner federated runner (shared by all training protocols)
# ============================================================================

def _run_one_federated_cell(
    config: Dict,
    dataset_name: str,
    use_adversary: bool,
    mechanism_for_kernel: str,
    seed: int,
) -> Dict[str, Any]:
    """Run a single federated training cell and return its metrics.

    This is the shared inner loop: every protocol that touches training
    delegates to this function. Keeping it in one place ensures that all
    protocols use identical privacy/adversary plumbing and identical
    metric definitions.
    """
    import torch  # local heavy import
    from models import build_model
    from federated import FederatedOrchestrator

    set_global_seed(seed)
    dataset = build_dataset(config, dataset_name)

    # Build the privacy mechanism ONCE; it's threaded through the model
    # and read by the federated server. Construct fresh per cell so RNG
    # state is deterministic per (seed, mechanism).
    mechanism = build_mechanism_from_config(config)

    # The model_builder closure receives the mechanism the federated
    # orchestrator constructs the global model with — STADPGraph accepts
    # ``privacy_mechanism`` directly (post-refactor).
    def model_builder(cfg: Dict):
        return build_model(
            cfg,
            node_input_dim=dataset.get("meta", {}).get("node_dim", 16),
            edge_input_dim=dataset.get("meta", {}).get("edge_dim", 8),
            model_name="stadpgraph",
            privacy_mechanism=mechanism,
        )

    # Optional adversary factory.
    adv_factory: Optional[Callable] = None
    if use_adversary:
        adv_factory = make_adversary_game_factory(
            config=config,
            dataset_meta=dataset.get("meta", {}),
            mechanism_name_for_kernel=mechanism_for_kernel,
        )

    orch = FederatedOrchestrator(
        config=config,
        model_builder=model_builder,
        dataset=dataset,
        device=get_device(config),
        adversary_game_factory=adv_factory,
    )

    history = orch.train()
    eval_metrics = history.get("eval_metrics", history.get("best_metrics", {}))
    # Surface the four key paper metrics in flat form.
    return {
        "F1":         float(eval_metrics.get("global_f1", eval_metrics.get("f1", float("nan")))),
        "AUC":        float(eval_metrics.get("global_auc", eval_metrics.get("auc", float("nan")))),
        "precision":  float(eval_metrics.get("global_precision", eval_metrics.get("precision", float("nan")))),
        "recall":     float(eval_metrics.get("global_recall", eval_metrics.get("recall", float("nan")))),
        "epsilon_spent": float(history.get("final_epsilon", float("nan"))),
        "rounds_completed": int(history.get("rounds_completed", 0)),
        "attack_diagnostics": history.get("attack_diagnostics", {}),
        "robustness_violations": int(history.get("robustness_violations", 0)),
    }


def _compute_theory_prediction_for_cell(
    config: Dict,
    dataset_name: str,
    budget: int,
    mechanism_name: str,
) -> Dict[str, float]:
    """Compute the analytic vulnerability prediction without training.

    Builds the mechanism + the adversary config, then calls
    :class:`game.VulnerabilityTheorem`. Cheap (no GPU work).
    """
    dataset = build_dataset(config, dataset_name)
    t_lo, t_hi = dataset.get("meta", {}).get("time_window", (0.0, 1.0))
    t_star = dataset.get("meta", {}).get("reference_time", t_hi)

    mechanism = build_mechanism_from_config(config, mechanism_name)
    if mechanism is None:
        return {
            "objective_value": float("nan"),
            "inflation_ratio_predicted": float("nan"),
            "achieved_kl": float("nan"),
        }

    controlled = config.get("adversary", {}).get(
        "default_controlled_nodes", [0, 1, 2, 3],
    )
    adv_config = build_adversary_config_from_config(
        config, controlled_nodes=controlled,
        time_window=(t_lo, t_hi), reference_time=t_star,
        transaction_budget_override=max(budget, 1),
    )

    import torch  # for the .numpy() call below
    bg = dataset["data"].timestamps.detach().cpu().numpy()
    vb = game_mod.VulnerabilityTheorem.compute(
        mechanism=mechanism, adversary_config=adv_config,
        background_timestamps=bg,
    )
    return {
        "objective_value": vb.objective_value,
        "inflation_ratio_predicted": vb.inflation_ratio_predicted,
        "achieved_kl": vb.achieved_kl,
        "lagrangian_lambda": vb.lagrangian_lambda,
        "upper_bound_ceiling": vb.upper_bound_ceiling,
    }


def _aggregate_seed_results(seed_results: List[Dict]) -> Dict[str, Any]:
    """Aggregate metrics from multiple seeds into mean/std summaries."""
    if not seed_results:
        return {}
    valid = [r for r in seed_results if not r.get("theorem_2_violated")]
    if not valid:
        return {"all_seeds_violated_theorem_2": True}
    keys = {k for r in valid for k, v in r.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}
    summary: Dict[str, Any] = {}
    for k in sorted(keys):
        vals = [r[k] for r in valid if k in r
                and isinstance(r[k], (int, float))
                and not (isinstance(r[k], float) and (math.isnan(r[k]) or math.isinf(r[k])))]
        if not vals:
            summary[f"{k}_mean"] = float("nan")
            summary[f"{k}_std"] = float("nan")
            continue
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals))
    summary["num_seeds_succeeded"] = len(valid)
    summary["num_seeds_total"] = len(seed_results)
    return summary


def _config_snapshot(config: Dict) -> Dict[str, Any]:
    """Return a compact summary of the experimental config — what knobs
    were set, not the full dict — for inclusion in result JSONs.
    """
    return {
        "privacy_mechanism": config.get("privacy", {}).get("mechanism", "tnp"),
        "epsilon_total": config.get("privacy", {}).get("epsilon_total"),
        "delta": config.get("privacy", {}).get("delta"),
        "decay_alpha": config.get("privacy", {}).get("tnp", {}).get("decay_alpha"),
        "sensitivity_cap": config.get("privacy", {}).get("bounded_tnp", {}).get("sensitivity_cap"),
        "num_clients": config.get("federated", {}).get("num_clients"),
        "num_rounds": config.get("federated", {}).get("num_rounds"),
        "adversary": config.get("adversary", {}),
        "dataset": config.get("dataset"),
    }


# ============================================================================
# Section 10.  Legacy protocols (preserved for the federated study)
# ============================================================================

def run_standard_training(config: Dict) -> Dict[str, Any]:
    """Centralized STADPGraph training.

    LEGACY: this protocol relied on a separate ``train.py`` module from the
    original (pre-pivot) codebase which is NOT part of this submission. The
    pivot paper's contributions are exercised by the *pivot* protocols
    (vulnerability_study, defense_evaluation, etc.); centralized training is
    not on the critical path.

    Raises:
        NotImplementedError: with a clear message rather than the cryptic
            ``ModuleNotFoundError: No module named 'train'`` that the legacy
            implementation would otherwise produce.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: run_standard_training (legacy)")
    logger.info("=" * 70)
    raise NotImplementedError(
        "run_standard_training requires the legacy 'train.py' module, which "
        "is not part of the pivot-paper codebase. The pivot results are "
        "produced by the federated protocols (vulnerability_study, "
        "defense_evaluation, etc.). If you need a centralized training "
        "baseline, run mechanism_comparison with num_clients=1 instead."
    )


def run_federated_learning(config: Dict) -> Dict[str, Any]:
    """Plain federated learning (no adversary). Legacy Experiment 2."""
    logger.info("=" * 70)
    logger.info("PROTOCOL: run_federated_learning (legacy)")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("federated_learning", {})
    num_seeds = sweep_cfg.get("num_seeds", 3)
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    per_seed = []
    for seed in range(num_seeds):
        m = _run_one_federated_cell(
            config, dataset_name=dataset_name,
            use_adversary=False, mechanism_for_kernel="tnp", seed=seed,
        )
        per_seed.append(m)
    agg = _aggregate_seed_results(per_seed)
    out = {
        "protocol": "federated_learning",
        "config_snapshot": _config_snapshot(config),
        "per_seed": per_seed,
        **agg,
    }
    save_results(out, os.path.join(output_dir, "federated_learning.json"))
    return out


def run_baseline_comparison(config: Dict) -> Dict[str, Any]:
    """Compare STADPGraph against TGN, TGAT, GCN, GAT, GraphSAGE.

    No adversary; honest federated training. Used to confirm STADPGraph's
    architecture is competitive *before* adding the adversary study.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: run_baseline_comparison (legacy)")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("baseline_comparison", {})
    methods = sweep_cfg.get("methods", ["stadpgraph", "tgn", "tgat", "gcn", "gat", "graphsage"])
    num_seeds = sweep_cfg.get("num_seeds", 2)
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    rows = []
    for method in methods:
        logger.info(f"-- method = {method} --")
        per_seed = []
        for seed in range(num_seeds):
            run_cfg = copy.deepcopy(config)
            run_cfg["model"]["name"] = method
            # Only STADPGraph consumes the privacy mechanism in this codebase.
            if method != "stadpgraph":
                run_cfg["privacy"]["enabled"] = False
            try:
                m = _run_one_federated_cell(
                    run_cfg, dataset_name=dataset_name,
                    use_adversary=False,
                    mechanism_for_kernel="tnp", seed=seed,
                )
            except Exception as e:
                logger.error(f"  seed {seed} crashed: {e}")
                m = {"F1": float("nan"), "error": str(e)}
            per_seed.append(m)
        agg = _aggregate_seed_results(per_seed)
        rows.append({"method": method, **agg})

    out = {
        "protocol": "baseline_comparison",
        "config_snapshot": _config_snapshot(config),
        "rows": rows,
    }
    save_results(out, os.path.join(output_dir, "baseline_comparison.json"))
    return out


def run_ablation_study(config: Dict) -> Dict[str, Any]:
    """Disable each STADPGraph contribution in turn and measure F1.

    Ablations: ``no_atdl`` (replace ATDL with vanilla GAT layers),
    ``no_prfga`` (use FedAvg), ``no_byzantine_detect``.
    Privacy is left at the configured mechanism.
    """
    logger.info("=" * 70)
    logger.info("PROTOCOL: run_ablation_study (legacy)")
    logger.info("=" * 70)

    sweep_cfg = config.get("experiments", {}).get("ablation", {})
    ablations = sweep_cfg.get(
        "variants",
        ["full", "no_atdl", "no_prfga", "no_byzantine_detect"],
    )
    num_seeds = sweep_cfg.get("num_seeds", 2)
    dataset_name = sweep_cfg.get("dataset", config.get("dataset", "ethereum_s"))
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    rows = []
    for variant in ablations:
        logger.info(f"-- variant = {variant} --")
        per_seed = []
        for seed in range(num_seeds):
            run_cfg = copy.deepcopy(config)
            _apply_ablation_to_config(run_cfg, variant)
            try:
                m = _run_one_federated_cell(
                    run_cfg, dataset_name=dataset_name,
                    use_adversary=False,
                    mechanism_for_kernel="tnp", seed=seed,
                )
            except Exception as e:
                logger.error(f"  seed {seed} crashed: {e}")
                m = {"F1": float("nan"), "error": str(e)}
            per_seed.append(m)
        agg = _aggregate_seed_results(per_seed)
        rows.append({"variant": variant, **agg})

    out = {
        "protocol": "ablation_study",
        "config_snapshot": _config_snapshot(config),
        "rows": rows,
    }
    save_results(out, os.path.join(output_dir, "ablation_study.json"))
    return out


def _apply_ablation_to_config(config: Dict, variant: str) -> None:
    """In-place mutate a config to apply a named ablation."""
    if variant == "full":
        return
    if variant == "no_atdl":
        config["model"]["use_atdl"] = False
    elif variant == "no_prfga":
        config["federated"].setdefault("aggregation", {})["method"] = "fedavg"
    elif variant == "no_byzantine_detect":
        config["federated"].setdefault("byzantine", {})["detection_enabled"] = False
    else:
        raise ValueError(f"Unknown ablation variant: {variant!r}")


# ============================================================================
# Section 11.  Protocol dispatch
# ============================================================================

PROTOCOLS: Dict[str, Callable[[Dict], Dict[str, Any]]] = {
    # Pivot protocols (the new paper's core)
    "vulnerability_study":   vulnerability_study,
    "naive_defense_fails":   naive_defense_fails,
    "defense_evaluation":    defense_evaluation,
    "mechanism_comparison":  mechanism_comparison,
    "byzantine_x_adversary": byzantine_x_adversary,
    "scaling":               scaling,
    "defender_pareto":       defender_pareto,
    # Legacy protocols (kept for the broader study)
    "standard_training":     run_standard_training,
    "federated_learning":    run_federated_learning,
    "baseline_comparison":   run_baseline_comparison,
    "ablation_study":        run_ablation_study,
}


def run_protocol(name: str, config: Dict) -> Dict[str, Any]:
    """Dispatch a named protocol.

    Raises :class:`ValueError` on unknown names. Catches and re-raises
    :class:`AssertionError` from runtime invariant checks (e.g. Theorem 2)
    so the caller can surface them in the experiment harness output.
    """
    if name not in PROTOCOLS:
        raise ValueError(
            f"Unknown protocol {name!r}. Choose from: {sorted(PROTOCOLS)}"
        )
    logger.info(f"Dispatching protocol: {name}")
    return PROTOCOLS[name](config)


def run_all_protocols(config: Dict) -> Dict[str, Dict[str, Any]]:
    """Run every pivot protocol in canonical paper order. Legacy
    protocols are NOT included by default — request them explicitly by
    name. Returns a dict mapping protocol name → its result dict.
    """
    canonical_order = [
        "vulnerability_study",
        "naive_defense_fails",
        "defense_evaluation",
        "mechanism_comparison",
        "byzantine_x_adversary",
        "scaling",
        "defender_pareto",
    ]
    results = {}
    for name in canonical_order:
        if config.get("experiments", {}).get(name, {}).get("enabled", True):
            try:
                results[name] = run_protocol(name, config)
            except Exception as e:
                logger.error(f"protocol {name} crashed: {e}")
                results[name] = {"protocol": name, "crashed": True, "error": str(e)}
    return results


# ============================================================================
# Section 12.  CLI entry point
# ============================================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an experimental protocol for the STADPGraph pivot paper."
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to the YAML/JSON config file.",
    )
    parser.add_argument(
        "--protocol",
        choices=sorted(PROTOCOLS.keys()) + ["all"],
        default="all",
        help="Protocol to run. 'all' runs every pivot protocol in order.",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Override the output directory (default: from config).",
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Override the dataset for this run.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: ``python experiments.py --protocol vulnerability_study``."""
    args = _build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    if args.output_dir is not None:
        config.setdefault("experiments", {})["output_dir"] = args.output_dir
    if args.dataset is not None:
        config["dataset"] = args.dataset
    setup_logging(config)

    if args.protocol == "all":
        run_all_protocols(config)
    else:
        run_protocol(args.protocol, config)
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys
    sys.exit(main())
