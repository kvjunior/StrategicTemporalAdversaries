#!/usr/bin/env python3
"""
================================================================================
main.py — Top-level CLI entry point for the STADPGraph pivot paper codebase
================================================================================

A reviewer or new collaborator's first interaction with this codebase
should be exactly one command:

    python main.py --help

That prints the full menu of protocols and analysis subcommands. The
file itself is intentionally small — every action it can take is
delegated to either ``experiments.py`` (to run an experimental protocol)
or ``analysis.py`` (to regenerate figures and tables from existing JSONs).

Common invocations
------------------
Quick pipeline check (no GPU, finishes in seconds):

    python main.py --config config.yaml --protocol defender_pareto

Single protocol run with logging to a file:

    python main.py --config config.yaml \\
        --protocol vulnerability_study \\
        --log-file results/logs/vulnerability.log

All pivot protocols in canonical paper order:

    python main.py --config config.yaml --protocol all

Regenerate every paper figure and table from saved JSON results:

    python main.py --analyze --results-dir results/ --output-dir paper/figs/

Author: Anonymous (triple-blind review)
================================================================================
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import List, Optional, Sequence


# ============================================================================
# Section 1.  Logging setup
# ============================================================================

def _setup_logging(level: str, log_file: Optional[str]) -> None:
    """Configure root logging. If ``log_file`` is set, all logs go BOTH to
    stderr and to the file — useful when running long-running protocols
    overnight and you want the same record on disk and in the terminal.

    Note on the experiments.setup_logging interaction: that function also
    calls logging.basicConfig(force=True), which would overwrite the handlers
    installed here (silently dropping --log-file). To prevent that, we
    install our handlers on the root logger directly AND attach the file
    handler as a separate, persistent reference that we re-add if a later
    basicConfig call ever clears the handlers (see _reinstall_file_handler).
    """
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a")
        handlers.append(file_handler)
        # Stash so we can re-install if a downstream basicConfig wipes it.
        _setup_logging._file_handler = file_handler          # type: ignore[attr-defined]
        _setup_logging._file_handler_format = (              # type: ignore[attr-defined]
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        )
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,                          # override any earlier basicConfig
    )


def _reinstall_file_handler() -> None:
    """Re-attach the file handler if a downstream basicConfig(force=True)
    has removed it. Called right after experiments.setup_logging().
    """
    fh = getattr(_setup_logging, "_file_handler", None)
    if fh is None:
        return
    root = logging.getLogger()
    if fh not in root.handlers:
        fh.setFormatter(logging.Formatter(
            getattr(_setup_logging, "_file_handler_format", None)
        ))
        root.addHandler(fh)


# ============================================================================
# Section 2.  Pre-flight checks (catch silly errors before training starts)
# ============================================================================

def _preflight(config_path: str) -> None:
    """Verify the config file exists and is well-formed YAML before any
    expensive imports happen. Raises with a clear message if not.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path!r}. "
            f"Pass --config <path> to point at it."
        )
    try:
        import yaml
    except ImportError as e:
        raise ImportError(
            "PyYAML is required to read the config. Install with "
            "`pip install pyyaml`."
        ) from e
    with open(config_path) as f:
        try:
            yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(
                f"Malformed YAML in {config_path}: {e}"
            ) from e


def _summarize_environment(logger: logging.Logger) -> None:
    """Log Python / hardware information at startup. Helps a reviewer
    confirm their environment matches the paper's reproducibility notes.
    """
    import platform
    logger.info(f"Python: {platform.python_version()} ({platform.platform()})")
    try:
        import torch
        logger.info(f"PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            n_gpu = torch.cuda.device_count()
            if n_gpu == 0:
                # cuda.is_available() yet 0 devices: rare but possible
                # (driver issue). Be explicit rather than misleading.
                logger.info("CUDA: reports available but no devices detected")
            else:
                names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
                logger.info(f"CUDA: yes, {n_gpu} GPU(s): {names}")
        else:
            logger.info("CUDA: not available (running on CPU)")
    except ImportError:
        logger.info("PyTorch: not installed (analysis-only mode)")


# ============================================================================
# Section 3.  Argument parser
# ============================================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser. We use a flat (not subcommand-based)
    layout because there are only two top-level modes (run / analyze) and
    a single `--protocol` flag is friendlier to copy-paste than a nested
    subparser. The two modes are mutually exclusive.
    """
    p = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Top-level entry point for the STADPGraph pivot paper "
            "(strategic temporal adversary + bounded-TNP defense)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Common invocations:\n"
            "  python main.py --protocol defender_pareto                "
            "(no-GPU pipeline check)\n"
            "  python main.py --protocol vulnerability_study             "
            "(the headline figure)\n"
            "  python main.py --protocol all                             "
            "(every pivot protocol)\n"
            "  python main.py --analyze                                  "
            "(regenerate figures & tables)\n"
        ),
    )

    # Mutually exclusive: run a protocol OR regenerate analysis artifacts.
    mode = p.add_mutually_exclusive_group(required=False)
    mode.add_argument(
        "--protocol",
        default=None,
        help=(
            "Run one experimental protocol (or 'all' for the full pivot "
            "suite). Run with --help-protocols to see the catalogue."
        ),
    )
    mode.add_argument(
        "--analyze", action="store_true",
        help="Regenerate every figure and table from saved result JSONs.",
    )

    # Common options.
    p.add_argument(
        "--config", default="config.yaml",
        help="Path to the master config file. (default: config.yaml)",
    )
    p.add_argument(
        "--results-dir", default=None,
        help=(
            "Override experiments.output_dir from the config. "
            "Used as the input dir in --analyze mode."
        ),
    )
    p.add_argument(
        "--output-dir", default="paper/artifacts",
        help="Where --analyze writes figures and tables (default: paper/artifacts).",
    )
    p.add_argument(
        "--dataset", default=None,
        help="Override the dataset selected by the config.",
    )
    p.add_argument(
        "--log-level", default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )
    p.add_argument(
        "--log-file", default=None,
        help="Optional path to also write logs to a file (in addition to stderr).",
    )

    # Discovery helpers.
    p.add_argument(
        "--help-protocols", action="store_true",
        help="Print the protocol catalogue with one-line descriptions and exit.",
    )
    return p


# ============================================================================
# Section 4.  Protocol catalogue (human-readable description per protocol)
# ============================================================================

PROTOCOL_DESCRIPTIONS = {
    # Pivot protocols (paper's core).
    "vulnerability_study":
        "Headline F1-collapse figure; sweeps adversary budget B against TNP.",
    "naive_defense_fails":
        "Empirical confirmation of Prop. 1 — randomizing α makes things worse.",
    "defense_evaluation":
        "Main positive result; BoundedTNP holds F1 under any B. Theorem 2 runtime check.",
    "mechanism_comparison":
        "Headline table; F1/AUC across 4 mechanisms × {attack on, attack off}.",
    "byzantine_x_adversary":
        "Joint stress test: Byzantine fraction β × adversary budget B grid.",
    "scaling":
        "F1 and wall-clock vs # federated clients K (does the defense scale?).",
    "defender_pareto":
        "Pure-analysis: (utility loss, attack ceiling) trade-off for S_cap. NO GPU.",
    # Legacy protocols.
    "standard_training":
        "[legacy] Centralized STADPGraph training; requires train.py from legacy codebase.",
    "federated_learning":
        "[legacy] PRFGA federated training; no adversary.",
    "baseline_comparison":
        "[legacy] STADPGraph vs TGN, TGAT, GCN, GAT, GraphSAGE.",
    "ablation_study":
        "[legacy] Disable each architecture contribution in turn.",
    # Pseudo-protocol.
    "all":
        "Run every PIVOT protocol in canonical paper order.",
}


def _print_protocol_catalogue() -> None:
    """Print every protocol with a one-line description.

    Single source of truth is the PROTOCOL_DESCRIPTIONS dict above. If a
    new protocol is added to experiments.PROTOCOLS, also add it here.
    Inconsistencies are surfaced as a stderr warning rather than silently
    skipped.
    """
    header = "Available protocols (use --protocol <name>):"
    print(header)
    print("-" * len(header))
    pivot = [
        "vulnerability_study", "naive_defense_fails", "defense_evaluation",
        "mechanism_comparison", "byzantine_x_adversary", "scaling",
        "defender_pareto",
    ]
    legacy = [
        "standard_training", "federated_learning",
        "baseline_comparison", "ablation_study",
    ]
    listed = set(pivot + legacy + ["all"])
    # Best-effort cross-check against experiments.PROTOCOLS (silently
    # tolerate ImportError so this helper works without torch).
    try:
        import experiments
        actual = set(experiments.PROTOCOLS.keys()) | {"all"}
        missing_here = actual - listed
        if missing_here:
            print(
                f"  (warning: catalogue is missing {sorted(missing_here)} — "
                f"please add a description in main.py)",
                file=sys.stderr,
            )
    except ImportError:
        pass

    for name in pivot + legacy + ["all"]:
        desc = PROTOCOL_DESCRIPTIONS.get(name, "(no description)")
        print(f"  {name:<24s}  {desc}")


# ============================================================================
# Section 5.  Dispatch
# ============================================================================

def _run_protocol(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Load config, dispatch to experiments.py, write top-line summary."""
    # Import only here so a typo in --analyze mode doesn't pay the
    # cost of importing torch + pyg.
    try:
        import experiments
    except ImportError as e:
        logger.error(
            f"Failed to import experiments module: {e}. "
            f"This usually means PyTorch or PyTorch-Geometric is not "
            f"installed. Install them per the README, or use --analyze "
            f"to regenerate figures from existing result JSONs without "
            f"any GPU dependencies."
        )
        return 2

    config = experiments.load_config(args.config)
    if args.dataset is not None:
        config["dataset"] = args.dataset
    if args.results_dir is not None:
        config.setdefault("experiments", {})["output_dir"] = args.results_dir

    # Validate the protocol name BEFORE the experiments harness sets up
    # its own logging — so the error message is short and clear.
    if args.protocol != "all" and args.protocol not in experiments.PROTOCOLS:
        logger.error(
            f"Unknown protocol {args.protocol!r}. "
            f"Run with --help-protocols to see the catalogue."
        )
        return 2

    # experiments.setup_logging calls logging.basicConfig(force=True), which
    # would silently DROP the --log-file handler installed in _setup_logging.
    # We call it (so the experiments harness's level/format preference is
    # respected) and then re-attach the file handler.
    experiments.setup_logging(config)
    _reinstall_file_handler()

    start = time.time()
    if args.protocol == "all":
        results = experiments.run_all_protocols(config)
        n = len([k for k, v in results.items()
                 if not (isinstance(v, dict) and v.get("crashed"))])
        crashed = [k for k, v in results.items()
                   if isinstance(v, dict) and v.get("crashed")]
        logger.info(
            f"Completed {n} protocol(s) in {time.time() - start:.1f}s. "
            f"Crashed: {crashed if crashed else 'none'}."
        )
        # Non-zero exit code if any protocol crashed, so shell scripts /
        # CI can detect failure.
        return 1 if crashed else 0
    else:
        experiments.run_protocol(args.protocol, config)
        logger.info(
            f"Completed protocol {args.protocol!r} in {time.time() - start:.1f}s."
        )
    return 0


def _run_analysis(args: argparse.Namespace, logger: logging.Logger) -> int:
    """Regenerate every figure and table from existing result JSONs."""
    try:
        import analysis
    except ImportError as e:
        logger.error(
            f"Failed to import analysis module: {e}. "
            f"Install matplotlib (`pip install matplotlib`) to regenerate "
            f"figures."
        )
        return 2

    # Resolve the results directory: explicit --results-dir wins, else
    # read from the config's experiments.output_dir.
    if args.results_dir:
        results_dir = args.results_dir
    else:
        try:
            import experiments
            cfg = experiments.load_config(args.config)
            results_dir = cfg.get("experiments", {}).get("output_dir", "results")
        except ImportError:
            # If experiments.py can't import (e.g. no torch), the config
            # is still YAML and we can fall back to reading it directly.
            import yaml
            with open(args.config) as f:
                cfg = yaml.safe_load(f)
            results_dir = cfg.get("experiments", {}).get("output_dir", "results")

    if not os.path.isdir(results_dir):
        logger.error(f"Results directory not found: {results_dir!r}")
        return 2
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(
        f"Regenerating figures and tables: "
        f"{results_dir!r} → {args.output_dir!r}"
    )
    paths = analysis.generate_all(results_dir, args.output_dir)
    n_ok = sum(1 for v in paths.values() if v is not None)
    n_total = len(paths)
    logger.info(f"Produced {n_ok}/{n_total} artifacts.")
    return 0 if n_ok == n_total else 1


# ============================================================================
# Section 6.  Entry point
# ============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    # Catalogue printer is a pure introspection mode; no logging needed.
    if args.help_protocols:
        _print_protocol_catalogue()
        return 0

    # Either --protocol or --analyze must be specified.
    if not args.protocol and not args.analyze:
        parser.print_help()
        print(
            "\nError: specify --protocol <name> to run an experiment, or "
            "--analyze to regenerate figures.",
            file=sys.stderr,
        )
        return 2

    _setup_logging(args.log_level, args.log_file)
    logger = logging.getLogger("main")
    logger.info("=" * 70)
    logger.info("STADPGraph Pivot Paper — main entry point")
    logger.info("=" * 70)

    try:
        _preflight(args.config)
    except (FileNotFoundError, ValueError, ImportError) as e:
        logger.error(f"Pre-flight failed: {e}")
        return 2

    _summarize_environment(logger)

    if args.analyze:
        return _run_analysis(args, logger)
    return _run_protocol(args, logger)


if __name__ == "__main__":
    sys.exit(main())
