"""Proteus manuscript analysis: command-line entry point.

    python analysis/run_full_analysis.py --group all
    python analysis/run_full_analysis.py --group Validation_Patient --results_dir <dir>

``all`` runs every group in order. A missing input is reported loudly, the
outputs that need it are skipped, and the run continues; every missing input
is listed again at the end. Run ``--help`` for the groups and options.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

# Make the repository importable when this file is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.audit import audit_inputs, run_audit  # noqa: E402
from analysis.benchmarking import run_benchmarking, run_benchmarking_panft  # noqa: E402
from analysis.common import (  # noqa: E402
    DEFAULT_MONTE_CARLO_DRAWS,
    MISSING_INPUTS,
    SUBSTITUTED_INPUTS,
    preflight_minimum_tfx_filters,
    print_input_filter_banner,
    results_root,
    run_section,
    run_settings,
    set_results_root,
    warn_missing_input,
)
from analysis.estimands import (  # noqa: E402
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    DEFAULT_AOR_BOUND,
    aor_bound,
    available_workers,
    set_aor_bound,
)
from analysis.discovery import run_patient_discovery  # noqa: E402
from analysis.validation import run_calibration, run_examples, run_validation_patient, run_validation_pdx  # noqa: E402

__all__ = ['DEFAULT_ALL_GROUPS', 'GROUPS', 'main']


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_audit_group(args: argparse.Namespace) -> None:
    """Audit: cohort routing, independence checks, condition grid and input schema; stops the run on any leak."""
    print("\n" + "=" * 70)
    print("  ANALYSIS GROUP: Audit")
    print("=" * 70)
    run_section("Audit", run_audit, audit_inputs, run_settings(args))


GROUPS = {
    "Audit": run_audit_group,
    "Examples": run_examples,
    "Benchmarking_Synthetic": run_benchmarking,
    "Benchmarking_Patient": run_benchmarking_panft,
    "Calibration": run_calibration,
    "Validation_PDX": run_validation_pdx,
    "Validation_Patient": run_validation_patient,
    "Discovery_Patient": run_patient_discovery,
}

DEFAULT_ALL_GROUPS = list(GROUPS.keys())


def main() -> None:
    group_choices = list(GROUPS.keys())
    parser = argparse.ArgumentParser(
        description="Proteus analysis framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--group", type=str, required=True,
        choices=group_choices + ["all"],
        help=(
            "Analysis group to run. Available groups: "
            + ", ".join(group_choices + ["all"])
            + ". 'all' runs every group in this order."
        ),
    )
    parser.add_argument(
        "--results_dir", type=str, default=None,
        help="Output root (default: analysis/results). Use a separate directory to compare two versions of the pipeline.",
    )
    parser.add_argument(
        "--bootstrap_draws", type=int, default=BOOTSTRAP_DRAWS,
        help=f"Patient-cluster bootstrap draws behind every reported 95%% interval (default: {BOOTSTRAP_DRAWS}).",
    )
    parser.add_argument(
        "--bootstrap_seed", type=int, default=BOOTSTRAP_SEED,
        help=f"Seed of the patient-cluster bootstrap (default: {BOOTSTRAP_SEED}).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Rerun groups and sub-analyses whose outputs already exist.",
    )
    parser.add_argument(
        "--minimum_tfx", type=float, default=0.05,
        help=(
            "Drop patient samples with TFx below this threshold at load time (default: 0.05). CRPC-Pluvicto cycle 1, "
            "the CRPC-RA / Pluvicto pairs, CUP and the admixtures are not filtered."
        ),
    )
    parser.add_argument(
        "--aor_threshold", type=float, default=DEFAULT_AOR_BOUND,
        help=(
            f"Absolute activity-odds-ratio bound of every uncertainty-gated call (default: {DEFAULT_AOR_BOUND:g}): "
            "AOR above +bound is called active, below -bound inactive, and |AOR| <= bound abstains. The sign of the "
            "value is ignored, so 3 means +/-3. Give a separate --results_dir to keep runs at different bounds apart."
        ),
    )
    parser.add_argument(
        "--dim_ambiguous", action="store_true",
        help=(
            "Render and exclude single-gene samples inside the AOR ambiguity band as hollow markers "
            "(the --aor_threshold band). In Discovery_Patient this also "
            "drops genes that are AOR-ambiguous in a majority of samples from the prediction table "
            "before all downstream analyses (limma, ssGSEA, PAM50, survival/clinical)."
        ),
    )
    parser.add_argument(
        "--scatter_ci", action="store_true",
        help="Pass interval surfaces into scatter analyses; single-gene/IHC plots still do not render per-point CI error bars.",
    )
    parser.add_argument(
        "--n_workers", type=int, default=None,
        help="Worker processes to use (default: the CPUs granted to this job).",
    )
    parser.add_argument(
        "--montecarlo_draws", type=int, default=DEFAULT_MONTE_CARLO_DRAWS,
        help=f"Monte Carlo expression draws for 90%% score intervals (default: {DEFAULT_MONTE_CARLO_DRAWS}).",
    )

    args = parser.parse_args()

    set_results_root(results_root() if args.results_dir is None else Path(args.results_dir).expanduser().resolve())
    print(f"Results root: {results_root()}")

    # CPUs granted by the scheduler, which can be fewer than the node has.
    available_cpus = available_workers()
    if args.minimum_tfx < 0.0 or args.minimum_tfx > 1.0:
        parser.error("--minimum_tfx must be between 0.0 and 1.0")
    if args.montecarlo_draws < 1:
        parser.error("--montecarlo_draws must be >= 1")
    if args.bootstrap_draws < 1:
        parser.error("--bootstrap_draws must be >= 1")
    if not math.isfinite(args.aor_threshold):
        parser.error("--aor_threshold must be a finite number")
    set_aor_bound(args.aor_threshold)
    args.aor_threshold = aor_bound()
    print(f"AOR bound: calls abstain where |AOR| <= {aor_bound():g}")
    if args.n_workers is not None and args.n_workers < 1:
        parser.error("--n_workers must be >= 1")
    requested_workers = args.n_workers
    resolved_workers = available_cpus if requested_workers is None else min(requested_workers, available_cpus)
    args.n_workers = resolved_workers
    if requested_workers is None:
        print(f"Available CPUs: {available_cpus}  |  Using all workers")
    elif requested_workers > available_cpus:
        print(
            f"Available CPUs: {available_cpus}  |  Requested {requested_workers}, using {resolved_workers} workers"
        )
    else:
        print(f"Available CPUs: {available_cpus}  |  Using {resolved_workers} workers")

    selected_groups = DEFAULT_ALL_GROUPS if args.group == "all" else [args.group]
    print_input_filter_banner(args.minimum_tfx)
    preflight_minimum_tfx_filters(selected_groups, args.minimum_tfx)

    t_start = time.time()

    for name in selected_groups:
        group_start = time.time()
        try:
            GROUPS[name](args)
        except FileNotFoundError as error:
            # A group that cannot continue without an absent input is abandoned; the remaining groups still run.
            warn_missing_input(f"{name} stopped early ({error})", Path(error.filename) if error.filename else results_root() / name)
        print(f"\n  {name}: {time.time() - group_start:.1f}s")

    elapsed = time.time() - t_start
    print(f"\nTotal elapsed: {elapsed:.1f}s")
    if MISSING_INPUTS:
        needed_by: dict = {}
        for description, path in MISSING_INPUTS:
            needed_by.setdefault(path, []).append(description)
        banner = "!" * 78
        print(f"\n{banner}\n  {len(needed_by)} MISSING INPUT(S): the outputs that need them were skipped")
        for path, descriptions in needed_by.items():
            print(f"    {path}")
            for description in dict.fromkeys(descriptions):
                print(f"        needed by: {description}")
        print(banner)
    if SUBSTITUTED_INPUTS:
        banner = "!" * 78
        print(f"\n{banner}\n  STAND-IN INPUT(S): these outputs were drawn from a stand-in and are not final")
        for description, missing, stand_in in dict.fromkeys(SUBSTITUTED_INPUTS):
            print(f"    {description}\n        missing: {missing}\n        used:    {stand_in}")
        print(banner)


if __name__ == "__main__":
    main()
