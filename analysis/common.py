"""Shared plumbing of the analysis groups: output locations, missing-input reporting, sample and gene filters,
prediction bundles, the TDS cross-validation loader and run manifests.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    set_table_cache_dir,
    get_gene_list,
    cohort_summary_table,
    ensure_dir,
    load_cv_predictions_proteus_full_from_paths,
    load_holdout_predictions_proteus_full,
    load_subtypes,
    load_truth,
    mdn_activity_odds_ratio_wide,
    mdn_on_probability_wide,
    mdn_quantile_interval_wide,
    PROJECT_ROOT,
    strip_cohort_prefix,
)
from analysis.estimands import aor_bound
from analysis.pipeline_config import (
    DISCOVERY_COHORTS as CONFIG_DISCOVERY_COHORTS,
    SECTION_OUTPUT_DIRS,
    TDS_CV_FOLD_TUMOR_PREDICTION_PATHS,
    VALIDATION_PATIENT_CV_COHORTS,
    VALIDATION_PATIENT_HOLDOUT_COHORTS,
    VALIDATION_PDX_COHORTS,
    VALIDATION_PDX_HOLDOUT_PATHS,
)
from analysis.plot_utils import forest_plot

__all__ = [
    'ACTIVE_CALL_TARGET_PPV',
    'CROSSCOHORT_DRAW_ORDER',
    'CROSSCOHORT_DRAW_PRIORITY',
    'DEFAULT_GOI_PC',
    'DEFAULT_GOI_SCLC',
    'DOWNSTREAM_ACTIVE_DIM_THRESHOLD',
    'INACTIVE_CALL_TARGET_NPV',
    'MDN_PARAM_KEYS',
    'MISSING_INPUTS',
    'SUBSTITUTED_INPUTS',
    'warn_substituted_input',
    'warn_missing_input',
    'ANALYSIS_VERSION',
    'CALL_GENE_SETS',
    'RunSettings',
    'run_settings',
    'run_section',
    'input_fingerprint',
    'write_table',
    'split_statistic',
    'call_gene_sets',
    'TDS_CV_COHORT_CONFIG',
    'VALIDATION_GOI_BLCA',
    'VALIDATION_GOI_CRPC',
    'VALIDATION_GOI_SCLC',
    'ambiguous_sample_mask_for_gene',
    'analysis_safe_name',
    'apply_prefix_map',
    'attach_median_point_summary',
    'build_prefix_map',
    'build_tds_truth',
    'compute_score_roc_curve',
    'concatenate_prediction_bundles_by_columns',
    'crosscohort_priority',
    'crpc_ra_display_subtypes',
    'dedupe_names_preserve_order',
    'file_manifest_entry',
    'filter_prediction_bundle_to_genes',
    'filter_prediction_bundle_to_samples',
    'filter_wide_to_samples',
    'gene_level_ci_inputs',
    'is_pluvicto_discovery_cohort',
    'load_filtered_subtypes_for_reference',
    'load_main_tds_cv_full',
    'load_validation_pdx_holdout_data',
    'maybe',
    'maybe_forest_plots',
    'preflight_minimum_tfx_filters',
    'prepare_proteus_analysis_bundle',
    'print_input_filter_banner',
    'print_sample_name_list',
    'report_sample_drops',
    'require_existing_path',
    'require_relative_input_path',
    'aor_ambiguity_band',
    'results_root',
    'save_prediction_mean_wide_tsv',
    'save_summary_tsv',
    'section_results_dir',
    'set_results_root',
    'should_skip_section',
    'write_run_manifest',
    'zscore_series',
]


MDN_PARAM_KEYS = (
    "p0_wide",
    "pi_gamma_wide",
    "pi_normal_wide",
    "gamma_beta_wide",
    "normal_mean_wide",
    "normal_stdev_wide",
)
ACTIVE_CALL_TARGET_PPV = 0.90
INACTIVE_CALL_TARGET_NPV = 0.90
DOWNSTREAM_ACTIVE_DIM_THRESHOLD = 0.5
CROSSCOHORT_DRAW_ORDER: Tuple[str, ...] = (
    "CRPC-RA",
    "SCLC",
    "CRPC-WCDT",
    "BLCA-RA",
)
CROSSCOHORT_DRAW_PRIORITY: Dict[str, int] = {
    cohort_name: idx for idx, cohort_name in enumerate(CROSSCOHORT_DRAW_ORDER)
}

DEFAULT_GOI_PC: Dict[str, List[str]] = {
    "AR": ["AR", "KLK3", "NKX3-1", "FOLH1", "STEAP1"],
    "NEPC": ["SYP", "CHGA", "ASCL1", "INSM1", "SOX2", "DLL3"],
    "Proliferation": ["MKI67", "TOP2A", "CDK1"],
}
DEFAULT_GOI_SCLC: Dict[str, List[str]] = {
    "NEPC": ["ASCL1", "NEUROD1", "INSM1", "SYP", "DLL3"],
    "Inflammatory": ["B2M", "TAP1", "TAP2", "PSMB8", "PSMB9"],
}

# Validation_Patient sample-scatter highlight sets: only the specified marker
# genes per cohort, each subtype keyed to its exact palette color.
VALIDATION_GOI_CRPC: Dict[str, List[str]] = {
    "ARPC": ["AR", "KLK3", "FOLH1", "NKX3-1"],
    "NEPC": ["CHGA", "SYP", "SOX2", "ASCL1"],
}
VALIDATION_GOI_BLCA: Dict[str, List[str]] = {
    "NE": ["CHGA", "SYP"],
    "UC": ["FOXA1", "GATA3"],
    "SQ": ["EGFR", "KRT14", "KRT15"],
}
VALIDATION_GOI_SCLC: Dict[str, List[str]] = {
    "POU2F3": ["POU2F3"],
    "NEUROD1": ["NEUROD1"],
    "ASCL1": ["ASCL1"],
    "ATOH1": ["ATOH1"],
}


_AOR_THRESHOLD_NOTICE_KEYS: set[tuple[Any, ...]] = set()


# Root of every group's outputs; ``--results_dir`` points a verification run elsewhere.
_RESULTS_ROOT: Path = PROJECT_ROOT / "analysis" / "results"


def set_results_root(path: Path) -> None:
    """Point every group's outputs, and the cache of pivoted prediction tables, at ``path``."""
    global _RESULTS_ROOT
    _RESULTS_ROOT = Path(path)
    set_table_cache_dir(_RESULTS_ROOT / "cache")


def results_root() -> Path:
    return _RESULTS_ROOT


def _section_output_path(section_name: str) -> Path:
    section_dir = SECTION_OUTPUT_DIRS.get(section_name, section_name)
    return _RESULTS_ROOT / section_dir


def section_results_dir(section_name: str) -> str:
    return ensure_dir(str(_section_output_path(section_name)))


# Inputs that were absent in this run, as (what needed it, path); reported loudly when first met and again at the end.
MISSING_INPUTS: List[Tuple[str, str]] = []


def warn_missing_input(description: str, path: Path) -> None:
    """Report an absent input and continue; the outputs that need it are skipped.

    The first analysis to meet a missing path prints the banner. Later ones
    print one line, so a file needed by several analyses is not announced as
    several problems; all of them are listed in the end-of-run summary.
    """
    already_reported = any(reported == str(path) for _, reported in MISSING_INPUTS)
    MISSING_INPUTS.append((description, str(path)))
    if already_reported:
        print(f"  [missing input, reported above] {description}: {path}", flush=True)
        return
    banner = "!" * 78
    print(f"\n{banner}\n  MISSING INPUT: {description}\n  {path}\n  Outputs that need it are skipped; the run continues.\n{banner}\n", flush=True)


SUBSTITUTED_INPUTS: List[Tuple[str, str, str]] = []


def warn_substituted_input(description: str, missing: Path, stand_in: Path, note: str) -> None:
    """Report that an absent input is replaced by a named stand-in; the outputs are drawn from the stand-in.

    Used only where a stand-in was agreed for mock-ups while the real input
    is being produced. The banner is printed once per missing path and every
    use is listed in the end-of-run summary, so a figure drawn from a
    stand-in cannot be mistaken for a final one.
    """
    already_reported = any(reported == str(missing) for _, reported, _ in SUBSTITUTED_INPUTS)
    SUBSTITUTED_INPUTS.append((description, str(missing), str(stand_in)))
    if already_reported:
        print(f"  [stand-in input, reported above] {description}: {stand_in}", flush=True)
        return
    banner = "!" * 78
    print(f"\n{banner}\n  STAND-IN INPUT: {description}\n  missing:  {missing}\n  used:     {stand_in}\n  {note}\n{banner}\n", flush=True)


# Bumped whenever a bootstrap sub-analysis changes what it computes, so that outputs
# of an older definition are never mistaken for current ones on resume.
ANALYSIS_VERSION = "2026-revision-7"
CALL_GENE_SETS = ("CancerSurfaceome", "DruggableGenome_Tier1")


@dataclass(frozen=True)
class RunSettings:
    """Where a run writes and how its patient-cluster bootstrap is drawn."""
    results_dir: Path
    n_draws: int
    seed: int
    n_workers: int
    overwrite: bool = False
    minimum_tfx: float = 0.05

    @property
    def cache_dir(self) -> Path:
        return self.results_dir / "cache"

    def section_dir(self, section: str) -> Path:
        path = self.results_dir / section
        path.mkdir(parents=True, exist_ok=True)
        return path


def run_settings(args: argparse.Namespace) -> RunSettings:
    """Settings of the bootstrap sub-analyses for this command-line run."""
    return RunSettings(
        results_dir=results_root(), n_draws=args.bootstrap_draws, seed=args.bootstrap_seed,
        n_workers=args.n_workers, overwrite=args.overwrite, minimum_tfx=args.minimum_tfx,
    )


def write_table(table: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, sep="\t", index=index, na_rep="NA")


def split_statistic(summary: pd.DataFrame) -> pd.DataFrame:
    """Expand ``metric[:gene_set]|method[|comparator]`` statistic names into columns.

    A row with a comparator is the paired difference method minus comparator.
    """
    parts = summary["statistic"].str.split("|", expand=True).reindex(columns=[0, 1, 2])
    metric = parts[0].str.split(":", n=1, expand=True).reindex(columns=[0, 1])
    expanded = summary.drop(columns="statistic")
    expanded.insert(0, "comparator", parts[2].fillna(""))
    expanded.insert(0, "method", parts[1].fillna(""))
    expanded.insert(0, "gene_set", metric[1].fillna("all genes"))
    expanded.insert(0, "metric", metric[0])
    return expanded


def call_gene_sets() -> Dict[str, List[str]]:
    """Gene sets on which activity calls and ROC curves are reported."""
    return {name: list(dict.fromkeys(get_gene_list(name))) for name in CALL_GENE_SETS}


def input_fingerprint(paths: Iterable[Path], settings: RunSettings, section: str) -> str:
    """Identity of a section run: its inputs (size and modification time), bootstrap parameters, AOR bound and code version."""
    files = []
    for path in sorted({Path(path) for path in paths}):
        if path.exists():
            stat = path.stat()
            files.append([str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path), stat.st_size, stat.st_mtime_ns])
        else:
            files.append([str(path), None, None])
    payload = {
        "section": section, "code": ANALYSIS_VERSION, "n_draws": settings.n_draws, "seed": settings.seed,
        "aor_bound": aor_bound(), "minimum_tfx": settings.minimum_tfx, "files": files,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def run_section(
    section: str,
    runner: Callable[[RunSettings], Optional[Sequence[str]]],
    inputs: Callable[[], Iterable[Path]],
    settings: RunSettings,
) -> None:
    """Run one bootstrap sub-analysis unless a completed run of the same inputs, parameters and code exists.

    ``section`` is the output directory under the results root, for example
    ``Benchmarking_Patient/DepthTFx``. Completion is recorded only after the
    runner returns, in ``DONE.json`` with the fingerprint of what it used, so
    a figure or table left by an interrupted or outdated run never counts as
    a finished result and a section reruns by itself once a pending input
    arrives. Every absent input is reported loudly; the runner then works
    with what exists, and a section that cannot run at all is skipped.
    """
    out_dir = settings.section_dir(section)
    marker = out_dir / "DONE.json"
    input_paths = list(inputs())
    fingerprint = input_fingerprint(input_paths, settings, section)
    if marker.exists() and not settings.overwrite:
        recorded = json.loads(marker.read_text())
        if recorded.get("fingerprint") == fingerprint:
            print(f"  [skip] {section}: complete for the current inputs and parameters ({out_dir})")
            return
        print(f"  [rerun] {section}: inputs, parameters or code changed since the recorded run")
    marker.unlink(missing_ok=True)
    print(f"\n  ── {section} ──")
    absent = [path for path in input_paths if not Path(path).exists()]
    for path in absent:
        warn_missing_input(f"{section} input", Path(path))
    started = time.time()
    try:
        notes = runner(settings)
    except FileNotFoundError as error:
        if error.filename is None or str(error.filename) not in {str(path) for path in absent}:
            warn_missing_input(f"{section} could not run ({error})", Path(error.filename) if error.filename else out_dir)
        print(f"  [skipped] {section}: a required input is missing")
        return
    marker.write_text(json.dumps({
        "section": section, "fingerprint": fingerprint, "code": ANALYSIS_VERSION, "n_draws": settings.n_draws, "seed": settings.seed,
        "aor_bound": aor_bound(),
        "elapsed_seconds": round(time.time() - started, 1), "notes": list(notes or []),
        "inputs": [str(path) for path in input_paths], "missing_inputs": [str(path) for path in absent],
    }, indent=2))
    print(f"  [done] {section}: {time.time() - started:.1f}s -> {out_dir}")


def require_existing_path(path: Path, *, description: str) -> Path:
    """Return *path* when it exists, otherwise raise a precise file error."""
    if not path.exists():
        raise FileNotFoundError(errno.ENOENT, f"Missing required {description}", str(path))
    return path


def _primary_analysis_fingerprint(section: str, args: argparse.Namespace) -> str:
    """Keep each primary fit and its enrichment together on resume."""
    if section == "Benchmarking_Patient":
        from analysis.benchmark_estimates import benchmark_inputs

        paths = benchmark_inputs("Patient_Estimates")
    else:
        discovery = section == "Discovery_Patient"
        cohorts = ["CRPC-Pluvicto", "CRPC-UW" if discovery else "CRPC-RA"]
        paths = [PROJECT_ROOT / "results_holdout" / "BioDVN" / cohort / "predictions_tumor.tsv" for cohort in cohorts]
        paths.extend(PROJECT_ROOT / path for path in TDS_CV_FOLD_TUMOR_PREDICTION_PATHS.values())
        paths.extend(PROJECT_ROOT / path for path in (
            "data/TDS_sample-splits.tsv", "labels/CRPC-RA_Log2CPMplus1.tsv", "analysis/crpc_ra.py",
        ))
        if discovery:
            paths.extend(PROJECT_ROOT / path for path in (
                "results_holdout/BioDVN/CRPC-RA/predictions_tumor.tsv", "labels/CRPC-RA_TFX_Subtype.tsv",
                "reference/CRPC-RA-Pluvicto_key.tsv",
            ))
        paths.extend(PROJECT_ROOT / "labels" / f"{label}_TFX_Subtype.tsv" for label in ("Pluvicto-Combined", cohorts[1]))
        paths.extend(PROJECT_ROOT / "reference" / name for name in (
            "WGS_depth.tsv", "h.all.v2026.1.Hs.symbols.gmt", "gsva_genesets_shortlist.gmt",
            "CRPC-Pluvicto_outcomes.csv" if discovery else "CRPC-RA-Pluvicto_key.tsv",
        ))
        paths.extend(PROJECT_ROOT / "analysis" / name for name in (
            "limma_de.R", "differential_expression.py", "plot_utils.py",
            "discovery.py" if discovery else "validation.py", "pluvicto.py" if discovery else "paired_visits.py",
        ))
        root = _section_output_path(section) / cohorts[1]
        if not discovery:
            root = root / "CRPC-RA_Pluvicto-vs-Untreated" / "Pluvicto_pharmacodynamics" / "paired_variants"
        paths.extend(root.glob("limma_DE_*_adjusted_tfx_depth.tsv"))
        paths.extend(root.glob("volcano_*_adjusted_tfx_depth.pdf"))
        paths.extend(root.glob("GSEA_adjusted_tfx_depth/*/*_results_adjusted_tfx_depth.tsv"))
        paths.extend(root.glob("GSEA_adjusted_tfx_depth/*/enrichment_dotplot*.pdf"))
    return input_fingerprint(paths, run_settings(args), section)


_PRIMARY_GROUPS = {"Benchmarking_Patient", "Validation_Patient", "Discovery_Patient"}


def should_skip_section(section_name: str, args: argparse.Namespace) -> bool:
    out_dir = _section_output_path(section_name)
    if out_dir.exists() and not getattr(args, "overwrite", False):
        if section_name in _PRIMARY_GROUPS:
            manifest = out_dir / "run_manifest.json"
            if not manifest.exists() or json.loads(manifest.read_text()).get("primary_fingerprint") != _primary_analysis_fingerprint(section_name, args):
                return False
        print(f"  [skip] {section_name}: output exists ({out_dir}); pass --overwrite to regenerate")
        return True
    return False


def _is_patient_cohort(cohort: str) -> bool:
    cohort_name = str(cohort)
    return cohort_name not in {"PHS", "PC-PDX", "SCLC-PDX"} and not cohort_name.endswith("-PDX")


def print_input_filter_banner(minimum_tfx: float) -> None:
    print(
        f"\nInput TFx filter: retaining patient samples with TFx >= {minimum_tfx:.3f} "
        "(CRPC-Pluvicto cycle 1, the CRPC-RA / Pluvicto pairs, CUP and the admixtures are not filtered)"
    )


def crosscohort_priority(group_name: Any) -> int:
    return CROSSCOHORT_DRAW_PRIORITY.get(str(group_name), len(CROSSCOHORT_DRAW_PRIORITY))


def aor_ambiguity_band(
    *,
    activity_odds_ratio_available: bool,
    report_context: str,
    dim_ambiguous: bool = False,
) -> Tuple[Optional[float], Optional[float]]:
    """The run's AOR ambiguity band for plotting and filtering: |AOR| <= ``aor_bound()`` (``--aor_threshold``)."""
    if not activity_odds_ratio_available:
        return None, None

    notice_key = ("fixed_aor_threshold", str(report_context), bool(dim_ambiguous))
    if notice_key not in _AOR_THRESHOLD_NOTICE_KEYS:
        _AOR_THRESHOLD_NOTICE_KEYS.add(notice_key)
        print(
            f"  [AOR band] {report_context}: ambiguity thresholds lower=-{aor_bound():g}, "
            f"upper={aor_bound():g} (|AOR| <= {aor_bound():g})"
        )
        if dim_ambiguous:
            print(
                "             --dim_ambiguous will hollow/exclude points inside this band."
            )

    return (-aor_bound(), aor_bound())


def _sample_column_subset(table: pd.DataFrame, sample_names: Sequence[Any]) -> pd.DataFrame:
    column_lookup = {str(column): column for column in table.columns}
    selected_columns = [column_lookup[str(sample)] for sample in sample_names if str(sample) in column_lookup]
    return table.loc[:, selected_columns].copy()


def print_sample_name_list(sample_names: Sequence[Any], *, prefix: str) -> None:
    """Print sample names in short wrapped chunks for CLI diagnostics."""
    names = [str(sample_name) for sample_name in sample_names]
    if not names:
        return
    chunk_size = 12
    for start in range(0, len(names), chunk_size):
        chunk = names[start:start + chunk_size]
        print(f"{prefix}{', '.join(chunk)}")


def report_sample_drops(
    context: str,
    input_samples: Sequence[Any],
    kept_samples: Sequence[Any],
    *,
    reason_by_sample: Optional[Dict[str, str]] = None,
) -> None:
    """Print retained/dropped sample counts and explicit drop reasons."""
    ordered_input = [str(sample_name) for sample_name in input_samples]
    kept_set = {str(sample_name) for sample_name in kept_samples}
    dropped_samples = [sample_name for sample_name in ordered_input if sample_name not in kept_set]
    print(f"    {context}: retained {len(kept_set)}/{len(ordered_input)} samples")
    if not dropped_samples:
        return

    grouped_drops: Dict[str, List[str]] = {}
    for sample_name in dropped_samples:
        reason = "filtered" if reason_by_sample is None else reason_by_sample.get(sample_name, "filtered")
        grouped_drops.setdefault(reason, []).append(sample_name)

    for reason, sample_names in grouped_drops.items():
        print(f"      dropped {len(sample_names)} samples: {reason}")
        print_sample_name_list(sample_names, prefix="        ")


def filter_wide_to_samples(
    wide_df: Optional[pd.DataFrame],
    sample_names: Optional[Sequence[Any]],
) -> Optional[pd.DataFrame]:
    if wide_df is None:
        return None
    if sample_names is None:
        return wide_df.copy()
    return _sample_column_subset(wide_df, sample_names)


def dedupe_names_preserve_order(names: Sequence[Any]) -> List[Any]:
    deduped: List[Any] = []
    seen_names: set[str] = set()
    for name in names:
        key = str(name)
        if key in seen_names:
            continue
        deduped.append(name)
        seen_names.add(key)
    return deduped


def _filter_wide_to_genes(
    wide_df: Optional[pd.DataFrame],
    gene_names: Optional[Sequence[Any]],
) -> Optional[pd.DataFrame]:
    if wide_df is None:
        return None
    if gene_names is None:
        return wide_df.copy()
    gene_lookup = {str(gene_name): gene_name for gene_name in wide_df.index}
    selected_genes = [
        gene_lookup[str(gene_name)]
        for gene_name in dedupe_names_preserve_order(gene_names)
        if str(gene_name) in gene_lookup
    ]
    return wide_df.reindex(index=pd.Index(selected_genes)).copy()


def filter_prediction_bundle_to_samples(
    bundle: Dict[str, Any],
    sample_names: Sequence[Any],
) -> Dict[str, Any]:
    filtered: Dict[str, Any] = dict(bundle)
    sample_set = {str(sample) for sample in sample_names}
    for key, value in bundle.items():
        if key == "fold_data" and isinstance(value, dict):
            filtered[key] = {
                fold: filter_prediction_bundle_to_samples(fold_data, sample_names)
                for fold, fold_data in value.items()
                if isinstance(fold_data, dict)
            }
        elif isinstance(value, pd.DataFrame) and any(str(column) in sample_set for column in value.columns):
            filtered[key] = _sample_column_subset(value, sample_names)
        elif key == "sample_fold" and isinstance(value, dict):
            filtered[key] = {sample: fold for sample, fold in value.items() if str(sample) in sample_set}
    return filtered


def filter_prediction_bundle_to_genes(
    bundle: Dict[str, Any],
    gene_names: Sequence[Any],
) -> Dict[str, Any]:
    filtered: Dict[str, Any] = dict(bundle)
    gene_set = {str(gene_name) for gene_name in gene_names}
    for key, value in bundle.items():
        if key == "fold_data" and isinstance(value, dict):
            filtered[key] = {
                fold: filter_prediction_bundle_to_genes(fold_data, gene_names)
                for fold, fold_data in value.items()
                if isinstance(fold_data, dict)
            }
        elif isinstance(value, pd.DataFrame) and any(str(index_name) in gene_set for index_name in value.index):
            filtered[key] = _filter_wide_to_genes(value, gene_names)
    return filtered


def concatenate_prediction_bundles_by_columns(
    *bundles: Dict[str, Any],
) -> Dict[str, Any]:
    """Concatenate aligned prediction bundle tables across sample columns."""
    if not bundles:
        return {}

    combined: Dict[str, Any] = {}
    data_keys = {
        key
        for bundle in bundles
        for key, value in bundle.items()
        if isinstance(value, pd.DataFrame)
    }
    for key in data_keys:
        tables = [bundle.get(key) for bundle in bundles]
        if not all(isinstance(table, pd.DataFrame) for table in tables):
            continue
        common_genes = tables[0].index
        for table in tables[1:]:
            common_genes = common_genes.intersection(table.index)
        if len(common_genes) == 0:
            continue
        combined[key] = pd.concat(
            [table.loc[common_genes].copy() for table in tables],
            axis=1,
        )

    merged_sample_fold: Dict[str, int] = {}
    for bundle in bundles:
        sample_fold = bundle.get("sample_fold")
        if isinstance(sample_fold, dict):
            merged_sample_fold.update({str(sample): int(fold_id) for sample, fold_id in sample_fold.items()})
    if merged_sample_fold:
        combined["sample_fold"] = merged_sample_fold
    return combined


def load_filtered_subtypes_for_reference(
    cohort: str,
    reference_samples: Sequence[Any],
    *,
    minimum_tfx: float,
    label_name: Optional[str] = None,
    report_context: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    reference_index = pd.Index([str(sample) for sample in reference_samples])
    if len(reference_index) == 0:
        return pd.DataFrame(columns=["tfx", "subtype"])

    resolved_label = label_name or ("Pluvicto-Combined" if cohort == "CRPC-Pluvicto" else cohort)
    subtype_path = PROJECT_ROOT / "labels" / f"{resolved_label}_TFX_Subtype.tsv"
    require_existing_path(
        subtype_path,
        description=f"TFx subtype table for {report_context or resolved_label}",
    )

    subtypes_df = load_subtypes(resolved_label)
    is_pluvicto = is_pluvicto_discovery_cohort(cohort)
    if is_pluvicto:
        if not subtypes_df.index.is_unique:
            raise ValueError(f"Pluvicto TFx table {resolved_label} has duplicate sample identifiers")
        if "subtype" in subtypes_df.columns:
            subtypes_df = subtypes_df.drop(columns=["subtype"])
    source_by_name: Dict[str, Any] = {}
    for source_sample in subtypes_df.index:
        source_str = str(source_sample)
        source_by_name[source_str] = source_sample
        if cohort not in ("CRPC-UW", "CRPC-Pluvicto"):
            source_by_name[str(strip_cohort_prefix(pd.Index([source_str]), cohort)[0])] = source_sample

    source_rows: List[Any] = []
    target_rows: List[str] = []
    for sample_name in reference_index:
        source_sample = source_by_name.get(str(sample_name))
        if source_sample is None and cohort not in ("CRPC-UW", "CRPC-Pluvicto"):
            source_sample = source_by_name.get(f"{cohort}_{sample_name}")
        if source_sample is not None:
            source_rows.append(source_sample)
            target_rows.append(str(sample_name))

    if is_pluvicto or cohort == "CRPC-UW":
        matched_samples = set(target_rows)
        missing_samples = [sample for sample in reference_index if sample not in matched_samples]
        if missing_samples:
            raise ValueError(f"{cohort} samples absent from TFx table {resolved_label}: {missing_samples}")

    if not source_rows:
        return subtypes_df.iloc[0:0].copy()

    aligned = subtypes_df.loc[source_rows].copy()
    aligned.index = pd.Index(target_rows)
    if is_pluvicto:
        tfx_values = aligned["tfx"]
        invalid_tfx = ~np.isfinite(tfx_values) | ~tfx_values.between(0.0, 1.0)
        if invalid_tfx.any():
            raise ValueError(
                f"Pluvicto TFx must be finite fractions in [0, 1] for samples: "
                f"{aligned.index[invalid_tfx].tolist()}"
            )
    # The Pluvicto trial enrolled on its own screening rule and every cycle 1 sample is analysed,
    # so the tumor-fraction minimum of the other patient cohorts does not apply to it.
    if minimum_tfx > 0.0 and not is_pluvicto:
        if "tfx" not in aligned.columns:
            raise ValueError(f"TFx subtype table for {resolved_label} is missing required 'tfx' column")
        tfx_values = pd.to_numeric(aligned["tfx"], errors="coerce")
        keep_mask = tfx_values >= float(minimum_tfx)
        dropped = int((~keep_mask).sum())
        if dropped:
            print(f"  {report_context or cohort}: dropped {dropped} samples below minimum TFx")
        aligned = aligned.loc[keep_mask].copy()
    return aligned


def _collapse_crpc_ra_subtype_label_for_display(subtype_value: Any) -> str:
    subtype_text = str(subtype_value).strip().upper()
    if subtype_text == "ARPC":
        return "ARPC"
    if subtype_text == "NEPC":
        return "NEPC"
    return "Mixed"


def crpc_ra_display_subtypes(subtypes_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if subtypes_df is None or subtypes_df.empty or "subtype" not in subtypes_df.columns:
        return subtypes_df
    display_df = subtypes_df.copy()
    display_df["subtype"] = display_df["subtype"].map(_collapse_crpc_ra_subtype_label_for_display)
    return display_df


def _compute_mdn_median_prediction_wide(
    mdn_tables: Dict[str, Optional[pd.DataFrame]],
) -> Optional[pd.DataFrame]:
    """Derive the MDN point-median surface from the stored mixture parameters."""
    if not all(mdn_tables.get(key) is not None for key in MDN_PARAM_KEYS):
        return None

    median_pred_wide, _ = mdn_quantile_interval_wide(
        mdn_tables["p0_wide"],
        mdn_tables["pi_gamma_wide"],
        mdn_tables["pi_normal_wide"],
        mdn_tables["gamma_beta_wide"],
        mdn_tables["normal_mean_wide"],
        mdn_tables["normal_stdev_wide"],
        quantiles=(0.5, 0.5),
    )
    return median_pred_wide


def attach_median_point_summary(
    summary: Dict[str, Any],
    truth_wide: pd.DataFrame,
    mdn_tables: Dict[str, Optional[pd.DataFrame]],
    *,
    n_workers: int,
    var_map: Optional[Dict[str, float]] = None,
) -> None:
    """Attach a CLI-only median-point summary row when MDN parameters are available."""
    median_pred_wide = _compute_mdn_median_prediction_wide(mdn_tables)
    if median_pred_wide is None:
        return

    summary["_median_point_summary"] = cohort_summary_table(
        truth_wide,
        median_pred_wide,
        label=f"{summary['label']} [med]",
        n_workers=n_workers,
        var_map=var_map,
        verbose=False,
    )


def gene_level_ci_inputs(
    ci_lo: Optional[pd.DataFrame],
    ci_hi: Optional[pd.DataFrame],
    *,
    scatter_ci: bool,
    dim_ambiguous: bool,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Return CI inputs for gene-level plots when interval overlays are requested."""
    if scatter_ci:
        return ci_lo, ci_hi
    return None, None


_DISCOVERY_AMBIGUOUS_DROP_MIN_FRACTION = 0.5


def ambiguous_sample_mask_for_gene(
    activity_odds_ratio_wide: Optional[pd.DataFrame],
    gene_name: str,
    sample_names: Sequence[str],
    *,
    lower_threshold: Optional[float],
    upper_threshold: Optional[float],
) -> pd.Series:
    """Return a boolean ambiguity mask for one gene across the requested samples."""
    sample_index = pd.Index(sample_names)
    if (
        activity_odds_ratio_wide is not None
        and gene_name in activity_odds_ratio_wide.index
        and lower_threshold is not None
        and upper_threshold is not None
        and np.isfinite(lower_threshold)
        and np.isfinite(upper_threshold)
    ):
        activity_gene = pd.to_numeric(
            activity_odds_ratio_wide.loc[gene_name].reindex(sample_index),
            errors="coerce",
        )
        return (
            (activity_gene >= float(lower_threshold))
            & (activity_gene <= float(upper_threshold))
        ).fillna(False)
    return pd.Series(False, index=sample_index)


def load_validation_pdx_holdout_data(
    canonical_truth: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Load truth pool and holdout prediction tables for Validation_PDX cohorts."""
    truth_parts: List[pd.DataFrame] = [canonical_truth]
    for cohort_name in VALIDATION_PDX_COHORTS:
        cohort_truth = load_truth(cohort_name)
        extra_cols = [c for c in cohort_truth.columns if c not in canonical_truth.columns]
        if extra_cols:
            truth_parts.append(cohort_truth[extra_cols])
    common_truth_genes = truth_parts[0].index
    for part in truth_parts[1:]:
        common_truth_genes = common_truth_genes.intersection(part.index)
    truth_pool = pd.concat([part.loc[common_truth_genes] for part in truth_parts], axis=1)

    ho_preds: Dict[str, Dict[str, Any]] = {}
    for cohort_name, rel_path in VALIDATION_PDX_HOLDOUT_PATHS.items():
        ho_path = require_existing_path(
            PROJECT_ROOT / rel_path,
            description=f"Validation_PDX holdout predictions for {cohort_name}",
        )

        cohort_truth = load_truth(cohort_name)
        pmap = build_prefix_map(cohort_truth.columns, cohort_name)
        ho_full = load_holdout_predictions_proteus_full(str(ho_path))
        for key in ("pred_wide", "ci_lo_wide", "ci_hi_wide", *MDN_PARAM_KEYS):
            table = ho_full.get(key)
            if table is not None:
                apply_prefix_map(table, pmap)

        ho_samples = [s for s in ho_full["pred_wide"].columns if s not in canonical_truth.columns]
        if not ho_samples:
            ho_samples = list(ho_full["pred_wide"].columns)
        ho_preds[cohort_name] = {
            key: (ho_full[key][ho_samples] if ho_full.get(key) is not None else None)
            for key in ("pred_wide", "ci_lo_wide", "ci_hi_wide", *MDN_PARAM_KEYS)
        }

    return truth_pool, ho_preds


def prepare_proteus_analysis_bundle(full_data: Dict[str, Any]) -> Dict[str, Any]:
    """Return the raw prediction bundle for downstream analysis consumers."""
    return dict(full_data)


def require_relative_input_path(rel_path: Optional[str], *, description: str) -> Path:
    """Resolve a required repo-relative input path and fail loudly if missing."""
    if rel_path is None:
        raise ValueError(f"Missing required configured path for {description}")
    return require_existing_path(PROJECT_ROOT / rel_path, description=description)


def compute_score_roc_curve(
    labels: Sequence[int],
    scores: Sequence[float],
) -> Optional[Tuple[np.ndarray, np.ndarray, float, int]]:
    """Compute an ROC curve for binary labels and continuous scores."""
    from sklearn.metrics import auc, roc_curve

    y_true = np.asarray(labels, dtype=np.int32)
    y_score = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(y_score)
    if int(valid.sum()) < 3:
        return None
    y_true = y_true[valid]
    y_score = y_score[valid]
    if np.unique(y_true).size < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return fpr, tpr, float(auc(fpr, tpr)), int(len(y_true))
_PLUVICTO_DISCOVERY_VARIANTS = {"CRPC-Pluvicto"}


def analysis_safe_name(name: str) -> str:
    """Convert an arbitrary analysis label into a filesystem-safe stem."""
    return "".join(
        ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(name)
    ).strip("_")


def is_pluvicto_discovery_cohort(cohort: str) -> bool:
    """Return True for the split CRPC-Pluvicto discovery cohorts."""
    return str(cohort) in _PLUVICTO_DISCOVERY_VARIANTS


def zscore_series(values: pd.Series) -> pd.Series:
    """Population z-score of a numeric Series; constant/empty input maps to 0."""
    numeric = pd.to_numeric(values, errors="coerce")
    std = float(numeric.std(ddof=0))
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(0.0, index=numeric.index)
    return (numeric - float(numeric.mean())) / std


def load_main_tds_cv_full(minimum_tfx: float = 0.0) -> Optional[Dict[str, Any]]:
    """Load and prefix-normalize the canonical TDS CV outputs."""
    for _, rel_path in sorted(TDS_CV_FOLD_TUMOR_PREDICTION_PATHS.items()):
        require_existing_path(
            PROJECT_ROOT / rel_path,
            description="canonical TDS CV prediction file",
        )

    fold_splits = _load_tds_fold_splits()
    cohort_map: Dict[str, str] = {}
    prefix_map: Dict[str, str] = {}
    for _, row in fold_splits.iterrows():
        prefixed = row["Sample"]
        cohort = row["Cohort"]
        short = str(strip_cohort_prefix(pd.Index([prefixed]), cohort)[0])
        cohort_map[str(prefixed)] = cohort
        cohort_map[short] = cohort
        prefix_map[short] = prefixed

    cv_full = load_cv_predictions_proteus_full_from_paths(
        {
            fold: PROJECT_ROOT / rel_path
            for fold, rel_path in sorted(TDS_CV_FOLD_TUMOR_PREDICTION_PATHS.items())
        }
    )
    table_keys = (
        "pred_wide",
        "truth_wide",
        "ci_lo_wide",
        "ci_hi_wide",
        "p0_wide",
        "pi_gamma_wide",
        "pi_normal_wide",
        "gamma_beta_wide",
        "normal_mean_wide",
        "normal_stdev_wide",
    )

    fold_data = cv_full.get("fold_data") or {}
    for fd in fold_data.values():
        for key in table_keys:
            table = fd.get(key)
            if table is not None:
                apply_prefix_map(table, prefix_map)

    def _merge_prefixed_fold_tables(key: str) -> Optional[pd.DataFrame]:
        parts = [fd[key] for _, fd in sorted(fold_data.items()) if fd.get(key) is not None]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return pd.concat(parts, axis=1)

    for key in table_keys:
        cv_full[key] = _merge_prefixed_fold_tables(key)

    if minimum_tfx > 0.0 and cv_full.get("pred_wide") is not None:
        allowed_samples_by_cohort: Dict[str, set[str]] = {}
        pred_columns = pd.Index([str(sample_name) for sample_name in cv_full["pred_wide"].columns])
        for cohort_name in VALIDATION_PATIENT_CV_COHORTS:
            cohort_samples = pd.Index([
                sample_name for sample_name in pred_columns if cohort_map.get(str(sample_name)) == cohort_name
            ])
            if len(cohort_samples) == 0:
                continue
            filtered_subtypes = load_filtered_subtypes_for_reference(
                cohort_name,
                cohort_samples,
                minimum_tfx=minimum_tfx,
                report_context=f"TDS CV {cohort_name}",
            )
            allowed_samples_by_cohort[cohort_name] = set(filtered_subtypes.index)

        keep_samples = [
            sample_name
            for sample_name in pred_columns
            if cohort_map.get(str(sample_name)) not in allowed_samples_by_cohort
            or str(sample_name) in allowed_samples_by_cohort[cohort_map[str(sample_name)]]
        ]
        keep_sample_set = set(keep_samples)
        for key in table_keys:
            cv_full[key] = filter_wide_to_samples(cv_full.get(key), keep_samples)
        for fd in fold_data.values():
            for key in table_keys:
                fd[key] = filter_wide_to_samples(fd.get(key), keep_samples)
        cohort_map = {
            sample_name: cohort_name
            for sample_name, cohort_name in cohort_map.items()
            if sample_name in keep_sample_set or cohort_name not in VALIDATION_PATIENT_CV_COHORTS
        }

    if (
        cv_full.get("p0_wide") is not None
        and cv_full.get("pi_gamma_wide") is not None
        and cv_full.get("pi_normal_wide") is not None
    ):
        cv_full["activity_odds_ratio_wide"] = mdn_activity_odds_ratio_wide(
            cv_full["p0_wide"],
            cv_full["pi_gamma_wide"],
            cv_full["pi_normal_wide"],
        )
    else:
        cv_full["activity_odds_ratio_wide"] = None

    required_mdn_keys = (
        "p0_wide",
        "pi_gamma_wide",
        "pi_normal_wide",
        "gamma_beta_wide",
        "normal_mean_wide",
        "normal_stdev_wide",
    )
    if all(cv_full.get(key) is not None for key in required_mdn_keys):
        cv_full["active_confidence_wide"] = mdn_on_probability_wide(
            cv_full["p0_wide"],
            cv_full["pi_gamma_wide"],
            cv_full["pi_normal_wide"],
            cv_full["gamma_beta_wide"],
            cv_full["normal_mean_wide"],
            cv_full["normal_stdev_wide"],
        )
    else:
        cv_full["active_confidence_wide"] = None

    sample_fold: Dict[str, int] = {}
    for fold, fd in sorted(fold_data.items()):
        pred_wide = fd.get("pred_wide")
        if pred_wide is None:
            continue
        for sample in pred_wide.columns:
            sample_fold[str(sample)] = int(fold)
    cv_full["sample_fold"] = sample_fold

    return {
        "cv_full": cv_full,
        "cohort_map": cohort_map,
        "prefix_map": prefix_map,
    }

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_prefix_map(truth_columns: pd.Index, cohort: str) -> Dict[str, str]:
    """Map short (prefix-stripped) sample names → canonical truth column names.

    For cohorts using prefixed names (e.g. ``CRPC-RA_15-023``), this maps
    ``'15-023' → 'CRPC-RA_15-023'``.  For cohorts whose truth labels are
    already short (e.g. SCLC ``'L-0141'``), the map is identity.
    """
    stripped = strip_cohort_prefix(truth_columns, cohort)
    return dict(zip(stripped, truth_columns))


def apply_prefix_map(
    df: Optional[pd.DataFrame], pmap: Dict[str, str],
) -> Optional[pd.DataFrame]:
    """Rename DataFrame columns using a short→prefixed mapping (in-place)."""
    if df is None:
        return None
    df.columns = pd.Index([pmap.get(str(s), str(s)) for s in df.columns])
    return df


def maybe(fn, overwrite: bool, *args, **kwargs) -> Any:
    """Call ``fn`` only if overwrite is True or the output PDF doesn't exist.

    Assumes the second positional arg (after overwrite) or the first string
    that looks like an output path is the file stem.
    """
    if overwrite:
        return fn(*args, **kwargs)

    for a in args:
        if isinstance(a, str) and ("/" in a or "\\" in a):
            if os.path.exists(f"{a}.pdf"):
                return None
            break
    return fn(*args, **kwargs)


def maybe_forest_plots(
    overwrite: bool,
    hr_table: pd.DataFrame,
    name: str,
    *,
    hr_table_mv: Optional[pd.DataFrame] = None,
    title: str,
) -> None:
    """Emit two forest-plot variants for a HR table.

    Always writes the combined univariate + multivariate/TFx- and depth-adjusted plot
    at ``{name}``. When a non-empty multivariate table is supplied, also
    writes a multivariate/TFx- and depth-adjusted-only variant at ``{name}_mvadj`` so
    readers can view the adjusted effects in isolation.
    """
    maybe(
        forest_plot, overwrite,
        hr_table,
        name,
        hr_table_mv=hr_table_mv,
        title=title,
    )
    if hr_table_mv is not None and not hr_table_mv.empty:
        maybe(
            forest_plot, overwrite,
            hr_table,
            f"{name}_mvadj",
            hr_table_mv=hr_table_mv,
            title=f"{title} (TFx- and depth-adjusted only)",
            mv_only=True,
        )


def save_summary_tsv(summaries: List[Dict[str, Any]], path: str) -> None:
    """Save cohort summaries to a TSV, excluding internal DataFrames."""
    rows = []
    for s in summaries:
        row = {k: v for k, v in s.items() if not k.startswith("_")}
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    print("  Summary table saved")


def save_prediction_mean_wide_tsv(pred_wide: Optional[pd.DataFrame], path: str) -> None:
    """Save cohort predictions in wide form (genes x samples) using point means."""
    if pred_wide is None or pred_wide.empty:
        return
    pred_wide.astype(float).to_csv(path, sep="\t", index=True, index_label="gene")
    print(f"  Saved compiled point predictions: {path}")


def _manifest_json_safe(value: Any) -> Any:
    """Convert common scientific/Python objects to JSON-safe values."""
    if isinstance(value, Path):
        try:
            return value.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return value.as_posix()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return [_manifest_json_safe(item) for item in value.tolist()]
    if isinstance(value, pd.Index):
        return [_manifest_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _manifest_json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_manifest_json_safe(item) for item in value]
    return value


def write_run_manifest(
    section_name: str,
    out_dir: str,
    args: argparse.Namespace,
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Write the section run manifest with CLI settings and optional inputs."""
    os.makedirs(out_dir, exist_ok=True)
    output_path = Path(out_dir)
    try:
        output_dir_value = output_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        output_dir_value = output_path.as_posix()
    manifest: Dict[str, Any] = {
        "section": section_name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "output_dir": output_dir_value,
        "arguments": vars(args),
        "n_workers": getattr(args, "n_workers", None),
    }
    if extra:
        manifest.update(extra)
    if section_name in _PRIMARY_GROUPS:
        manifest["primary_fingerprint"] = _primary_analysis_fingerprint(section_name, args)
    with open(output_path / "run_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(_manifest_json_safe(manifest), handle, indent=2, sort_keys=True)


def file_manifest_entry(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    rel_path = path.relative_to(PROJECT_ROOT)
    return {
        "path": rel_path.as_posix(),
        "size_bytes": int(stat.st_size),
        "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)),
    }


# ---------------------------------------------------------------------------
# Patient-CV truth and cohort configuration helpers
# ---------------------------------------------------------------------------

_TDS_SPLITS_TSV = "data/TDS_sample-splits.tsv"

# Cohorts that have ground-truth expression labels and appear in TDS training.
_TDS_CV_COHORTS = ["CRPC-RA", "SCLC", "PC-PDX", "SCLC-PDX"]

# Per-cohort analysis config for TDS-derived validation splits
TDS_CV_COHORT_CONFIG: Dict[str, Dict[str, Any]] = {
    "CRPC-RA": {
        "heatmap_gene_sets": ["PC-Phenotyping", "Targets_CRPC"],
        "goi": DEFAULT_GOI_PC,
        "gene_scatter_sets": ["Targets_CRPC"],
        "truth_label": "CRPC-RA",
    },
    "SCLC": {
        "heatmap_gene_sets": ["Targets_SCLC"],
        "goi": DEFAULT_GOI_SCLC,
        "gene_scatter_sets": ["Targets_SCLC"],
        "truth_label": "SCLC",
    },
    "PC-PDX": {
        "heatmap_gene_sets": ["PC-Phenotyping", "Targets_CRPC"],
        "goi": DEFAULT_GOI_PC,
        "gene_scatter_sets": ["Targets_CRPC"],
        "truth_label": "PC-PDX",
    },
    "SCLC-PDX": {
        "heatmap_gene_sets": ["Targets_SCLC"],
        "goi": DEFAULT_GOI_SCLC,
        "gene_scatter_sets": ["Targets_SCLC"],
        "truth_label": "SCLC-PDX",
    },
}


def _load_tds_fold_splits() -> pd.DataFrame:
    """Load data/TDS_sample-splits.tsv → DataFrame with Cohort, Sample, Fold."""
    path = PROJECT_ROOT / _TDS_SPLITS_TSV
    return pd.read_csv(path, sep="\t")


def build_tds_truth(minimum_tfx: float = 0.0) -> pd.DataFrame:
    """Build canonical truth for patient-CV cohorts (CRPC-RA, SCLC, PC-PDX, SCLC-PDX).

    Loads Log2CPMplus1 labels for all four cohorts, keeps only samples present
    in the TDS sample-splits table (excludes HO PDX), concatenates on a common
    gene index.  PHT samples are excluded from truth (no independent labels).
    """
    splits = _load_tds_fold_splits()
    split_samples = set(splits["Sample"])

    parts = []
    for cohort in _TDS_CV_COHORTS:
        truth_path = PROJECT_ROOT / "labels" / f"{cohort}_Log2CPMplus1.tsv"
        require_existing_path(truth_path, description=f"patient-CV truth for {cohort}")
        tw = load_truth(cohort)
        keep = [s for s in tw.columns if s in split_samples]
        if minimum_tfx > 0.0 and _is_patient_cohort(cohort):
            filtered_subtypes = load_filtered_subtypes_for_reference(
                cohort,
                pd.Index(keep),
                minimum_tfx=minimum_tfx,
                report_context=f"TDS truth {cohort}",
            )
            keep = [s for s in keep if s in filtered_subtypes.index]
        if keep:
            parts.append(tw[keep])

    if not parts:
        return pd.DataFrame()

    common_genes = parts[0].index
    for p in parts[1:]:
        common_genes = common_genes.intersection(p.index)
    return pd.concat([p.loc[common_genes] for p in parts], axis=1)


def preflight_minimum_tfx_filters(group_names: Sequence[str], minimum_tfx: float) -> None:
    """Emit all selected-group TFx sample-filter notices before any analysis-group banner."""
    needs_tds_truth = any(
        group_name in {
            "Examples",
            "Benchmarking_Patient",
            "Uncertainty",
            "Validation_PDX",
            "Validation_Patient",
            "Discovery_Patient",
        }
        for group_name in group_names
    )
    needs_patient_holdout_truth = any(
        group_name in {"Benchmarking_Patient", "Validation_Patient"}
        for group_name in group_names
    )
    needs_discovery = "Discovery_Patient" in group_names

    if not (needs_tds_truth or needs_patient_holdout_truth or needs_discovery):
        return

    if minimum_tfx <= 0.0:
        return

    if needs_tds_truth:
        splits = _load_tds_fold_splits()
        split_samples = set(splits["Sample"])
        for cohort in _TDS_CV_COHORTS:
            if not _is_patient_cohort(cohort):
                continue
            truth_path = PROJECT_ROOT / "labels" / f"{cohort}_Log2CPMplus1.tsv"
            require_existing_path(truth_path, description=f"patient-CV truth for {cohort}")
            truth_wide = load_truth(cohort)
            reference_index = pd.Index([sample_name for sample_name in truth_wide.columns if sample_name in split_samples])
            if len(reference_index) == 0:
                continue
            load_filtered_subtypes_for_reference(
                cohort,
                reference_index,
                minimum_tfx=minimum_tfx,
                report_context=f"patient-CV truth {cohort}",
            )

    if needs_patient_holdout_truth:
        for cohort in VALIDATION_PATIENT_HOLDOUT_COHORTS:
            truth_path = PROJECT_ROOT / "labels" / f"{cohort}_Log2CPMplus1.tsv"
            require_existing_path(truth_path, description=f"Validation_Patient truth for {cohort}")
            load_filtered_subtypes_for_reference(
                cohort,
                load_truth(cohort).columns,
                minimum_tfx=minimum_tfx,
                report_context=cohort,
            )

    if needs_discovery:
        for cohort, label_name in CONFIG_DISCOVERY_COHORTS:
            if not _is_patient_cohort(cohort):
                continue
            resolved_label = label_name or cohort
            subtype_path = require_existing_path(
                PROJECT_ROOT / "labels" / f"{resolved_label}_TFX_Subtype.tsv",
                description=f"Discovery_Patient subtype table for {cohort}",
            )
            reference_index = pd.Index([str(sample_name) for sample_name in load_subtypes(resolved_label).index])
            load_filtered_subtypes_for_reference(
                cohort,
                reference_index,
                minimum_tfx=minimum_tfx,
                label_name=label_name,
                report_context=cohort,
            )
