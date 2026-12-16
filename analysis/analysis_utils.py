
"""Core analysis utilities: data loading, metrics, statistics, and constants."""

from __future__ import annotations

import hashlib
import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from proteus.model import K_GAMMA, Y_MAX

from analysis.estimands import MIN_CORRELATION_N, gene_spearman

__all__ = [
    'benjamini_hochberg',
    'clean_epicseq_sample_names',
    'clean_epicseq_sample_names_wcdt',
    'cohort_summary_table',
    'compute_activity_odds_ratio_off_curve',
    'compute_activity_odds_ratio_on_curve',
    'compute_cox_multivariate',
    'compute_cox_univariate',
    'compute_gene_variance',
    'compute_geneset_score',
    'compute_logrank_p',
    'compute_onoff_confusion',
    'compute_subset_metrics',
    'CRPC_WCDT_COMPLETE_SAMPLES',
    'ensure_dir',
    'exact_lower_quantile',
    'exact_paired_wilcoxon_pvalue',
    'EXPRESSION_CEIL',
    'EXPRESSION_FLOOR',
    'extract_pluvicto_patient_id',
    'format_pval',
    'gene_level_metrics',
    'gene_list_available',
    'GENE_SET_BREAKS',
    'generate_null_predictions',
    'MDN_DRAW_SEED',
    'get_gene_list',
    'gvw_r',
    'load_cv_predictions_proteus_full_from_paths',
    'load_gene_list',
    'load_holdout_predictions_epicseq',
    'load_holdout_predictions_proteus_full',
    'load_palette',
    'load_pdx_truth_for_phs',
    'load_pluvicto_clinical',
    'load_pluvicto_outcomes',
    'load_subtypes',
    'load_truth',
    'long_table_columns',
    'mdn_activity_odds_ratio_wide',
    'mdn_monte_carlo_sample',
    'mdn_on_probability_wide',
    'mdn_pit_values_wide',
    'mdn_quantile_interval_wide',
    'pam50_classify_genefu',
    'parse_phs_sample',
    'PC_PDX_STUDY',
    'print_summary_table',
    'PROJECT_ROOT',
    'proportional_hazards_tests',
    'read_long_matrices',
    'sample_level_metrics',
    'set_table_cache_dir',
    'STANDARD_GENE_SETS',
    'strip_cohort_prefix',
    'VARIANCE_BINS',
    'variance_group_metrics',
]


PROJECT_ROOT = Path(__file__).resolve().parent.parent

_GENE_LISTS: Dict[str, List[str]] = {}
_GENEFU_BRIDGE_CACHE: Optional[Tuple[Any, Any, Any]] = None

# Targeted alias support only. These are not broad synonym expansions; they
# exist to preserve the paper-path scoring behavior for a small number of known
# mismatches between curated gene sets and some expression matrices.
_TARGETED_GENE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "TARP": ("CD3G",),
}


def benjamini_hochberg(p_values: Union[pd.Series, np.ndarray, Sequence[float]]) -> Union[pd.Series, np.ndarray]:
    """Benjamini-Hochberg FDR correction preserving Series index when present."""
    if isinstance(p_values, pd.Series):
        values = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=np.float64)
        index = p_values.index
        is_series = True
    else:
        values = pd.to_numeric(pd.Series(p_values), errors="coerce").to_numpy(dtype=np.float64)
        index = None
        is_series = False

    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    valid_mask = np.isfinite(values)
    if valid_mask.any():
        valid_values = values[valid_mask]
        order = np.argsort(valid_values, kind="mergesort")
        ranked = valid_values[order]
        n_valid = ranked.size
        scale = float(n_valid) / np.arange(1, n_valid + 1, dtype=np.float64)
        adjusted_ranked = np.minimum.accumulate((ranked * scale)[::-1])[::-1]
        adjusted_ranked = np.clip(adjusted_ranked, 0.0, 1.0)
        restored = np.empty_like(adjusted_ranked)
        restored[order] = adjusted_ranked
        adjusted[valid_mask] = restored

    if is_series:
        return pd.Series(adjusted, index=index)
    return adjusted


def exact_paired_wilcoxon_pvalue(
    values_a: np.ndarray,
    values_b: np.ndarray,
) -> float:
    """Return an exact two-sided Wilcoxon signed-rank p-value for paired values."""
    from scipy.stats import rankdata

    paired_a = np.asarray(values_a, dtype=float)
    paired_b = np.asarray(values_b, dtype=float)
    if paired_a.shape != paired_b.shape:
        raise ValueError(
            "Paired Wilcoxon inputs must have identical shapes; "
            f"received {paired_a.shape} and {paired_b.shape}"
        )
    finite_mask = np.isfinite(paired_a) & np.isfinite(paired_b)
    differences = paired_b[finite_mask] - paired_a[finite_mask]
    differences = differences[differences != 0.0]
    if differences.size == 0:
        return 1.0

    # Doubling average ranks makes every tied rank integral, allowing an exact
    # sign-permutation distribution without floating-point comparisons.
    doubled_ranks = np.rint(2.0 * rankdata(np.abs(differences), method="average")).astype(int)
    observed_positive_sum = int(doubled_ranks[differences > 0.0].sum())
    total_rank_sum = int(doubled_ranks.sum())
    observed_statistic = min(observed_positive_sum, total_rank_sum - observed_positive_sum)

    subset_sum_counts: Dict[int, int] = {0: 1}
    for doubled_rank in doubled_ranks:
        updated_counts = dict(subset_sum_counts)
        for rank_sum, count in subset_sum_counts.items():
            signed_rank_sum = rank_sum + int(doubled_rank)
            updated_counts[signed_rank_sum] = updated_counts.get(signed_rank_sum, 0) + count
        subset_sum_counts = updated_counts

    extreme_count = sum(
        count
        for positive_sum, count in subset_sum_counts.items()
        if min(positive_sum, total_rank_sum - positive_sum) <= observed_statistic
    )
    return float(extreme_count / (2 ** differences.size))


def _augment_missing_gene_aliases(expr_df: pd.DataFrame) -> pd.DataFrame:
    """Add a small set of deterministic fallback gene rows when absent.

    The current analysis contract only needs one targeted fallback: if `TARP`
    is absent but `CD3G` is present, expose a synthetic `TARP` row by copying
    `CD3G`. This preserves older scoring expectations without introducing a
    broad alias system that could silently duplicate many genes.
    """
    if expr_df.empty:
        return expr_df.copy()

    augmented = expr_df.copy()
    augmented.index = pd.Index([str(gene_name) for gene_name in augmented.index])
    for target_gene, source_candidates in _TARGETED_GENE_ALIASES.items():
        if target_gene in augmented.index:
            continue
        for source_gene in source_candidates:
            if source_gene in augmented.index:
                augmented.loc[target_gene] = augmented.loc[source_gene]
                break
    return augmented


def _resolve_expression_gene_rows(expr_df: pd.DataFrame, gene_list: Sequence[str]) -> List[str]:
    """Resolve requested gene names against an expression matrix.

    Resolution is exact-name first, then targeted fallback aliases. Returned
    row labels are unique and preserve the requested gene-list order so mean
    gene-set scores remain deterministic.
    """
    resolved_rows: List[str] = []
    seen_rows: set[str] = set()
    available_rows = {str(row_name) for row_name in expr_df.index}

    for requested_gene in gene_list:
        requested_name = str(requested_gene)
        candidate_rows = (requested_name,) + _TARGETED_GENE_ALIASES.get(requested_name, ())
        for candidate_row in candidate_rows:
            if candidate_row in available_rows and candidate_row not in seen_rows:
                resolved_rows.append(candidate_row)
                seen_rows.add(candidate_row)
                break
    return resolved_rows


def load_truth(cohort: str) -> pd.DataFrame:
    """Load truth expression: labels/<cohort>_Log2CPMplus1.tsv → wide DataFrame.

    Returns DataFrame with gene names as index, sample names as columns.
    """
    path = PROJECT_ROOT / "labels" / f"{cohort}_Log2CPMplus1.tsv"
    df = pd.read_csv(path, sep="\t", index_col=0)
    return _augment_missing_gene_aliases(df)


def load_subtypes(cohort: str) -> pd.DataFrame:
    """Load labels/<cohort>_TFX_Subtype.tsv → DataFrame indexed by sample.

    Columns: tfx (float), subtype (str), plus any extras present in the file.
    """
    path = PROJECT_ROOT / "labels" / f"{cohort}_TFX_Subtype.tsv"
    df = pd.read_csv(path, sep="\t")
    df = df.set_index("sample")
    df["tfx"] = pd.to_numeric(df["tfx"], errors="coerce")
    return df


def load_gene_list(name: str) -> List[str]:
    """Load reference/<name>.txt — one gene per line."""
    path = PROJECT_ROOT / "reference" / f"{name}.txt"
    if not path.exists():
        # Try .tsv with first column
        path = PROJECT_ROOT / "reference" / f"{name}.tsv"
        if not path.exists():
            raise FileNotFoundError(f"Gene list not found: {name}")
        df = pd.read_csv(path, sep="\t", header=None)
        return df.iloc[:, 0].astype(str).tolist()
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def load_palette() -> Dict[str, str]:
    """Load reference/palette.tsv → {subtype: hex_color}."""
    path = PROJECT_ROOT / "reference" / "palette.tsv"
    df = pd.read_csv(path, sep="\t", header=None, encoding="mac_roman").dropna()
    return dict(zip(df[0], df[1]))


# ---------------------------------------------------------------------------
# Gene-list registry (commonly used sets)
# ---------------------------------------------------------------------------

def gene_list_available(name: str) -> bool:
    """Check whether a named gene list file exists on disk."""
    if name == "all":
        return True
    txt = PROJECT_ROOT / "reference" / f"{name}.txt"
    tsv = PROJECT_ROOT / "reference" / f"{name}.tsv"
    return txt.exists() or tsv.exists()


def get_gene_list(name: str) -> List[str]:
    """Get a named gene list, loading from disk on first access."""
    if name == "all":
        return []  # sentinel: means no filtering
    if name not in _GENE_LISTS:
        _GENE_LISTS[name] = load_gene_list(name)
    return _GENE_LISTS[name]


STANDARD_GENE_SETS: Dict[str, str] = {
    "PC-Phenotyping": "PC_PhenotypingGenes",
    "Targets_CRPC": "Targets_CRPC",
    "Targets_SCLC": "Targets_SCLC",
    "Targets_BLCA": "Targets_BLCA",
    "PAM50": "PAM50",
    "CCP31": "CCP31",
    "DruggableGenome": "DruggableGenome_Tier1",
    "CancerSurfaceome": "CancerSurfaceome",
    "Housekeeping": "Housekeeping_HumanProteinAtlas",
    "NonHousekeeping": "NonHousekeeping_HumanProteinAtlas",
}

# Gene set breaks: row indices for visual dividers in heatmaps.
# PC-Phenotyping has 3 sub-groups: NEURO I (0-7), NEURO II (8-13), AR (14-21).
GENE_SET_BREAKS: Dict[str, List[int]] = {
    "PC-Phenotyping": [8, 14],
}


# ---------------------------------------------------------------------------
# Sample name alignment helpers
# ---------------------------------------------------------------------------


def strip_cohort_prefix(columns: pd.Index, cohort: str) -> pd.Index:
    """Strip '{cohort}_' prefix from column names when present.

    Truth label files use prefixed sample names (e.g. 'BLCA-RA_15-109')
    while prediction files use bare IDs (e.g. '15-109').  Stripping the
    prefix allows ``pd.Index.intersection`` to find the overlap.
    """
    prefix = f"{cohort}_"
    plen = len(prefix)
    return pd.Index(
        [col[plen:] if col.startswith(prefix) else col for col in columns]
    )


def clean_epicseq_sample_names(columns: pd.Index) -> pd.Index:
    """Normalise EPIC-Seq sample IDs by stripping '_<digits>.cram' suffix.

    EPIC-Seq pivot columns look like '15-109_1107.cram'; Proteus/XGBoost
    predictions (and stripped truth columns) use '15-109'.
    """
    return pd.Index([re.sub(r'_\d+\.cram$', '', str(c)) for c in columns])


def clean_epicseq_sample_names_wcdt(columns: pd.Index) -> pd.Index:
    """Normalise CRPC-WCDT EPIC-Seq sample IDs to match truth column names.

    EPIC-Seq names look like ``DTB-097-Progression-cfDNA_recalibrated``;
    truth labels use ``DTB-097-PRO``.  Mapping:
      - Strip ``(-cfDNA)?_recalibrated`` suffix
      - ``Baseline`` → ``BL``
      - ``Progression`` → ``PRO``
    """
    _TIMEPOINT_MAP = {"Baseline": "BL", "Progression": "PRO"}
    cleaned = []
    for c in columns:
        s = re.sub(r'(-cfDNA)?_recalibrated$', '', str(c))
        for long, short in _TIMEPOINT_MAP.items():
            s = s.replace(f'-{long}', f'-{short}')
        cleaned.append(s)
    return pd.Index(cleaned)


# ---------------------------------------------------------------------------
# Prediction loading — long → wide
# ---------------------------------------------------------------------------

# Directory for pivoted prediction matrices (set by the command line). Parsing
# and pivoting the long prediction tables dominates load time, and every group
# reads the same files, so each (file, columns) pair is pivoted once.
_TABLE_CACHE_DIR: Optional[Path] = None
_TABLE_CACHE_VERSION = "3"


def set_table_cache_dir(path: Optional[Union[str, Path]]) -> None:
    """Cache pivoted prediction matrices under ``path`` (None disables caching)."""
    global _TABLE_CACHE_DIR
    _TABLE_CACHE_DIR = None if path is None else Path(path)


def _pivot_long(genes: pd.Series, samples: pd.Series, values: Dict[str, np.ndarray], path: Path) -> Dict[str, pd.DataFrame]:
    """Genes x samples matrices with both axes sorted, as ``DataFrame.pivot`` returns them."""
    gene_codes, gene_names = pd.factorize(genes, sort=True)
    sample_codes, sample_names = pd.factorize(samples, sort=True)
    if (gene_codes < 0).any() or (sample_codes < 0).any():
        raise ValueError(f"{path} has rows without a gene or sample name.")
    if np.unique(gene_codes.astype(np.int64) * len(sample_names) + sample_codes).size != len(gene_codes):
        raise ValueError(f"{path} repeats a gene-sample pair; predictions must hold one row per pair.")
    matrices = {}
    for name, column in values.items():
        matrix = np.full((len(gene_names), len(sample_names)), np.nan, dtype=np.float64)
        matrix[gene_codes, sample_codes] = column
        matrices[name] = pd.DataFrame(matrix, index=pd.Index(gene_names, name="gene"), columns=pd.Index(sample_names, name="sample"))
    return matrices


# Mixture parameters that give the predictive CDF at zero.
_ZERO_MASS_COLUMNS = ("pi_delta", "pi_normal", "normal_mean", "normal_stdev")


def exact_lower_quantile(
    stored_quantile: np.ndarray, pi_delta: np.ndarray, pi_normal: np.ndarray, normal_mean: np.ndarray, normal_stdev: np.ndarray,
    level: float = 0.05,
) -> np.ndarray:
    """A stored lower quantile with its exact value, zero, wherever the predictive CDF at zero reaches ``level``.

    Prediction files written before the quantile solver returned the boundary
    exactly hold a bisection residue (about 1e-15) there, which puts an RNA
    value of exactly zero outside an interval that starts at zero. The CDF at
    zero is the point mass plus the Normal component's mass below zero.
    """
    from scipy.special import ndtr

    with np.errstate(invalid="ignore", divide="ignore"):
        cdf_at_zero = pi_delta + pi_normal * ndtr(-normal_mean / normal_stdev)
    return np.where(cdf_at_zero >= level, 0.0, stored_quantile)


def _table_cache_file(cache_dir: Path, path: Path, columns: Sequence[str], reader: str) -> Path:
    # A changed input (size or modification time), column set or reader invalidates the cache.
    stat = path.stat()
    key = "|".join([str(path.resolve()), str(stat.st_size), str(stat.st_mtime_ns), ",".join(columns), reader, _TABLE_CACHE_VERSION])
    return cache_dir / "matrices" / f"{hashlib.sha1(key.encode()).hexdigest()}.npz"


def long_table_columns(path: Union[str, Path]) -> List[str]:
    """Column names of a long prediction table."""
    return list(pd.read_csv(path, sep="\t", nrows=0).columns)


def read_long_matrices(
    path: Union[str, Path], columns: Sequence[str], reader: str = "long", cache_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Pivot the requested value columns of a long prediction table to genes x samples.

    ``reader`` is ``long`` (one row per gene and sample, gene in the first
    column, sample in ``sample``) or ``epic`` (EPIC-Seq: several TSS records
    per gene and ``Sample``, averaged after discarding infinite values).
    Every call returns fresh frames, so callers may rename or filter them.
    """
    path = Path(path)
    cache_dir = _TABLE_CACHE_DIR if cache_dir is None else cache_dir
    cached = _table_cache_file(cache_dir, path, columns, reader) if cache_dir is not None else None
    if cached is not None and cached.exists():
        with np.load(cached, allow_pickle=False) as stored:
            genes = pd.Index(stored["genes"], name="gene")
            samples = pd.Index(stored["samples"], name="sample")
            return {name: pd.DataFrame(stored[name], index=genes, columns=samples) for name in columns}

    if reader == "epic":
        table = pd.read_csv(path, sep="\t", usecols=["gene", "Sample", *columns], dtype={"gene": str, "Sample": str})
        for name in columns:
            table[name] = pd.to_numeric(table[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        table = table.groupby(["gene", "Sample"], sort=False)[list(columns)].mean().reset_index()
        matrices = _pivot_long(table["gene"], table["Sample"], {name: table[name].to_numpy() for name in columns}, path)
    elif reader == "long":
        header = long_table_columns(path)
        gene_column = header[0]
        zero_mass_columns = list(_ZERO_MASS_COLUMNS) if "ci_q5" in columns else []
        absent = [name for name in zero_mass_columns if name not in header]
        if absent:
            raise ValueError(
                f"{path} has ci_q5 but not the mixture parameters {absent} needed to set its exact value at zero; "
                "regenerate the predictions with `python -m proteus predict`."
            )
        read_columns = list(dict.fromkeys([*columns, *zero_mass_columns]))
        table = pd.read_csv(
            path, sep="\t", usecols=[gene_column, "sample", *read_columns],
            dtype={gene_column: str, "sample": str, **{name: np.float64 for name in read_columns}},
        )
        values = {name: table[name].to_numpy() for name in columns}
        if zero_mass_columns:
            values["ci_q5"] = exact_lower_quantile(values["ci_q5"], *[table[name].to_numpy() for name in _ZERO_MASS_COLUMNS])
        matrices = _pivot_long(table[gene_column], table["sample"], values, path)
    else:
        raise ValueError(f"Unknown long-table reader {reader!r}.")

    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        first = matrices[columns[0]]
        temporary = cached.with_suffix(".tmp.npz")
        np.savez(
            temporary, genes=first.index.to_numpy(dtype=str), samples=first.columns.to_numpy(dtype=str),
            **{name: matrix.to_numpy() for name, matrix in matrices.items()},
        )
        temporary.replace(cached)
    return matrices


def load_cv_predictions_proteus_full_from_paths(
    fold_prediction_paths: Dict[int, Union[str, Path]],
) -> Dict[str, Any]:
    """Load Proteus CV predictions from an explicit fold→file path mapping."""
    # Column name in TSV → key in result dict
    _OPTIONAL_COLS = {
        "ci_q5": "ci_lo_wide",
        "ci_q95": "ci_hi_wide",
        "pi_delta": "p0_wide",
        "pi_gamma": "pi_gamma_wide",
        "pi_normal": "pi_normal_wide",
        "gamma_beta": "gamma_beta_wide",
        "normal_mean": "normal_mean_wide",
        "normal_stdev": "normal_stdev_wide",
    }

    pred_parts: List[pd.DataFrame] = []
    truth_parts: List[pd.DataFrame] = []
    optional_parts: Dict[str, List[pd.DataFrame]] = {k: [] for k in _OPTIONAL_COLS.values()}
    fold_data: Dict[int, Dict[str, pd.DataFrame]] = {}
    sample_fold: Dict[str, int] = {}

    for fold, path_like in sorted(fold_prediction_paths.items()):
        path = os.fspath(path_like)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing Proteus CV prediction: {path}")

        header = long_table_columns(path)
        present = ["prediction_mean", "truth", *[column for column in _OPTIONAL_COLS if column in header]]
        matrices = read_long_matrices(path, present)

        fold_pred_wide = matrices["prediction_mean"]
        fold_truth_wide = matrices["truth"]
        pred_parts.append(fold_pred_wide)
        truth_parts.append(fold_truth_wide)

        # Per-fold dict
        fd: Dict[str, pd.DataFrame] = {
            "pred_wide": fold_pred_wide,
            "truth_wide": fold_truth_wide,
        }

        for tsv_col, key in _OPTIONAL_COLS.items():
            if tsv_col in matrices:
                w = matrices[tsv_col]
                optional_parts[key].append(w)
                fd[key] = w

        fold_data[fold] = fd

        for sample in fold_pred_wide.columns:
            sample_fold[sample] = fold

    result: Dict[str, Any] = {
        "pred_wide": _merge_wide_folds(pred_parts),
        "truth_wide": _merge_wide_folds(truth_parts),
        "fold_data": fold_data,
        "sample_fold": sample_fold,
    }
    for key, parts in optional_parts.items():
        result[key] = _merge_wide_folds(parts) if parts else None

    if (
        result.get("p0_wide") is not None
        and result.get("pi_gamma_wide") is not None
        and result.get("pi_normal_wide") is not None
    ):
        result["activity_odds_ratio_wide"] = mdn_activity_odds_ratio_wide(
            result["p0_wide"],
            result["pi_gamma_wide"],
            result["pi_normal_wide"],
        )
    else:
        result["activity_odds_ratio_wide"] = None

    required_mdn_keys = (
        "p0_wide",
        "pi_gamma_wide",
        "pi_normal_wide",
        "gamma_beta_wide",
        "normal_mean_wide",
        "normal_stdev_wide",
    )
    if all(result.get(key) is not None for key in required_mdn_keys):
        result["active_confidence_wide"] = mdn_on_probability_wide(
            result["p0_wide"],
            result["pi_gamma_wide"],
            result["pi_normal_wide"],
            result["gamma_beta_wide"],
            result["normal_mean_wide"],
            result["normal_stdev_wide"],
        )
    else:
        result["active_confidence_wide"] = None

    return result


# CRPC-WCDT canonical evaluation set. Only these 13 samples have complete,
# cross-model matched results; every analysis that loads CRPC-WCDT predictions
# is restricted to this set at load time so the n=13 cap propagates naturally.
CRPC_WCDT_COMPLETE_SAMPLES: Tuple[str, ...] = (
    "DTB-097-PRO",
    "DTB-102-PRO",
    "DTB-119-PRO",
    "DTB-149-BL",
    "DTB-156-BL",
    "DTB-183-BL",
    "DTB-205-BL",
    "DTB-210-BL",
    "DTB-214-BL",
    "DTB-216-PRO",
    "DTB-258-BL",
    "DTB-261-BL",
    "DTB-266-BL",
)
_CRPC_WCDT_PATH_TOKEN: str = "CRPC-WCDT"


def _restrict_wcdt_wide_by_path(
    wide: Optional[pd.DataFrame], path: str,
) -> Optional[pd.DataFrame]:
    """Restrict a genes × samples table to the CRPC-WCDT canonical 13 samples.

    Applied only when *path* refers to a CRPC-WCDT prediction file; otherwise
    the table is returned unchanged. Column order follows the canonical list.
    """
    if wide is None or _CRPC_WCDT_PATH_TOKEN not in str(path):
        return wide
    keep = [s for s in CRPC_WCDT_COMPLETE_SAMPLES if s in wide.columns]
    return wide[keep]


def load_holdout_predictions_proteus_full(
    path: str,
) -> Dict[str, Any]:
    """Load a single Proteus holdout/inference TSV with full MDN columns.

    Returns dict with keys:
        ``pred_wide``         — genes × samples point predictions
        ``ci_lo_wide``        — genes × samples lower quantile (or None)
        ``ci_hi_wide``        — genes × samples upper quantile (or None)
        ``p0_wide``           — genes × samples pi_delta (or None)
        ``pi_gamma_wide``     — genes × samples pi_gamma (or None)
        ``pi_normal_wide``    — genes × samples pi_normal (or None)
        ``gamma_beta_wide``   — genes × samples gamma_beta (or None)
        ``normal_mean_wide``  — genes × samples normal_mean (or None)
        ``normal_stdev_wide`` — genes × samples normal_stdev (or None)
        ``activity_odds_ratio_wide`` — genes × samples log2((pi_normal + eps) / (1 - pi_normal + eps)) (or None)
        ``active_confidence_wide`` — genes × samples P(Y >= 2.0) from the raw MDN (or None)
    """
    _OPTIONAL_COLS = {
        "ci_q5": "ci_lo_wide",
        "ci_q95": "ci_hi_wide",
        "pi_delta": "p0_wide",
        "pi_gamma": "pi_gamma_wide",
        "pi_normal": "pi_normal_wide",
        "gamma_beta": "gamma_beta_wide",
        "normal_mean": "normal_mean_wide",
        "normal_stdev": "normal_stdev_wide",
    }
    header = long_table_columns(path)
    matrices = read_long_matrices(path, ["prediction_mean", *[column for column in _OPTIONAL_COLS if column in header]])
    result: Dict[str, Any] = {"pred_wide": matrices["prediction_mean"]}
    for tsv_col, key in _OPTIONAL_COLS.items():
        result[key] = matrices.get(tsv_col)
    if (
        result.get("p0_wide") is not None
        and result.get("pi_gamma_wide") is not None
        and result.get("pi_normal_wide") is not None
    ):
        result["activity_odds_ratio_wide"] = mdn_activity_odds_ratio_wide(
            result["p0_wide"],
            result["pi_gamma_wide"],
            result["pi_normal_wide"],
        )
    else:
        result["activity_odds_ratio_wide"] = None
    required_mdn_keys = (
        "p0_wide",
        "pi_gamma_wide",
        "pi_normal_wide",
        "gamma_beta_wide",
        "normal_mean_wide",
        "normal_stdev_wide",
    )
    if all(result.get(key) is not None for key in required_mdn_keys):
        result["active_confidence_wide"] = mdn_on_probability_wide(
            result["p0_wide"],
            result["pi_gamma_wide"],
            result["pi_normal_wide"],
            result["gamma_beta_wide"],
            result["normal_mean_wide"],
            result["normal_stdev_wide"],
        )
    else:
        result["active_confidence_wide"] = None
    for _key, _table in list(result.items()):
        if isinstance(_table, pd.DataFrame):
            result[_key] = _restrict_wcdt_wide_by_path(_table, path)
    return result


def _merge_wide_folds(parts: List[pd.DataFrame]) -> pd.DataFrame:
    """Merge a list of wide DataFrames (genes × samples) across CV folds.

    Each fold contributes distinct samples, so we outer-join on gene index
    and concat on the sample axis.
    """
    if len(parts) == 1:
        return parts[0]

    # Concat along columns (samples). Genes union across all folds.
    merged = pd.concat(parts, axis=1)
    # If a gene appears in multiple folds for the same sample, keep first.
    merged = merged.loc[:, ~merged.columns.duplicated()]
    return merged


# --------------- Vectorised per-gene / per-sample metrics ------------------


def gene_level_metrics(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    n_workers: Optional[int] = None,
) -> pd.DataFrame:
    """Per-gene Pearson / Spearman / RMSE / MAE across samples.

    Fully vectorised — computes all ~19K genes in a single pass using
    NumPy broadcasting.  No per-gene Python loops or multiprocessing.
    Returns DataFrame indexed by gene name.

    Genes with fewer than ``MIN_CORRELATION_N`` valid truth/prediction
    pairs remain undefined (NaN). Genes with insufficient truth variance
    are excluded (NaN). Genes with sufficient valid pairs and variable
    truth but zero spread in predictions are treated as correlation
    failures and assigned 0.0 so aggregate summaries compare the same
    gene set across models.
    """
    common_genes = truth_wide.index.intersection(pred_wide.index)
    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    tw = truth_wide.loc[common_genes, common_samples]
    pw = pred_wide.loc[common_genes, common_samples]

    T = tw.values.astype(np.float64)  # (G, S)
    P = pw.values.astype(np.float64)

    n_samples = T.shape[1]
    genes = tw.index

    if n_samples < MIN_CORRELATION_N:
        return pd.DataFrame({
            "n": n_samples, "pearson_r": np.nan, "spearman_rho": np.nan,
            "rmse": np.nan, "mae": np.nan, "truth_var": np.nan,
        }, index=genes)

    # ── Pearson r (vectorised) ──
    # Mask NaN: use per-gene valid counts so that samples with NaN for
    # a given gene are excluded from that gene's sums.
    finite_mask = np.isfinite(T) & np.isfinite(P)  # (G, S)
    T_valid = np.where(finite_mask, T, np.nan)
    P_valid = np.where(finite_mask, P, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        truth_variable = np.nanmax(T_valid, axis=1) > np.nanmin(T_valid, axis=1)
        pred_variable = np.nanmax(P_valid, axis=1) > np.nanmin(P_valid, axis=1)
    T_clean = np.where(finite_mask, T, 0.0)
    P_clean = np.where(finite_mask, P, 0.0)
    n_valid = finite_mask.sum(axis=1).astype(np.float64)  # per-gene
    n_valid = np.where(n_valid >= MIN_CORRELATION_N, n_valid, np.nan)
    sufficient_pairs = np.isfinite(n_valid)
    truth_defined = sufficient_pairs & truth_variable
    pred_constant_pair = truth_defined & ~pred_variable
    sum_t = T_clean.sum(axis=1)
    sum_p = P_clean.sum(axis=1)
    sum_tt = (T_clean * T_clean).sum(axis=1)
    sum_pp = (P_clean * P_clean).sum(axis=1)
    sum_tp = (T_clean * P_clean).sum(axis=1)
    num = n_valid * sum_tp - sum_t * sum_p
    den_t = n_valid * sum_tt - sum_t ** 2
    den_p = n_valid * sum_pp - sum_p ** 2
    with np.errstate(invalid="ignore"):
        den = np.sqrt(den_t * den_p)
    with np.errstate(divide="ignore", invalid="ignore"):
        pearson_r = np.where(den > 0, num / den, np.nan)
    pearson_r[pred_constant_pair] = 0.0
    pearson_r[~truth_defined] = np.nan

    # ── Spearman rho (vectorised via NaN-aware ranking) ──
    # Rank each gene's truth/pred across samples, excluding NaN entries
    # so that NaN values don't inflate ranks for valid observations.
    T_masked_sp = T_valid
    P_masked_sp = P_valid
    T_ranked = _rankdata_columns_nan(T_masked_sp.T)  # (S, G)
    P_ranked = _rankdata_columns_nan(P_masked_sp.T)
    # Replace NaN ranks with 0; use per-gene valid count for Pearson-on-ranks
    rank_valid = np.isfinite(T_ranked) & np.isfinite(P_ranked)  # (S, G)
    T_rk = np.where(rank_valid, T_ranked, 0.0)
    P_rk = np.where(rank_valid, P_ranked, 0.0)
    n_rk = rank_valid.sum(axis=0).astype(np.float64)  # per-gene valid count
    n_rk_safe = np.where(n_rk >= MIN_CORRELATION_N, n_rk, np.nan)
    sum_tr = T_rk.sum(axis=0)
    sum_pr = P_rk.sum(axis=0)
    sum_trtr = (T_rk * T_rk).sum(axis=0)
    sum_prpr = (P_rk * P_rk).sum(axis=0)
    sum_trpr = (T_rk * P_rk).sum(axis=0)
    num_s = n_rk_safe * sum_trpr - sum_tr * sum_pr
    den_tr = n_rk_safe * sum_trtr - sum_tr ** 2
    den_pr = n_rk_safe * sum_prpr - sum_pr ** 2
    with np.errstate(invalid="ignore"):
        den_s = np.sqrt(den_tr * den_pr)
    with np.errstate(divide="ignore", invalid="ignore"):
        spearman_rho = np.where(den_s > 0, num_s / den_s, np.nan)
    spearman_rho[pred_constant_pair] = 0.0
    spearman_rho[~truth_defined] = np.nan

    # ── RMSE, MAE, truth variance (vectorised, NaN-safe) ──
    # Genes where all samples are NaN produce empty slices; handle
    # explicitly to avoid RuntimeWarning from nanmean/nanvar.
    any_valid = finite_mask.any(axis=1)  # (G,) — True if gene has ≥1 valid pair
    any_truth = np.isfinite(T).any(axis=1)
    err = P - T  # NaN propagates naturally
    rmse = np.full(T.shape[0], np.nan)
    mae = np.full(T.shape[0], np.nan)
    truth_var = np.full(T.shape[0], np.nan)
    if any_valid.any():
        rmse[any_valid] = np.sqrt(np.nanmean(err[any_valid] ** 2, axis=1))
        mae[any_valid] = np.nanmean(np.abs(err[any_valid]), axis=1)
    if any_truth.any():
        truth_var[any_truth] = np.nanvar(T[any_truth], axis=1, ddof=0)

    return pd.DataFrame({
        "n": n_samples,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "rmse": rmse,
        "mae": mae,
        "truth_var": truth_var,
    }, index=genes)


def sample_level_metrics(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    n_workers: Optional[int] = None,
) -> pd.DataFrame:
    """Per-sample Pearson / Spearman / RMSE / MAE across genes.

    Vectorised — computes all samples in a single pass.
    Returns DataFrame indexed by sample name.
    """
    common_genes = truth_wide.index.intersection(pred_wide.index)
    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    tw = truth_wide.loc[common_genes, common_samples]
    pw = pred_wide.loc[common_genes, common_samples]

    T = tw.values.astype(np.float64)  # (G, S)
    P = pw.values.astype(np.float64)

    n_genes = T.shape[0]
    samples = tw.columns

    if n_genes < MIN_CORRELATION_N:
        return pd.DataFrame({
            "n": n_genes, "pearson_r": np.nan, "spearman_rho": np.nan,
            "rmse": np.nan, "mae": np.nan,
        }, index=samples)

    # ── Pearson r per sample (vectorised along gene axis) ──
    # Mask NaN: use nansum so that genes with NaN in a given sample
    # are excluded from that sample's sums rather than poisoning them.
    finite_mask = np.isfinite(T) & np.isfinite(P)  # (G, S)
    T_valid = np.where(finite_mask, T, np.nan)
    P_valid = np.where(finite_mask, P, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        truth_variable = np.nanmax(T_valid, axis=0) > np.nanmin(T_valid, axis=0)
        pred_variable = np.nanmax(P_valid, axis=0) > np.nanmin(P_valid, axis=0)
    T_clean = np.where(finite_mask, T, 0.0)
    P_clean = np.where(finite_mask, P, 0.0)
    n_valid = finite_mask.sum(axis=0).astype(np.float64)  # per-sample
    n_valid = np.where(n_valid >= MIN_CORRELATION_N, n_valid, np.nan)
    sufficient_pairs = np.isfinite(n_valid)
    truth_defined = sufficient_pairs & truth_variable
    pred_constant_pair = truth_defined & ~pred_variable
    sum_t = (T_clean).sum(axis=0)
    sum_p = (P_clean).sum(axis=0)
    sum_tt = (T_clean * T_clean).sum(axis=0)
    sum_pp = (P_clean * P_clean).sum(axis=0)
    sum_tp = (T_clean * P_clean).sum(axis=0)
    num = n_valid * sum_tp - sum_t * sum_p
    den = np.sqrt((n_valid * sum_tt - sum_t ** 2) * (n_valid * sum_pp - sum_p ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        pearson_r = np.where(den > 0, num / den, np.nan)
    pearson_r[pred_constant_pair] = 0.0
    pearson_r[~truth_defined] = np.nan

    # ── Spearman rho per sample — NaN-aware rank along gene axis ──
    T_masked_sp = T_valid
    P_masked_sp = P_valid
    T_ranked = _rankdata_columns_nan(T_masked_sp)   # (G, S) — rank each column along genes
    P_ranked = _rankdata_columns_nan(P_masked_sp)
    rank_valid = np.isfinite(T_ranked) & np.isfinite(P_ranked)  # (G, S)
    T_rk = np.where(rank_valid, T_ranked, 0.0)
    P_rk = np.where(rank_valid, P_ranked, 0.0)
    n_rk = rank_valid.sum(axis=0).astype(np.float64)  # per-sample valid count
    n_rk_safe = np.where(n_rk >= MIN_CORRELATION_N, n_rk, np.nan)
    sum_tr = T_rk.sum(axis=0)
    sum_pr = P_rk.sum(axis=0)
    sum_trtr = (T_rk * T_rk).sum(axis=0)
    sum_prpr = (P_rk * P_rk).sum(axis=0)
    sum_trpr = (T_rk * P_rk).sum(axis=0)
    num_s = n_rk_safe * sum_trpr - sum_tr * sum_pr
    with np.errstate(invalid="ignore"):
        den_s = np.sqrt((n_rk_safe * sum_trtr - sum_tr ** 2) * (n_rk_safe * sum_prpr - sum_pr ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        spearman_rho = np.where(den_s > 0, num_s / den_s, np.nan)
    spearman_rho[pred_constant_pair] = 0.0
    spearman_rho[~truth_defined] = np.nan

    # ── RMSE, MAE (NaN-safe) ──
    any_valid = finite_mask.any(axis=0)  # (S,) — True if sample has ≥1 valid pair
    err = P - T
    rmse = np.full(T.shape[1], np.nan)
    mae = np.full(T.shape[1], np.nan)
    if any_valid.any():
        rmse[any_valid] = np.sqrt(np.nanmean(err[:, any_valid] ** 2, axis=0))
        mae[any_valid] = np.nanmean(np.abs(err[:, any_valid]), axis=0)

    return pd.DataFrame({
        "n": n_genes,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "rmse": rmse,
        "mae": mae,
    }, index=samples)


# --------------- GVW-r (gene-variance-weighted correlation) ----------------

def compute_gene_variance(truth_wide: pd.DataFrame) -> Dict[str, float]:
    """Per-gene variance from truth across samples → {gene: var}."""
    return truth_wide.var(axis=1, ddof=1).to_dict()


def _rankdata_columns_nan(arr: np.ndarray) -> np.ndarray:
    """Rank each column independently, skipping NaN entries.

    arr : (n_rows, n_cols) — each column is ranked independently.
    Returns same shape with float64 ranks (1-based, ties averaged).
    NaN entries in the input receive NaN ranks (excluded from ranking).
    Only the finite entries within each column participate in ranking.
    """
    from scipy.stats import rankdata as _scipy_rankdata

    result = np.full_like(arr, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(arr)

    # Fast path: no NaN at all — rank everything in one vectorised call
    if finite_mask.all():
        return _scipy_rankdata(arr, axis=0, method='average').astype(np.float64)

    # Per-column ranking of only finite values
    for j in range(arr.shape[1]):
        col_mask = finite_mask[:, j]
        if col_mask.sum() < 2:
            # 0 or 1 finite values — rank is trivially 1 (or leave NaN)
            if col_mask.any():
                result[col_mask, j] = 1.0
            continue
        result[col_mask, j] = _scipy_rankdata(
            arr[col_mask, j], method='average',
        ).astype(np.float64)
    return result


def _gvw_rho_from_wide(
    T: np.ndarray,
    P: np.ndarray,
    w_gene: np.ndarray,
) -> float:
    """Gene-variance-weighted Spearman rho from (G, S) arrays.

    Parameters
    ----------
    T, P : (n_genes, n_samples) truth and prediction arrays.
    w_gene : (n_genes,) per-gene variance weights.

    Each gene's Spearman rho is taken across its finite sample pairs. Genes
    with fewer than ``MIN_CORRELATION_N`` pairs or constant truth are
    excluded; genes with variable truth but a constant prediction contribute
    0.0. The result is the variance-weighted average of per-gene rho values.
    """
    n_genes, n_samples = T.shape
    if n_samples < 2 or n_genes < 1:
        return np.nan

    rho_per_gene = gene_spearman(T, P).rho
    usable = np.isfinite(rho_per_gene) & (w_gene > 0)
    if not usable.any():
        return np.nan

    w = w_gene[usable]
    rho = rho_per_gene[usable]
    return float(np.dot(w, rho) / w.sum())


def _gvw_r_from_wide(
    T: np.ndarray,
    P: np.ndarray,
    w_gene: np.ndarray,
) -> float:
    """Gene-variance-weighted Pearson r from (G, S) arrays.

    Parameters
    ----------
    T, P : (n_genes, n_samples) truth and prediction arrays.
    w_gene : (n_genes,) per-gene variance weights.

    Each gene's Pearson r is taken across its finite sample pairs. Genes
    with fewer than ``MIN_CORRELATION_N`` pairs or zero truth variance are
    excluded; genes with variable truth but no prediction spread contribute
    0.0. The result is the variance-weighted average of per-gene r values.
    """
    n_genes, n_samples = T.shape
    if n_samples < 2 or n_genes < 1:
        return np.nan

    valid = np.isfinite(T) & np.isfinite(P)
    n = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dt = np.where(valid, T - (np.where(valid, T, 0.0).sum(axis=1) / n)[:, None], 0.0)
        dp = np.where(valid, P - (np.where(valid, P, 0.0).sum(axis=1) / n)[:, None], 0.0)
        ss_t = (dt * dt).sum(axis=1)
        denom = np.sqrt(ss_t * (dp * dp).sum(axis=1))
        r_per_gene = (dt * dp).sum(axis=1) / denom
    # The same absolute floors as the per-gene definition: below them a sum of squares is rounding noise.
    r_per_gene = np.where(denom < 1e-12, 0.0, r_per_gene)
    r_per_gene = np.where((n < MIN_CORRELATION_N) | (ss_t < 1e-12), np.nan, r_per_gene)

    usable = np.isfinite(r_per_gene) & (w_gene > 0)
    if not usable.any():
        return np.nan

    w = w_gene[usable]
    r = r_per_gene[usable]
    return float(np.dot(w, r) / w.sum())


def gvw_r(
    truth_flat: np.ndarray,
    pred_flat: np.ndarray,
    genes_flat: np.ndarray,
    var_map: Dict[str, float],
) -> float:
    """Gene-variance-weighted Pearson r (flat-array interface).

    Reshapes into (G, S) arrays and delegates to ``_gvw_r_from_wide``.
    """
    mask = np.isfinite(truth_flat) & np.isfinite(pred_flat)
    t = truth_flat[mask]
    p = pred_flat[mask]
    g = genes_flat[mask]
    if len(t) < MIN_CORRELATION_N:
        return np.nan

    unique_genes = np.unique(g)
    n_genes = len(unique_genes)
    # Build (G, S) arrays — pad with NaN for ragged counts
    gene_to_idx = {ug: i for i, ug in enumerate(unique_genes)}
    max_count = max(np.sum(g == ug) for ug in unique_genes)
    T = np.full((n_genes, max_count), np.nan)
    P = np.full((n_genes, max_count), np.nan)
    counters = np.zeros(n_genes, dtype=int)
    for k in range(len(t)):
        gi = gene_to_idx[g[k]]
        T[gi, counters[gi]] = t[k]
        P[gi, counters[gi]] = p[k]
        counters[gi] += 1
    w_gene = np.array([var_map.get(str(ug), 0.0) for ug in unique_genes],
                      dtype=np.float64)
    return _gvw_r_from_wide(T, P, w_gene)


# --------------- Variance-group breakdown ----------------------------------

VARIANCE_BINS = {"low": (0.0, 1.0), "medium": (1.0, 3.0), "high": (3.0, np.inf)}

# Expression bounds (log2(CPM+1) scale)
EXPRESSION_FLOOR = 0.0
EXPRESSION_CEIL = 19.93  # log2(10^6 + 1)


def variance_group_metrics(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    var_map: Optional[Dict[str, float]] = None,
    gene_met: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute per-gene Pearson/Spearman broken down by variance group.

    Returns summary DataFrame with rows = variance groups.
    """
    if var_map is None:
        var_map = compute_gene_variance(truth_wide)

    if gene_met is None:
        gene_met = gene_level_metrics(truth_wide, pred_wide)
    gene_met["variance"] = gene_met.index.map(lambda g: var_map.get(g, 0.0))

    rows = []
    for grp, (lo, hi) in VARIANCE_BINS.items():
        sub = gene_met[(gene_met["variance"] >= lo) & (gene_met["variance"] < hi)]
        rows.append({
            "group": grp,
            "n_genes": len(sub),
            "mean_pearson_r": sub["pearson_r"].mean(),
            "median_pearson_r": sub["pearson_r"].median(),
            "mean_spearman_rho": sub["spearman_rho"].mean(),
            "median_spearman_rho": sub["spearman_rho"].median(),
            "mean_rmse": sub["rmse"].mean(),
        })
    rows.append({
        "group": "all",
        "n_genes": len(gene_met),
        "mean_pearson_r": gene_met["pearson_r"].mean(),
        "median_pearson_r": gene_met["pearson_r"].median(),
        "mean_spearman_rho": gene_met["spearman_rho"].mean(),
        "median_spearman_rho": gene_met["spearman_rho"].median(),
        "mean_rmse": gene_met["rmse"].mean(),
    })
    return pd.DataFrame(rows)


# --------------- Cohort summary table (the big printable table) ------------

def cohort_summary_table(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    label: str = "",
    n_workers: Optional[int] = None,
    var_map: Optional[Dict[str, float]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Compute the full cohort summary metrics dict.

    Includes: GVW-r, GVW-rho, mean/median gene-level r/rho,
    mean/median transcriptome-level r/rho.

    Parameters
    ----------
    var_map : optional pre-computed gene variance dict.  When supplied the
        GVW metrics and variance-group breakdowns use these weights.
        When *None*, variance is computed from the truth–prediction
        intersection (only samples visible to the model contribute).
    """
    common_genes = truth_wide.index.intersection(pred_wide.index)
    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    tw = truth_wide.loc[common_genes, common_samples]
    pw = pred_wide.loc[common_genes, common_samples]

    if var_map is None:
        var_map = compute_gene_variance(tw)

    # GVW metrics via wide-format vectorised helpers (no flattening)
    T_arr = tw.values.astype(np.float64)
    P_arr = pw.values.astype(np.float64)
    w_gene = np.array([var_map.get(g, 0.0) for g in common_genes], dtype=np.float64)
    if verbose:
        print(f"    GVW ...", end=" ", flush=True)
    gvw_r_val = _gvw_r_from_wide(T_arr, P_arr, w_gene)
    gvw_rho_val = _gvw_rho_from_wide(T_arr, P_arr, w_gene)

    if verbose:
        print("gene metrics ...", end=" ", flush=True)
    gene_met = gene_level_metrics(tw, pw, n_workers=n_workers)
    if verbose:
        print("sample metrics ...", end=" ", flush=True)
    sample_met = sample_level_metrics(tw, pw, n_workers=n_workers)
    if verbose:
        print("done", flush=True)

    # Suppress benign "Mean of empty slice" from pandas .mean() on
    # columns that may be all-NaN (e.g. constant genes with 5 HO samples).
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice",
                                category=RuntimeWarning)
        return {
            "label": label,
            "n_genes": len(gene_met),
            "n_samples": len(sample_met),
            "gvw_r": gvw_r_val,
            "gvw_rho": gvw_rho_val,
            "mean_gene_r": gene_met["pearson_r"].mean(),
            "median_gene_r": gene_met["pearson_r"].median(),
            "mean_gene_rho": gene_met["spearman_rho"].mean(),
            "median_gene_rho": gene_met["spearman_rho"].median(),
            "mean_transcriptome_r": sample_met["pearson_r"].mean(),
            "median_transcriptome_r": sample_met["pearson_r"].median(),
            "mean_transcriptome_rho": sample_met["spearman_rho"].mean(),
            "median_transcriptome_rho": sample_met["spearman_rho"].median(),
            "mean_gene_rmse": gene_met["rmse"].mean(),
            "mean_sample_rmse": sample_met["rmse"].mean(),
            "_gene_metrics": gene_met,
            "_sample_metrics": sample_met,
        }


def print_summary_table(summaries: List[Dict[str, Any]]) -> None:
    """Pretty-print a list of cohort_summary_table() results."""
    label_width = 28
    header = (
        f"{'Label':<{label_width}s} {'n_g':>6s} {'n_s':>5s} "
        f"{'GVW-r':>7s} {'GVW-ρ':>7s} "
        f"{'μ_g_r':>7s} {'M_g_r':>7s} {'μ_g_ρ':>7s} {'M_g_ρ':>7s} "
        f"{'μ_t_r':>7s} {'M_t_r':>7s} {'μ_t_ρ':>7s} {'M_t_ρ':>7s}"
    )
    print(header)
    print("-" * len(header))

    def _print_summary_row(summary: Dict[str, Any]) -> None:
        print(
            f"{summary['label']:<{label_width}s} {summary['n_genes']:>6d} {summary['n_samples']:>5d} "
            f"{summary['gvw_r']:>7.4f} {summary['gvw_rho']:>7.4f} "
            f"{summary['mean_gene_r']:>7.4f} {summary['median_gene_r']:>7.4f} "
            f"{summary['mean_gene_rho']:>7.4f} {summary['median_gene_rho']:>7.4f} "
            f"{summary['mean_transcriptome_r']:>7.4f} {summary['median_transcriptome_r']:>7.4f} "
            f"{summary['mean_transcriptome_rho']:>7.4f} {summary['median_transcriptome_rho']:>7.4f}"
        )

    for s in summaries:
        _print_summary_row(s)
        median_summary = s.get("_median_point_summary")
        if isinstance(median_summary, dict):
            _print_summary_row(median_summary)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def format_pval(pval: float) -> str:
    if np.isnan(pval):
        return "p = NaN"
    if pval < 1e-10:
        return "p < 1e-10"
    exponent = int(np.floor(np.log10(pval)))
    mantissa = pval / 10 ** exponent
    if exponent < -2 or exponent > 2:
        return f"p = {mantissa:.2f}e{exponent}"
    return f"p = {pval:.3g}"


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def ensure_dir(path: str) -> str:
    """Create directory if it doesn't exist. Returns path."""
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# PHS Benchmarking — PDX truth and EPIC-Seq loaders
# ---------------------------------------------------------------------------

# Prediction PDX names that differ from truth label column names.
_PDX_NAME_MAP: Dict[str, str] = {
    "DIVE_CDX172": "DIVE_CDX17",
}


def parse_phs_sample(sample: str) -> Dict[str, str]:
    """Parse a PHS sample name into components.

    Format: ``PHS_{PDX}-{HD}_{coverage}x_{TFx}_merge``

    Returns dict with keys: pdx, hd, coverage, tfx.
    """
    m = re.match(r'^PHS_(.+)-(KP\w+)_(\d+x)_(TF[\d.]+)_merge$', sample)
    if m is None:
        raise ValueError(f"Cannot parse PHS sample name: {sample}")
    return {
        "pdx": m.group(1), "hd": m.group(2),
        "coverage": m.group(3), "tfx": m.group(4),
    }


def load_pdx_truth_for_phs(samples: Sequence[str]) -> pd.DataFrame:
    """Build truth (genes x samples) for PHS samples from PDX expression labels.

    Each PHS sample's truth is the pure PDX tumor expression looked up from
    ``labels/PC-PDX_Log2CPMplus1.tsv`` and ``labels/SCLC-PDX_Log2CPMplus1.tsv``.
    """
    pc_pdx = pd.read_csv(
        PROJECT_ROOT / "labels" / "PC-PDX_Log2CPMplus1.tsv", sep="\t", index_col=0,
    )
    sclc_pdx = pd.read_csv(
        PROJECT_ROOT / "labels" / "SCLC-PDX_Log2CPMplus1.tsv", sep="\t", index_col=0,
    )
    all_genes = pc_pdx.index.union(sclc_pdx.index)
    pdx_pool = pd.concat(
        [pc_pdx.reindex(all_genes), sclc_pdx.reindex(all_genes)], axis=1,
    )

    cols: Dict[str, pd.Series] = {}
    for sample in samples:
        info = parse_phs_sample(sample)
        truth_name = _PDX_NAME_MAP.get(info["pdx"], info["pdx"])
        if truth_name not in pdx_pool.columns:
            raise ValueError(
                f"PDX '{info['pdx']}' (mapped -> '{truth_name}') not in truth labels. "
                f"Available: {sorted(pdx_pool.columns.tolist())}"
            )
        cols[sample] = pdx_pool[truth_name]

    return pd.DataFrame(cols)


def load_holdout_predictions_epicseq(
    path: str,
    score_cols: Sequence[str],
    cache_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Load EPIC-Seq long-format TSV and pivot each score to wide (genes x samples).

    Reads the file once, replaces Inf/-Inf with NaN, aggregates multiple
    TSS IDs per gene (mean), and pivots each requested score column.

    NDR (nucleosome depletion ratio) is inverted at load time because it is
    expected to be inversely correlated with expression: higher NDR ⇒ more
    open chromatin ⇒ higher expression, but the raw score is a *depletion*
    ratio so the sign must be flipped for comparison with log₂(CPM+1).

    Returns dict mapping score_col -> wide DataFrame.
    """
    result = read_long_matrices(path, list(score_cols), reader="epic", cache_dir=cache_dir)
    # NDR is inversely correlated with expression: flip its sign.
    for col in score_cols:
        if col == "NDR_relative_2k":
            result[col] = -result[col]
        result[col].columns.name = "Sample"
    return result


def generate_null_predictions(
    truth_wide: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Null model: shuffle sample values independently within each gene (row).

    For each gene, the expression values across samples are permuted,
    destroying per-gene cross-sample correlations.  This is the correct
    null for per-gene Spearman rho (shuffling within columns instead
    would preserve per-gene structure and produce a bimodal null).
    """
    rng = np.random.default_rng(seed)
    shuffled = truth_wide.copy()
    arr = shuffled.values  # (G, S)
    for g in range(arr.shape[0]):
        row = arr[g]
        finite = np.isfinite(row)
        finite_vals = row[finite].copy()
        rng.shuffle(finite_vals)
        row[finite] = finite_vals
    return shuffled


# Keep these analysis-side MDN constants aligned with the stored model outputs.
# Sourced from the single shared constant so it can never drift from the model.
_MDN_GAMMA_SHAPE = K_GAMMA
_AOR_EPSILON = 1e-6


def _mdn_on_probability(
    p0_flat: np.ndarray,
    pi_gamma_flat: np.ndarray,
    pi_normal_flat: np.ndarray,
    gamma_beta_flat: np.ndarray,
    normal_mean_flat: np.ndarray,
    normal_stdev_flat: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Compute P(Y >= threshold) from the Proteus hurdle-gamma-normal MDN."""
    from scipy.special import erf, gammainc

    beta = np.clip(gamma_beta_flat.astype(np.float64), 1e-12, None)
    sigma = np.clip(normal_stdev_flat.astype(np.float64), 1e-12, None)
    gamma_cdf = gammainc(_MDN_GAMMA_SHAPE, beta * max(threshold, 0.0))
    normal_cdf = 0.5 * (1.0 + erf((threshold - normal_mean_flat) / (sigma * np.sqrt(2.0))))
    cdf_zero = 1.0 if threshold >= 0.0 else 0.0
    cdf = (
        p0_flat.astype(np.float64) * cdf_zero
        + pi_gamma_flat.astype(np.float64) * gamma_cdf
        + pi_normal_flat.astype(np.float64) * normal_cdf
    )
    return np.clip(1.0 - cdf, 0.0, 1.0)


def _mdn_activity_odds_ratio(
    p0_flat: np.ndarray,
    pi_gamma_flat: np.ndarray,
    pi_normal_flat: np.ndarray,
    *,
    epsilon: float = _AOR_EPSILON,
) -> np.ndarray:
    """Compute log2((pi_normal + eps) / (1 - pi_normal + eps)).

    The MDN mixture weights should sum to 1, so the off mass is represented by
    ``1 - pi_normal`` rather than recomputing ``pi_delta + pi_gamma``.
    """
    del p0_flat, pi_gamma_flat

    normal_mass = np.clip(pi_normal_flat.astype(np.float64), 0.0, 1.0)
    off_mass = np.clip(1.0 - normal_mass, 0.0, 1.0)
    numerator = normal_mass + float(epsilon)
    denominator = off_mass + float(epsilon)
    return np.log2(numerator / denominator)


def _dedupe_wide_axes(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicated row/column labels from a wide genes x samples matrix.

    Gene-set selections can repeat the same gene label, which materializes
    duplicate rows after ``.loc[...]`` even when the source matrix itself is
    unique. MDN alignment helpers operate on one value per gene-sample pair,
    so they collapse duplicate labels to the first occurrence.
    """
    deduped = df
    if deduped.index.has_duplicates:
        deduped = deduped.loc[~deduped.index.duplicated(keep="first")]
    if deduped.columns.has_duplicates:
        deduped = deduped.loc[:, ~deduped.columns.duplicated(keep="first")]
    return deduped


def mdn_on_probability_wide(
    p0_wide: pd.DataFrame,
    pi_gamma_wide: pd.DataFrame,
    pi_normal_wide: pd.DataFrame,
    gamma_beta_wide: pd.DataFrame,
    normal_mean_wide: pd.DataFrame,
    normal_stdev_wide: pd.DataFrame,
    *,
    threshold: float = 2.0,
) -> pd.DataFrame:
    """Compute genes x samples P(Y >= threshold) from the raw MDN outputs."""
    p0_wide = _dedupe_wide_axes(p0_wide)
    pi_gamma_wide = _dedupe_wide_axes(pi_gamma_wide)
    pi_normal_wide = _dedupe_wide_axes(pi_normal_wide)
    gamma_beta_wide = _dedupe_wide_axes(gamma_beta_wide)
    normal_mean_wide = _dedupe_wide_axes(normal_mean_wide)
    normal_stdev_wide = _dedupe_wide_axes(normal_stdev_wide)

    common_genes = (
        p0_wide.index
        .intersection(pi_gamma_wide.index)
        .intersection(pi_normal_wide.index)
        .intersection(gamma_beta_wide.index)
        .intersection(normal_mean_wide.index)
        .intersection(normal_stdev_wide.index)
    )
    common_samples = (
        p0_wide.columns
        .intersection(pi_gamma_wide.columns)
        .intersection(pi_normal_wide.columns)
        .intersection(gamma_beta_wide.columns)
        .intersection(normal_mean_wide.columns)
        .intersection(normal_stdev_wide.columns)
    )
    if len(common_genes) == 0 or len(common_samples) == 0:
        return pd.DataFrame(index=common_genes, columns=common_samples, dtype=np.float64)

    p_on_flat = _mdn_on_probability(
        p0_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
        pi_gamma_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
        pi_normal_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
        gamma_beta_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
        normal_mean_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
        normal_stdev_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
        threshold,
    )
    p_on = p_on_flat.reshape(len(common_genes), len(common_samples))
    return pd.DataFrame(p_on, index=common_genes, columns=common_samples)


def mdn_activity_odds_ratio_wide(
    p0_wide: pd.DataFrame,
    pi_gamma_wide: pd.DataFrame,
    pi_normal_wide: pd.DataFrame,
) -> pd.DataFrame:
    """Compute genes x samples activity odds ratio from MDN mixture weights."""
    p0_wide = _dedupe_wide_axes(p0_wide)
    pi_gamma_wide = _dedupe_wide_axes(pi_gamma_wide)
    pi_normal_wide = _dedupe_wide_axes(pi_normal_wide)

    common_genes = (
        p0_wide.index
        .intersection(pi_gamma_wide.index)
        .intersection(pi_normal_wide.index)
    )
    common_samples = (
        p0_wide.columns
        .intersection(pi_gamma_wide.columns)
        .intersection(pi_normal_wide.columns)
    )
    if len(common_genes) == 0 or len(common_samples) == 0:
        return pd.DataFrame(index=common_genes, columns=common_samples, dtype=np.float64)

    aor_flat = _mdn_activity_odds_ratio(
        p0_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
        pi_gamma_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
        pi_normal_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel(),
    )
    aor = aor_flat.reshape(len(common_genes), len(common_samples))
    return pd.DataFrame(aor, index=common_genes, columns=common_samples)


def mdn_pit_values_wide(
    truth_wide: pd.DataFrame,
    pi_delta: pd.DataFrame,
    pi_gamma: pd.DataFrame,
    pi_normal: pd.DataFrame,
    gamma_beta: pd.DataFrame,
    normal_mean: pd.DataFrame,
    normal_stdev: pd.DataFrame,
    *,
    random_seed: int = 0,
) -> np.ndarray:
    """Compute randomized PIT values from the hurdle-gamma-normal MDN.

    Because the MDN contains a point mass at zero, this uses randomized PIT
    at the jump: for observations with y = 0, returns a value sampled
    uniformly on [F(y-), F(y)].  All randomness is seeded deterministically.
    """
    from scipy.special import erf, gammainc

    common_genes = (
        truth_wide.index.intersection(pi_delta.index)
        .intersection(pi_gamma.index)
        .intersection(pi_normal.index)
        .intersection(gamma_beta.index)
        .intersection(normal_mean.index)
        .intersection(normal_stdev.index)
    )
    common_samples = (
        truth_wide.columns.intersection(pi_delta.columns)
        .intersection(pi_gamma.columns)
        .intersection(pi_normal.columns)
        .intersection(gamma_beta.columns)
        .intersection(normal_mean.columns)
        .intersection(normal_stdev.columns)
    )
    if len(common_genes) == 0 or len(common_samples) == 0:
        return np.asarray([], dtype=np.float64)

    truth_arr = truth_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64)
    p0_arr = pi_delta.loc[common_genes, common_samples].to_numpy(dtype=np.float64)
    pg_arr = pi_gamma.loc[common_genes, common_samples].to_numpy(dtype=np.float64)
    pn_arr = pi_normal.loc[common_genes, common_samples].to_numpy(dtype=np.float64)
    beta_arr = gamma_beta.loc[common_genes, common_samples].to_numpy(dtype=np.float64)
    mu_arr = normal_mean.loc[common_genes, common_samples].to_numpy(dtype=np.float64)
    sigma_arr = normal_stdev.loc[common_genes, common_samples].to_numpy(dtype=np.float64)

    prob_sum = p0_arr + pg_arr + pn_arr
    valid = (
        np.isfinite(truth_arr)
        & np.isfinite(p0_arr)
        & np.isfinite(pg_arr)
        & np.isfinite(pn_arr)
        & np.isfinite(beta_arr)
        & np.isfinite(mu_arr)
        & np.isfinite(sigma_arr)
        & (prob_sum > 0.0)
    )
    if int(valid.sum()) == 0:
        return np.asarray([], dtype=np.float64)

    truth_flat = truth_arr[valid]
    p0_flat = p0_arr[valid] / prob_sum[valid]
    pg_flat = pg_arr[valid] / prob_sum[valid]
    pn_flat = pn_arr[valid] / prob_sum[valid]
    beta_flat = np.clip(beta_arr[valid], 1e-12, None)
    mu_flat = mu_arr[valid]
    sigma_flat = np.clip(sigma_arr[valid], 1e-12, None)

    gamma_cdf = gammainc(_MDN_GAMMA_SHAPE, beta_flat * np.maximum(truth_flat, 0.0))
    normal_cdf = 0.5 * (1.0 + erf((truth_flat - mu_flat) / (sigma_flat * np.sqrt(2.0))))
    cdf_right = (
        p0_flat * (truth_flat >= 0.0).astype(np.float64)
        + pg_flat * gamma_cdf
        + pn_flat * normal_cdf
    )

    zero_mask = np.isclose(truth_flat, 0.0, atol=1e-12)
    pit = cdf_right.copy()
    if bool(zero_mask.any()):
        cdf_left = (
            pg_flat[zero_mask] * 0.0
            + pn_flat[zero_mask] * normal_cdf[zero_mask]
        )
        rng = np.random.default_rng(random_seed)
        u = rng.uniform(size=int(zero_mask.sum()))
        pit[zero_mask] = cdf_left + u * (cdf_right[zero_mask] - cdf_left)

    return np.clip(pit, 0.0, 1.0)


def compute_subset_metrics(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    n_workers: Optional[int] = None,
    var_map: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute the benchmark metrics on an aligned (truth, pred) pair.

    Parameters
    ----------
    var_map : optional pre-computed gene variance dict.  When supplied,
        GVW metrics use these weights.  When *None*, variance is computed
        from the truth–prediction intersection (only samples visible to
        the model contribute).

    Returns dict with:
      sample_rho  : np.ndarray of per-sample transcriptome-wide Spearman rho
      mean_gene_rho  : float
      median_gene_rho: float
      gvw_rho        : float
      rmse           : float (mean across genes of per-gene RMSE)
      mean_top10pct_gene_rho : float (mean Spearman rho in top 10% most variable genes)
      gene_rho_array : np.ndarray of per-gene Spearman rho
      n_genes_rho_ge070 : int (genes with Spearman rho >= 0.70)
    """
    empty = {
        "sample_rho": np.array([]),
        "mean_gene_rho": np.nan,
        "median_gene_rho": np.nan,
        "gvw_rho": np.nan,
        "rmse": np.nan,
        "mean_top10pct_gene_rho": np.nan,
        "gene_rho_array": np.array([]),
        "gene_rho_genes": np.array([], dtype=object),
        "top10pct_gene_rho_array": np.array([]),
        "n_genes_rho_ge070": 0,
    }

    common_genes = truth_wide.index.intersection(pred_wide.index)
    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    tw = truth_wide.loc[common_genes, common_samples]
    pw = pred_wide.loc[common_genes, common_samples]

    if len(common_samples) < MIN_CORRELATION_N or len(common_genes) < MIN_CORRELATION_N:
        return empty

    # Suppress benign warnings from np.nanmean / np.nanpercentile on
    # all-NaN slices (the NaN result is the desired outcome).
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice",
                                category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="All-NaN slice encountered",
                                category=RuntimeWarning)

        if var_map is None:
            var_map = compute_gene_variance(tw)

        T_arr = tw.values.astype(np.float64)
        P_arr = pw.values.astype(np.float64)

        # Per-gene valid pair count; exclude genes with < MIN_CORRELATION_N valid samples
        n_valid_per_gene = (np.isfinite(T_arr) & np.isfinite(P_arr)).sum(axis=1)
        usable_genes = n_valid_per_gene >= MIN_CORRELATION_N

        # Fully-vectorised gene-level and sample-level metrics
        gmet = gene_level_metrics(tw, pw)
        smet = sample_level_metrics(tw, pw)

        # Filter gene rho to genes with >= 5 valid samples
        gene_rho_raw = gmet["spearman_rho"].values.copy()
        gene_rho_raw[~usable_genes] = np.nan
        gene_rho_s = pd.Series(gene_rho_raw, index=common_genes).dropna()
        gene_rho = gene_rho_s.values
        sample_rho = smet["spearman_rho"].dropna().values

        # GVW-rho: weighted average of per-gene rho (no Python loop —
        # reuses the vectorised rho from gene_level_metrics above)
        w_gene = np.array([var_map.get(g, 0.0) for g in common_genes],
                          dtype=np.float64)
        gvw_ok = np.isfinite(gene_rho_raw) & (w_gene > 0)
        gvw_rho_val = (float(np.dot(w_gene[gvw_ok], gene_rho_raw[gvw_ok])
                             / w_gene[gvw_ok].sum())
                       if gvw_ok.any() else np.nan)

        # Mean Spearman rho in the top 10% most variable genes
        gene_vars = pd.Series(
            {g: var_map.get(g, 0.0) for g in common_genes[usable_genes]})
        n_top = max(1, int(np.ceil(len(gene_vars) * 0.10)))
        top_genes = gene_vars.nlargest(n_top).index
        top_rho_vals = gene_rho_s.reindex(top_genes).dropna().values
        mean_top10 = float(np.nanmean(top_rho_vals)) if len(top_rho_vals) else np.nan

        # RMSE: mean across usable genes only
        gene_rmse = gmet["rmse"].values.copy()
        gene_rmse[~usable_genes] = np.nan
        rmse_val = float(np.nanmean(gene_rmse))

        result: Dict[str, Any] = {
            "sample_rho": sample_rho,
            "mean_gene_rho": float(np.nanmean(gene_rho)) if len(gene_rho) else np.nan,
            "median_gene_rho": float(np.nanmedian(gene_rho)) if len(gene_rho) else np.nan,
            "gvw_rho": gvw_rho_val,
            "rmse": rmse_val,
            "mean_top10pct_gene_rho": mean_top10,
            "gene_rho_array": gene_rho,
            "gene_rho_genes": gene_rho_s.index.values,
            "top10pct_gene_rho_array": top_rho_vals,
            "n_genes_rho_ge070": int((gene_rho >= 0.70).sum()) if len(gene_rho) else 0,
        }

    return result


# ---------------------------------------------------------------------------
# Study-defined sample sets (BTS / PHT / PHS)
# ---------------------------------------------------------------------------

# The 25 PC-PDX samples in the study: 20 CV/development + 5 holdout
_PC_PDX_CV = [
    "LuCaP_145-1", "LuCaP_189-4", "LuCaP_70CR", "LuCaP_96",       # F1
    "LuCaP_173-1", "LuCaP_136CR", "LuCaP_167CR", "LuCaP_170-3",   # F2
    "LuCaP_208-4", "LuCaP_147CR", "LuCaP_78", "LuCaP_96CR",       # F3
    "LuCaP_145-2", "LuCaP_141", "LuCaP_35", "LuCaP_70",           # F4
    "LuCaP_49", "LuCaP_35CR", "LuCaP_58", "LuCaP_176",            # F5
]
_PC_PDX_HO = ["LuCaP_136", "LuCaP_167", "LuCaP_176CR", "LuCaP_92", "LuCaP_93"]
PC_PDX_STUDY = sorted(_PC_PDX_CV + _PC_PDX_HO)


# ---------------------------------------------------------------------------
# Interval coverage evaluation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Risk coverage curve computation (on/off gene calling)
# ---------------------------------------------------------------------------

_ONOFF_THRESHOLD_DEFAULT = 2.0  # log2(CPM+1) on/off boundary


def compute_activity_odds_ratio_on_curve(
    truth_flat: np.ndarray,
    activity_odds_ratio_flat: np.ndarray,
    *,
    threshold: float = _ONOFF_THRESHOLD_DEFAULT,
    target_ppv: float = 0.90,
) -> Dict[str, Any]:
    """Sweep upper AOR thresholds for ON calling against truth."""
    valid = np.isfinite(truth_flat) & np.isfinite(activity_odds_ratio_flat)
    t = truth_flat[valid]
    aor = activity_odds_ratio_flat[valid].astype(np.float64)
    n_total = len(t)
    if n_total == 0:
        return {
            "threshold": np.array([], dtype=np.float64),
            "coverage": np.array([], dtype=np.float64),
            "ppv": np.array([], dtype=np.float64),
            "fdr": np.array([], dtype=np.float64),
            "n_predicted_on": np.array([], dtype=np.int64),
            "selected_threshold": float("nan"),
            "selected_coverage": float("nan"),
            "selected_ppv": float("nan"),
            "selected_fdr": float("nan"),
            "selected_n_predicted_on": 0,
            "target_ppv": float(target_ppv),
            "target_met": False,
            "n_total": 0,
            "n_true_on": 0,
        }

    y_true = (t >= threshold).astype(np.int64)
    order = np.argsort(-aor, kind="mergesort")
    aor_sorted = aor[order]
    y_sorted = y_true[order]

    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    last_idx = np.flatnonzero(np.r_[aor_sorted[1:] != aor_sorted[:-1], True])
    thresholds = aor_sorted[last_idx]
    tp = tp_cum[last_idx].astype(np.float64)
    fp = fp_cum[last_idx].astype(np.float64)
    n_predicted_on = (tp + fp).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ppv = np.divide(tp, n_predicted_on, out=np.full_like(tp, np.nan), where=n_predicted_on > 0)
    fdr = 1.0 - ppv
    coverage = n_predicted_on.astype(np.float64) / float(n_total)

    meets_target = np.isfinite(ppv) & (ppv >= float(target_ppv)) & (n_predicted_on > 0)
    if meets_target.any():
        selected_idx = int(np.flatnonzero(meets_target)[-1])
        target_met = True
    else:
        valid_ppv = np.isfinite(ppv) & (n_predicted_on > 0)
        if valid_ppv.any():
            best_ppv = float(np.nanmax(ppv[valid_ppv]))
            selected_idx = int(np.flatnonzero(valid_ppv & np.isclose(ppv, best_ppv))[-1])
        else:
            selected_idx = 0
        target_met = False

    return {
        "threshold": thresholds.astype(np.float64),
        "coverage": coverage.astype(np.float64),
        "ppv": ppv.astype(np.float64),
        "fdr": fdr.astype(np.float64),
        "n_predicted_on": n_predicted_on,
        "selected_threshold": float(thresholds[selected_idx]),
        "selected_coverage": float(coverage[selected_idx]),
        "selected_ppv": float(ppv[selected_idx]),
        "selected_fdr": float(fdr[selected_idx]),
        "selected_n_predicted_on": int(n_predicted_on[selected_idx]),
        "target_ppv": float(target_ppv),
        "target_met": bool(target_met),
        "n_total": int(n_total),
        "n_true_on": int(y_true.sum()),
    }


def compute_activity_odds_ratio_off_curve(
    truth_flat: np.ndarray,
    activity_odds_ratio_flat: np.ndarray,
    *,
    threshold: float = _ONOFF_THRESHOLD_DEFAULT,
    target_npv: float = 0.90,
) -> Dict[str, Any]:
    """Sweep lower AOR thresholds for OFF calling against truth."""
    valid = np.isfinite(truth_flat) & np.isfinite(activity_odds_ratio_flat)
    t = truth_flat[valid]
    aor = activity_odds_ratio_flat[valid].astype(np.float64)
    n_total = len(t)
    if n_total == 0:
        return {
            "threshold": np.array([], dtype=np.float64),
            "coverage": np.array([], dtype=np.float64),
            "npv": np.array([], dtype=np.float64),
            "for": np.array([], dtype=np.float64),
            "n_predicted_off": np.array([], dtype=np.int64),
            "selected_threshold": float("nan"),
            "selected_coverage": float("nan"),
            "selected_npv": float("nan"),
            "selected_for": float("nan"),
            "selected_n_predicted_off": 0,
            "target_npv": float(target_npv),
            "target_met": False,
            "n_total": 0,
            "n_true_off": 0,
        }

    truth_off = (t < threshold).astype(np.int64)
    order = np.argsort(aor, kind="mergesort")
    aor_sorted = aor[order]
    truth_off_sorted = truth_off[order]

    tn_cum = np.cumsum(truth_off_sorted == 1)
    fn_cum = np.cumsum(truth_off_sorted == 0)
    last_idx = np.flatnonzero(np.r_[aor_sorted[1:] != aor_sorted[:-1], True])
    thresholds = aor_sorted[last_idx]
    tn = tn_cum[last_idx].astype(np.float64)
    fn = fn_cum[last_idx].astype(np.float64)
    n_predicted_off = (tn + fn).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        npv = np.divide(tn, n_predicted_off, out=np.full_like(tn, np.nan), where=n_predicted_off > 0)
    false_omission_rate = 1.0 - npv
    coverage = n_predicted_off.astype(np.float64) / float(n_total)

    meets_target = np.isfinite(npv) & (npv >= float(target_npv)) & (n_predicted_off > 0)
    if meets_target.any():
        selected_idx = int(np.flatnonzero(meets_target)[-1])
        target_met = True
    else:
        valid_npv = np.isfinite(npv) & (n_predicted_off > 0)
        if valid_npv.any():
            best_npv = float(np.nanmax(npv[valid_npv]))
            selected_idx = int(np.flatnonzero(valid_npv & np.isclose(npv, best_npv))[-1])
        else:
            selected_idx = 0
        target_met = False

    return {
        "threshold": thresholds.astype(np.float64),
        "coverage": coverage.astype(np.float64),
        "npv": npv.astype(np.float64),
        "for": false_omission_rate.astype(np.float64),
        "n_predicted_off": n_predicted_off,
        "selected_threshold": float(thresholds[selected_idx]),
        "selected_coverage": float(coverage[selected_idx]),
        "selected_npv": float(npv[selected_idx]),
        "selected_for": float(false_omission_rate[selected_idx]),
        "selected_n_predicted_off": int(n_predicted_off[selected_idx]),
        "target_npv": float(target_npv),
        "target_met": bool(target_met),
        "n_total": int(n_total),
        "n_true_off": int(truth_off.sum()),
    }


# ---------------------------------------------------------------------------
# On/off confusion summary (3-way: ON / OFF / INDETERMINATE)
# ---------------------------------------------------------------------------

def _rate(numerator: int, denominator: int) -> float:
    """Proportion that is undefined (NaN), not zero, when its denominator is empty."""
    return numerator / denominator if denominator > 0 else float("nan")


def compute_onoff_confusion(
    truth_flat: np.ndarray,
    pred_flat: np.ndarray,
    activity_odds_ratio_flat: Optional[np.ndarray] = None,
    lower_threshold: Optional[float] = None,
    upper_threshold: Optional[float] = None,
    threshold: float = _ONOFF_THRESHOLD_DEFAULT,
    prediction_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """On/off confusion of a prediction against truth, with optional abstention.

    Truth is ON at or above ``threshold``. Without an activity odds ratio
    every pair is called: ON where the prediction reaches ``threshold``, or
    ``prediction_threshold`` for a score that is not on the scale of the
    truth. With an activity odds ratio and its two thresholds, a pair is
    called ON above ``upper_threshold``, OFF below ``lower_threshold`` and is
    indeterminate between them.

    Returns counts (``n_total``, ``n_truth_on``, ``n_truth_off``, ``n_on``,
    ``n_off``, ``n_indet``, ``tp``, ``fp``, ``tn``, ``fn``) and, over the
    called pairs, ``accuracy``, ``ppv``, ``npv``, ``fpr``, ``fnr`` and
    ``sensitivity`` (undefined with an empty denominator), with ``coverage``
    the called fraction. Only ``n_total`` (0) is returned when no pair is finite.
    """
    gated = (
        activity_odds_ratio_flat is not None and lower_threshold is not None and upper_threshold is not None
        and np.isfinite(lower_threshold) and np.isfinite(upper_threshold)
    )
    valid = np.isfinite(truth_flat) & np.isfinite(pred_flat)
    if activity_odds_ratio_flat is not None:
        valid &= np.isfinite(activity_odds_ratio_flat)
    n_total = int(valid.sum())
    if n_total == 0:
        return {"n_total": 0}
    truth_on = truth_flat[valid] >= threshold
    if gated:
        odds = activity_odds_ratio_flat[valid].astype(np.float64)
        call_on, call_off = odds > float(upper_threshold), odds < float(lower_threshold)
    else:
        call_on = pred_flat[valid] >= (threshold if prediction_threshold is None else prediction_threshold)
        call_off = ~call_on
    tp, fp = int((call_on & truth_on).sum()), int((call_on & ~truth_on).sum())
    tn, fn = int((call_off & ~truth_on).sum()), int((call_off & truth_on).sum())
    n_called = tp + fp + tn + fn
    return {
        "n_total": n_total, "n_truth_on": int(truth_on.sum()), "n_truth_off": int((~truth_on).sum()),
        "n_on": int(call_on.sum()), "n_off": int(call_off.sum()), "n_indet": n_total - n_called,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": _rate(tp + tn, n_called), "ppv": _rate(tp, tp + fp), "npv": _rate(tn, tn + fn),
        "fpr": _rate(fp, fp + tn), "fnr": _rate(fn, fn + tp), "sensitivity": _rate(tp, tp + fn),
        "coverage": _rate(n_called, n_total),
    }


# ---------------------------------------------------------------------------
# PAM50 centroid classifier (Parker et al. 2009, JCO 27:1160-1167)
# ---------------------------------------------------------------------------


_PAM50_LABEL_MAP: Dict[str, str] = {
    "Basal": "Basal",
    "Basal-like": "Basal",
    "HER2": "HER2",
    "HER2-enriched": "HER2",
    "Her2": "HER2",
    "LumA": "LumA",
    "Luminal A": "LumA",
    "LumB": "LumB",
    "Luminal B": "LumB",
    "Normal": "Normal",
    "Normal-like": "Normal",
}

_PAM50_GENEFU_MODEL_NAMES: Tuple[str, ...] = (
    "pam50.scale",
)


def _normalize_pam50_label(label: Any) -> str:
    """Normalize genefu PAM50 labels to the repo's display convention."""
    return _PAM50_LABEL_MAP.get(str(label), str(label))


def _load_genefu_bridge() -> Tuple[Any, Any, Any]:
    """Load the R bridge that wraps genefu PAM50 classification."""
    global _GENEFU_BRIDGE_CACHE
    if _GENEFU_BRIDGE_CACHE is not None:
        return _GENEFU_BRIDGE_CACHE

    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter

    ro.r(
        """
                proteus_load_genefu <- function() {
                    if ("genefu" %in% loadedNamespaces()) {
                        return(invisible(TRUE))
                    }

                    withCallingHandlers(
                        loadNamespace("genefu"),
                        warning = function(w) {
                            msg <- conditionMessage(w)
                            if (grepl("replacing previous import.*logsumexp.*when loading 'genefu'", msg)) {
                                invokeRestart("muffleWarning")
                            }
                        }
                    )

                    invisible(TRUE)
                }

        genefu_pam50_classify <- function(expr_df, model_name) {
                    proteus_load_genefu()

          data(list = model_name, package = 'genefu', envir = environment())
          sbt.model <- get(model_name, envir = environment())

          expr_matrix <- as.matrix(expr_df)
          common_probes <- intersect(rownames(expr_matrix), sbt.model$centroids.map$probe)
          if (length(common_probes) < 10) {
            return(data.frame())
          }

          expr_sub <- expr_matrix[common_probes, , drop = FALSE]
          data_sub <- t(expr_sub)
          model_map <- sbt.model$centroids.map[match(common_probes, sbt.model$centroids.map$probe), , drop = FALSE]
          annot <- data.frame(EntrezGene.ID = model_map$EntrezGene.ID, row.names = common_probes)

          pred <- genefu::intrinsic.cluster.predict(
            sbt.model = sbt.model,
            data = data_sub,
            annot = annot,
            do.mapping = FALSE,
            do.prediction.strength = FALSE,
            verbose = FALSE
          )

          out <- data.frame(
            sample = rownames(data_sub),
            predicted_subtype = as.character(pred$subtype),
            stringsAsFactors = FALSE,
            row.names = rownames(data_sub)
          )

          if (!is.null(pred$cor)) {
            cor_df <- as.data.frame(pred$cor)
            cor_df <- cor_df[rownames(data_sub), , drop = FALSE]
            colnames(cor_df) <- paste0('corr_', colnames(cor_df))
            out <- cbind(out, cor_df)
          }
          if (!is.null(pred$subtype.proba)) {
            proba_df <- as.data.frame(pred$subtype.proba)
            proba_df <- proba_df[rownames(data_sub), , drop = FALSE]
            colnames(proba_df) <- paste0('proba_', colnames(proba_df))
            out <- cbind(out, proba_df)
          }

          rownames(out) <- NULL
          out
        }
        """
    )
    _GENEFU_BRIDGE_CACHE = (ro, pandas2ri, localconverter)
    return _GENEFU_BRIDGE_CACHE


def _pam50_classify_single_genefu(
    expr_df: pd.DataFrame,
    *,
    model_name: str,
    bridge: Optional[Tuple[Any, Any, Any]] = None,
) -> pd.DataFrame:
    """Classify one expression matrix with one genefu PAM50 model variant."""
    ro, pandas2ri, localconverter = _load_genefu_bridge() if bridge is None else bridge
    converter = ro.default_converter + pandas2ri.converter
    with localconverter(converter):
        r_expr = ro.conversion.get_conversion().py2rpy(expr_df)
        result_r = ro.globalenv["genefu_pam50_classify"](r_expr, model_name)
        result = ro.conversion.get_conversion().rpy2py(result_r)

    result_df = pd.DataFrame(result)
    if result_df.empty:
        return result_df

    result_df["predicted_subtype"] = result_df["predicted_subtype"].map(_normalize_pam50_label)
    rename_map = {
        column: column.replace("Her2", "HER2")
        for column in result_df.columns
        if "Her2" in column
    }
    if rename_map:
        result_df = result_df.rename(columns=rename_map)
    return result_df


def pam50_classify_genefu(
    expr_df: pd.DataFrame,
    *,
    model_names: Sequence[str] = _PAM50_GENEFU_MODEL_NAMES,
) -> Dict[str, pd.DataFrame]:
    """Classify samples with each requested genefu PAM50 model variant."""
    bridge = _load_genefu_bridge()
    results: Dict[str, pd.DataFrame] = {}
    for model_name in model_names:
        results[model_name] = _pam50_classify_single_genefu(
            expr_df,
            model_name=model_name,
            bridge=bridge,
        )
    return results


# ---------------------------------------------------------------------------
# Pluvicto clinical data loaders
# ---------------------------------------------------------------------------

def extract_pluvicto_patient_id(sample_name: str) -> str:
    """Extract patient ID from a Pluvicto sample name.

    ``FH0084_E_C1`` → ``FH0084``.  Splits on ``_E_`` or ``_S_`` and
    returns the prefix.
    """
    for sep in ("_E_", "_S_"):
        if sep in sample_name:
            return sample_name.split(sep)[0]
    return sample_name


def load_pluvicto_outcomes() -> pd.DataFrame:
    """Load reference/CRPC-Pluvicto_outcomes.csv → DataFrame indexed by Sample_ID."""
    path = PROJECT_ROOT / "reference" / "CRPC-Pluvicto_outcomes.csv"
    df = pd.read_csv(path)
    df = df.set_index("Sample_ID")
    # Coerce NA strings to NaN for numeric columns
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_pluvicto_clinical() -> pd.DataFrame:
    """Load reference/CRPC-Pluvicto_baseline-clinical.csv → DataFrame indexed by Sample_ID.

    Handles ``>60`` and ``N/A`` string values by coercing to NaN.
    """
    path = PROJECT_ROOT / "reference" / "CRPC-Pluvicto_baseline-clinical.csv"
    df = pd.read_csv(path, na_values=["N/A", "NA", ""])
    df = df.set_index("Sample_ID")
    for col in df.columns:
        df[col] = df[col].apply(
            lambda v: np.nan if isinstance(v, str) and v.startswith(">") else v
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def compute_geneset_score(
    expr_df: pd.DataFrame,
    gene_list: List[str],
) -> pd.Series:
    """Mean expression of *gene_list* genes for each sample.

    Parameters
    ----------
    expr_df : pd.DataFrame
        Genes × samples expression matrix.
    gene_list : list of str
        Gene symbols to average.

    Returns
    -------
    pd.Series
        Per-sample mean expression score, indexed by sample name.
    """
    if expr_df.empty:
        return pd.Series(index=expr_df.columns, dtype=float)

    augmented_expr = _augment_missing_gene_aliases(expr_df)
    present = _resolve_expression_gene_rows(augmented_expr, gene_list)
    if not present:
        return pd.Series(index=augmented_expr.columns, dtype=float)

    gene_frame = augmented_expr.loc[present]
    gene_frame = gene_frame.loc[~gene_frame.isna().any(axis=1)]
    if gene_frame.empty:
        return pd.Series(index=augmented_expr.columns, dtype=float)

    return gene_frame.mean(axis=0)


def compute_cox_univariate(
    time: pd.Series,
    event: pd.Series,
    covariates_df: pd.DataFrame,
) -> pd.DataFrame:
    """Fit univariate Cox PH for each column in *covariates_df*.

    Parameters
    ----------
    time : pd.Series
        Survival time.
    event : pd.Series
        Event indicator (1 = event, 0 = censored).
    covariates_df : pd.DataFrame
        One column per covariate, rows aligned with *time* / *event*.

    Returns
    -------
    pd.DataFrame
        Rows = covariates, columns include ``HR``, ``HR_lo``, ``HR_hi``, ``p``,
        ``n``, ``n_events``, and proportional-hazards diagnostic ``ph_p``.
    """
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test

    results = []
    for col in covariates_df.columns:
        cph_df = pd.DataFrame({
            "T": time.values,
            "E": event.values,
            col: covariates_df[col].values,
        }).dropna()
        if cph_df.shape[0] < 10 or cph_df["E"].sum() < 3:
            results.append({
                "variable": col, "HR": np.nan, "HR_lo": np.nan,
                "HR_hi": np.nan, "p": np.nan,
                "n": int(cph_df.shape[0]), "n_events": int(cph_df["E"].sum()),
                "ph_p": np.nan,
            })
            continue
        # Standardise covariate to unit variance for comparable HRs
        std = cph_df[col].std()
        if std < 1e-12:
            results.append({
                "variable": col, "HR": np.nan, "HR_lo": np.nan,
                "HR_hi": np.nan, "p": np.nan,
                "n": int(cph_df.shape[0]), "n_events": int(cph_df["E"].sum()),
                "ph_p": np.nan,
            })
            continue
        cph_df[col] = cph_df[col] / std

        cph = CoxPHFitter()
        cph.fit(cph_df, duration_col="T", event_col="E")
        summary = cph.summary
        ph_test = proportional_hazard_test(cph, cph_df, time_transform="rank")
        ph_summary = ph_test.summary
        ph_p = float(ph_summary.loc[col, "p"]) if col in ph_summary.index else np.nan
        results.append({
            "variable": col,
            "HR": float(summary.loc[col, "exp(coef)"]),
            "HR_lo": float(summary.loc[col, "exp(coef) lower 95%"]),
            "HR_hi": float(summary.loc[col, "exp(coef) upper 95%"]),
            "p": float(summary.loc[col, "p"]),
            "n": int(cph_df.shape[0]),
            "n_events": int(cph_df["E"].sum()),
            "ph_p": ph_p,
        })
    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df["q_value"] = benjamini_hochberg(result_df["p"])
    return result_df


def proportional_hazards_tests(fitter: Any, frame: pd.DataFrame, duration: str = "T") -> Dict[str, float]:
    """Grambsch-Therneau tests of proportional hazards on rank-transformed time.

    Returns one P value per model term and ``global`` for the joint test
    (chi-square with as many degrees of freedom as terms). The smallest
    term-specific P value is not a global test and is not returned as one.
    """
    from scipy import stats

    residuals = fitter.compute_residuals(frame, kind="scaled_schoenfeld")
    terms = list(fitter.params_.index)
    # Time is ranked among event times, as in survival::cox.zph and lifelines; censored times carry no residual.
    ranks = stats.rankdata(frame.loc[residuals.index, duration])
    centred = ranks - ranks.mean()
    score = centred @ residuals[terms].to_numpy()
    variance = fitter.variance_matrix_.loc[terms, terms].to_numpy()
    scale = len(residuals) * float((centred ** 2).sum())
    tests = {term: float(stats.chi2.sf(score[index] ** 2 / (variance[index, index] * scale), 1)) for index, term in enumerate(terms)}
    tests["global"] = float(stats.chi2.sf(float(score @ np.linalg.solve(variance, score)) / scale, len(terms)))
    return tests


def compute_cox_multivariate(
    time: pd.Series,
    event: pd.Series,
    covariates_df: pd.DataFrame,
    adjust_for: pd.Series,
    adjust_name: str = "TFx",
) -> pd.DataFrame:
    """Fit multivariate Cox PH for each column in *covariates_df*.

    Each model includes the target covariate plus a shared adjustment term.
    For the Pluvicto survival workflow that adjustment term is TFx, which the
    user explicitly requested to preserve outside the limma path.

    Parameters
    ----------
    time : pd.Series
        Survival time.
    event : pd.Series
        Event indicator (1 = event, 0 = censored).
    covariates_df : pd.DataFrame
        One column per covariate, rows aligned with *time* / *event*.
    adjust_for : pd.Series
        Confounding covariate included in every fit.
    adjust_name : str
        Column name for the adjustment variable.

    Returns
    -------
    pd.DataFrame
        Rows = covariates, columns include ``HR``, ``HR_lo``, ``HR_hi``, ``p``,
        ``n``, ``n_events``, and proportional-hazards diagnostics: ``ph_p`` and
        ``ph_adjust_p`` for the two terms, ``ph_global_p`` for the joint
        Grambsch-Therneau test of the model, and ``ph_min_p``, the smaller of
        the two term tests (a screening aid, not a global test). ``q_value``
        is Benjamini-Hochberg across all rows of *covariates_df*.
    """
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test

    results = []
    for col in covariates_df.columns:
        if col == adjust_name:
            continue
        cph_df = pd.DataFrame({
            "T": time.values,
            "E": event.values,
            col: covariates_df[col].values,
            adjust_name: adjust_for.values,
        }).dropna()
        if cph_df.shape[0] < 10 or cph_df["E"].sum() < 3:
            results.append({
                "variable": col,
                "HR": np.nan,
                "HR_lo": np.nan,
                "HR_hi": np.nan,
                "p": np.nan,
                "n": int(cph_df.shape[0]),
                "n_events": int(cph_df["E"].sum()),
                "ph_p": np.nan,
                "ph_adjust_p": np.nan,
                "ph_global_p": np.nan,
                "ph_min_p": np.nan,
            })
            continue

        # Standardize both terms so hazard ratios remain comparable across
        # biomarkers while keeping the TFx-adjusted survival path numerically
        # stable when one term has a narrow range.
        for covariate_name in (col, adjust_name):
            std = cph_df[covariate_name].std()
            if std < 1e-12:
                cph_df[covariate_name] = 0.0
            else:
                cph_df[covariate_name] = cph_df[covariate_name] / std

        cph = CoxPHFitter()
        cph.fit(cph_df, duration_col="T", event_col="E")
        summary = cph.summary
        ph_test = proportional_hazard_test(cph, cph_df, time_transform="rank")
        ph_summary = ph_test.summary
        ph_p = float(ph_summary.loc[col, "p"]) if col in ph_summary.index else np.nan
        ph_adjust_p = (
            float(ph_summary.loc[adjust_name, "p"])
            if adjust_name in ph_summary.index else np.nan
        )
        ph_min_p = float(pd.to_numeric(ph_summary["p"], errors="coerce").min())
        # A covariate without spread is fitted as a constant; the joint test then has no defined variance.
        constant_term = bool((cph_df[[col, adjust_name]].std() == 0).any())
        ph_global_p = np.nan if constant_term else proportional_hazards_tests(cph, cph_df)["global"]
        results.append({
            "variable": col,
            "HR": float(summary.loc[col, "exp(coef)"]),
            "HR_lo": float(summary.loc[col, "exp(coef) lower 95%"]),
            "HR_hi": float(summary.loc[col, "exp(coef) upper 95%"]),
            "p": float(summary.loc[col, "p"]),
            "n": int(cph_df.shape[0]),
            "n_events": int(cph_df["E"].sum()),
            "ph_p": ph_p,
            "ph_adjust_p": ph_adjust_p,
            "ph_global_p": ph_global_p,
            "ph_min_p": ph_min_p,
        })
    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df["q_value"] = benjamini_hochberg(result_df["p"])
    return result_df


def compute_logrank_p(
    time_lo: pd.Series,
    event_lo: pd.Series,
    time_hi: pd.Series,
    event_hi: pd.Series,
) -> float:
    """Return the two-group log-rank p-value for exploratory KM plots."""
    from lifelines.statistics import logrank_test

    return float(
        logrank_test(
            time_lo.values.astype(float),
            time_hi.values.astype(float),
            event_observed_A=event_lo.values.astype(int),
            event_observed_B=event_hi.values.astype(int),
        ).p_value
    )


# ---------------------------------------------------------------------------
# MDN Monte Carlo sampling
# ---------------------------------------------------------------------------

# The mixture's fixed gamma shape and label ceiling come from the model itself.
_K_GAMMA = K_GAMMA
_Y_MAX = Y_MAX


# Seed of the expression draws behind score intervals; fixed so that reruns reproduce them.
MDN_DRAW_SEED = 42


def mdn_monte_carlo_sample(
    pi_delta: pd.DataFrame,
    pi_gamma: pd.DataFrame,
    pi_normal: pd.DataFrame,
    gamma_beta: pd.DataFrame,
    normal_mean: pd.DataFrame,
    normal_stdev: pd.DataFrame,
    M: int = 100,
    seed: int = 42,
) -> List[pd.DataFrame]:
    """Draw *M* independent expression matrices from the MDN posterior.

    Each input is a genes x samples wide DataFrame sharing the same index
    (gene names) and columns (sample names).

    Returns a list of *M* DataFrames, each genes x samples, where each
    element is an independent draw from the 3-component mixture
    (hurdle at 0, Gamma(k=0.75, beta), Normal(mu, sigma^2)),
    clamped to [0, Y_MAX].
    """
    genes = pi_delta.index
    samples = pi_delta.columns
    G, S = len(genes), len(samples)

    # Convert to numpy arrays (G, S)
    pd_arr = pi_delta.values.astype(np.float64)
    pg_arr = pi_gamma.values.astype(np.float64)
    pn_arr = pi_normal.values.astype(np.float64)
    gb_arr = gamma_beta.values.astype(np.float64)
    nm_arr = normal_mean.values.astype(np.float64)
    ns_arr = normal_stdev.values.astype(np.float64)

    rng = np.random.default_rng(seed)
    draws: List[pd.DataFrame] = []

    for m in range(M):
        # Draw component indices: 0=hurdle, 1=gamma, 2=normal
        u = rng.random((G, S))
        cum_delta = pd_arr
        cum_gamma = cum_delta + pg_arr
        comp = np.where(u < cum_delta, 0, np.where(u < cum_gamma, 1, 2))

        # Gamma: shape=K_GAMMA, scale=1/beta (numpy uses scale, not rate)
        gamma_scale = np.where(gb_arr > 0, 1.0 / gb_arr, 1.0)
        gamma_draw = rng.gamma(shape=_K_GAMMA, scale=gamma_scale, size=(G, S))

        # Normal
        normal_draw = rng.normal(loc=nm_arr, scale=np.maximum(ns_arr, 1e-8),
                                 size=(G, S))

        # Assemble: hurdle -> 0, gamma -> gamma_draw, normal -> normal_draw
        x = np.where(comp == 0, 0.0,
                      np.where(comp == 1, gamma_draw, normal_draw))
        x = np.clip(x, 0.0, _Y_MAX)

        draws.append(pd.DataFrame(x, index=genes, columns=samples))

    return draws


def mdn_quantile_interval_wide(
    pi_delta: pd.DataFrame,
    pi_gamma: pd.DataFrame,
    pi_normal: pd.DataFrame,
    gamma_beta: pd.DataFrame,
    normal_mean: pd.DataFrame,
    normal_stdev: pd.DataFrame,
    quantiles: Tuple[float, float] = (0.25, 0.75),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute wide lower/upper MDN quantile surfaces from stored mixture params."""
    import torch

    from proteus.model import mixture_quantile

    if len(quantiles) != 2:
        raise ValueError("quantiles must contain exactly two probability levels")

    pi_delta = _dedupe_wide_axes(pi_delta)
    pi_gamma = _dedupe_wide_axes(pi_gamma)
    pi_normal = _dedupe_wide_axes(pi_normal)
    gamma_beta = _dedupe_wide_axes(gamma_beta)
    normal_mean = _dedupe_wide_axes(normal_mean)
    normal_stdev = _dedupe_wide_axes(normal_stdev)

    genes = (
        pi_delta.index
        .intersection(pi_gamma.index)
        .intersection(pi_normal.index)
        .intersection(gamma_beta.index)
        .intersection(normal_mean.index)
        .intersection(normal_stdev.index)
    )
    samples = (
        pi_delta.columns
        .intersection(pi_gamma.columns)
        .intersection(pi_normal.columns)
        .intersection(gamma_beta.columns)
        .intersection(normal_mean.columns)
        .intersection(normal_stdev.columns)
    )
    if len(genes) == 0 or len(samples) == 0:
        empty = pd.DataFrame(index=genes, columns=samples, dtype=np.float64)
        return empty.copy(), empty

    p0_arr = pi_delta.reindex(index=genes, columns=samples).values.astype(np.float64)
    pg_arr = pi_gamma.reindex(index=genes, columns=samples).values.astype(np.float64)
    pn_arr = pi_normal.reindex(index=genes, columns=samples).values.astype(np.float64)
    beta_arr = gamma_beta.reindex(index=genes, columns=samples).values.astype(np.float64)
    mu_arr = normal_mean.reindex(index=genes, columns=samples).values.astype(np.float64)
    sigma_arr = normal_stdev.reindex(index=genes, columns=samples).values.astype(np.float64)

    lo_arr = np.full(p0_arr.shape, np.nan, dtype=np.float64)
    hi_arr = np.full(p0_arr.shape, np.nan, dtype=np.float64)

    p0_flat = p0_arr.reshape(-1)
    pg_flat = pg_arr.reshape(-1)
    pn_flat = pn_arr.reshape(-1)
    beta_flat = beta_arr.reshape(-1)
    mu_flat = mu_arr.reshape(-1)
    sigma_flat = sigma_arr.reshape(-1)

    prob_sum = p0_flat + pg_flat + pn_flat
    valid_flat = (
        np.isfinite(p0_flat)
        & np.isfinite(pg_flat)
        & np.isfinite(pn_flat)
        & np.isfinite(beta_flat)
        & np.isfinite(mu_flat)
        & np.isfinite(sigma_flat)
        & (prob_sum > 0.0)
    )

    if valid_flat.any():
        probs = np.stack([p0_flat[valid_flat], pg_flat[valid_flat], pn_flat[valid_flat]], axis=1)
        probs /= probs.sum(axis=1, keepdims=True)

        mdn_params = {
            "log_pi": torch.from_numpy(np.log(np.clip(probs, 1e-12, None))).float(),
            "gamma_beta": torch.from_numpy(np.clip(beta_flat[valid_flat], 1e-12, None)).float().unsqueeze(-1),
            "normal_mu": torch.from_numpy(mu_flat[valid_flat]).float().unsqueeze(-1),
            "normal_sigma": torch.from_numpy(np.clip(sigma_flat[valid_flat], 1e-12, None)).float().unsqueeze(-1),
        }
        # The median surface asks for the same level twice; each distinct level is solved once.
        levels = tuple(dict.fromkeys(quantiles))
        solved = mixture_quantile(mdn_params, quantiles=levels).cpu().numpy()
        q = solved[:, [levels.index(level) for level in quantiles]]

        lo_flat = lo_arr.reshape(-1)
        hi_flat = hi_arr.reshape(-1)
        lo_flat[valid_flat] = q[:, 0]
        hi_flat[valid_flat] = q[:, 1]

    return (
        pd.DataFrame(lo_arr, index=genes, columns=samples),
        pd.DataFrame(hi_arr, index=genes, columns=samples),
    )
