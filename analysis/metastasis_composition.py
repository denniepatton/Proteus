"""CRPC-RA: how the tissue composition of sampled metastases relates to cfDNA prediction agreement."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    compute_gene_variance,
    ensure_dir,
    format_pval,
    MDN_DRAW_SEED,
    MIN_CORRELATION_N,
)
from analysis.program_scores import SHORTLIST_MIN_SIZE, ranking_universe, score_expression, score_predictions
from analysis.common import maybe, require_existing_path
from analysis.crpc_ra import (
    CRPC_RA_BOOTSTRAP_RESAMPLES,
    CRPC_RA_COMPOSITION_ORDER,
    CRPC_RA_METS_ANALYSIS_DIRNAME,
    CRPC_RA_METS_EXCLUDED_SAMPLES,
    CRPC_RA_METS_EXPRESSION_PATH,
    CRPC_RA_METS_METADATA_PATH,
    CRPC_RA_PERMUTATION_RESAMPLES,
    CRPC_RA_SHORTLIST_DISPLAY,
)
from analysis.differential_expression import load_shortlist_sets
from analysis.oof_diagnostics import generic_correlation_values, truth_pred_correlation_values
from analysis.plot_utils import seeded_strip_jitter

__all__ = ['run_crpc_ra_metastasis_composition_analysis']


def _crpc_ra_safe_token(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_").lower()


def _crpc_ra_patient_id_from_validation_sample(sample_name: Any) -> Optional[str]:
    match = re.search(r"(\d{2}-\d{3})$", str(sample_name).strip())
    return match.group(1) if match else None


def _parse_crpc_ra_met_column(column_name: Any) -> Optional[Dict[str, str]]:
    match = re.match(r"^(?P<patient_id>\d{2}-\d{3})(?P<lesion>[A-Za-z0-9]+)_(?P<tissue>.+)$", str(column_name).strip())
    if match is None:
        return None
    tissue_label = _normalize_crpc_ra_tissue_label(match.group("tissue"))
    return {
        "patient_id": match.group("patient_id"),
        "lesion_code": match.group("lesion"),
        "tissue_label": tissue_label,
        "tissue_bucket": _crpc_ra_tissue_bucket(tissue_label),
    }


def _normalize_crpc_ra_tissue_label(tissue_label: Any) -> str:
    cleaned = str(tissue_label).strip().upper().replace(" ", "_").replace("-", "_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned


def _crpc_ra_tissue_bucket(tissue_label: Any) -> str:
    label = _normalize_crpc_ra_tissue_label(tissue_label)
    if label == "LN" or label.endswith("_LN") or label.startswith("LN_"):
        return "LN"
    if any(token in label for token in ("LIVER", "HEPATIC")):
        return "LIVER"
    if any(token in label for token in ("BONE", "RIB", "SCAPULA", "SPINAL")):
        return "BONE"
    if "ADRENAL" in label:
        return "ADRENAL"
    if any(token in label for token in ("LUNG", "PLEURAL")):
        return "LUNG_PLEURAL"
    if "PANCREAS" in label:
        return "PANCREAS"
    if "BLADDER" in label:
        return "BLADDER"
    if "PROSTATE" in label:
        return "PROSTATE"
    if "SPLEEN" in label:
        return "SPLEEN"
    if "BRAIN" in label:
        return "BRAIN"
    if any(token in label for token in (
        "OMENTUM",
        "PERITONE",
        "DIAPHRAGM",
        "MESENTERIC",
        "ABDOMINAL",
        "PELVIC",
        "FASCIA",
        "CHEST_WALL",
        "FAT",
        "MEDIASTINUM",
        "MEDIASTINAL",
        "PERIHEPATIC",
        "PERIESOPHAGEAL",
        "POSTERIOR",
        "SOFT_TISSUE",
        "SKIN",
    )):
        return "SOFT_OTHER"
    return label


def _crpc_ra_is_visceral_bucket(bucket: str) -> bool:
    return bucket in {
        "LIVER",
        "LUNG_PLEURAL",
        "ADRENAL",
        "PANCREAS",
        "BLADDER",
        "SPLEEN",
        "BRAIN",
        "PROSTATE",
    }


def _parse_crpc_ra_distribution_counts(distribution: Any) -> Dict[str, int]:
    if pd.isna(distribution):
        return {}
    counts: Dict[str, int] = {}
    raw_distribution = str(distribution).strip().strip('"')
    if not raw_distribution:
        return counts
    for piece in raw_distribution.split(","):
        part = piece.strip().strip('"')
        if not part:
            continue
        match = re.match(r"(?P<count>\d+)\s+(?P<tissue>.+)", part)
        if match is None:
            continue
        tissue_label = _normalize_crpc_ra_tissue_label(match.group("tissue"))
        counts[tissue_label] = counts.get(tissue_label, 0) + int(match.group("count"))
    return counts


def _crpc_ra_entropy_from_counts(counts: Dict[str, int]) -> float:
    total = float(sum(counts.values()))
    if total <= 0.0:
        return 0.0
    fractions = np.asarray([count / total for count in counts.values() if count > 0], dtype=np.float64)
    if len(fractions) == 0:
        return 0.0
    return float(-np.sum(fractions * np.log(fractions)))


def _crpc_ra_composition_class(counts: Dict[str, int]) -> str:
    broad_counts: Dict[str, int] = {}
    for tissue_label, count in counts.items():
        bucket = _crpc_ra_tissue_bucket(tissue_label)
        broad_counts[bucket] = broad_counts.get(bucket, 0) + int(count)
    if not broad_counts:
        return "Other"
    if set(broad_counts) == {"LN"}:
        return "LN-only"
    if set(broad_counts) == {"BONE"}:
        return "Bone-only"
    if "LIVER" in broad_counts:
        return "Liver-containing"
    if "BONE" in broad_counts:
        return "Bone-containing"
    if any(_crpc_ra_is_visceral_bucket(bucket) for bucket in broad_counts):
        return "Visceral non-liver"
    if len(broad_counts) > 1:
        return "Mixed"
    return "Other"


def _load_crpc_ra_sampling_metadata() -> Optional[pd.DataFrame]:
    require_existing_path(
        CRPC_RA_METS_METADATA_PATH,
        description="CRPC-RA metastasis sampling metadata",
    )

    metadata_df = pd.read_csv(CRPC_RA_METS_METADATA_PATH, sep="\t")
    if "sample" not in metadata_df.columns:
        raise ValueError("CRPC-RA_METS.tsv must contain a 'sample' column")

    patient_counts: Dict[str, Dict[str, int]] = {}
    all_tissues: set[str] = set()
    for row in metadata_df.itertuples(index=False):
        patient_id = str(getattr(row, "sample")).strip()
        counts = _parse_crpc_ra_distribution_counts(getattr(row, "distribution", ""))
        patient_counts[patient_id] = counts
        all_tissues.update(counts.keys())

    sorted_tissues = sorted(all_tissues)
    records: List[Dict[str, Any]] = []
    for row in metadata_df.itertuples(index=False):
        patient_id = str(getattr(row, "sample")).strip()
        counts = patient_counts.get(patient_id, {})
        total_mets = int(getattr(row, "n_mets", sum(counts.values()) or 0))
        broad_counts: Dict[str, int] = {}
        for tissue_label, count in counts.items():
            bucket = _crpc_ra_tissue_bucket(tissue_label)
            broad_counts[bucket] = broad_counts.get(bucket, 0) + int(count)
        record: Dict[str, Any] = {
            "patient_id": patient_id,
            "distribution": getattr(row, "distribution", ""),
            "n_mets": total_mets,
            "log1p_n_mets": float(np.log1p(total_mets)),
            "n_tissue_types": int(sum(count > 0 for count in counts.values())),
            "tissue_entropy": _crpc_ra_entropy_from_counts(counts),
            "dominant_tissue_fraction": float(max(counts.values()) / total_mets) if counts and total_mets > 0 else np.nan,
            "dominant_tissue": max(counts, key=counts.get) if counts else "",
            "LN_only": bool(broad_counts) and set(broad_counts) == {"LN"},
            "bone_only": bool(broad_counts) and set(broad_counts) == {"BONE"},
            "bone_containing": "BONE" in broad_counts,
            "liver_containing": "LIVER" in broad_counts,
            "visceral_containing": any(_crpc_ra_is_visceral_bucket(bucket) for bucket in broad_counts),
            "visceral_non_liver_containing": any(
                _crpc_ra_is_visceral_bucket(bucket) and bucket != "LIVER" for bucket in broad_counts
            ),
            "mixed_tissue": int(sum(count > 0 for count in counts.values())) > 1,
            "composition_class": _crpc_ra_composition_class(counts),
        }
        for tissue_label in sorted_tissues:
            safe_token = _crpc_ra_safe_token(tissue_label)
            tissue_count = int(counts.get(tissue_label, 0))
            record[f"count_{safe_token}"] = tissue_count
            record[f"fraction_{safe_token}"] = (tissue_count / total_mets) if total_mets > 0 else np.nan
            record[f"any_{safe_token}"] = tissue_count > 0
        records.append(record)

    return pd.DataFrame.from_records(records).set_index("patient_id")


def _load_crpc_ra_met_expression() -> Optional[pd.DataFrame]:
    require_existing_path(
        CRPC_RA_METS_EXPRESSION_PATH,
        description="CRPC-RA metastasis truth matrix",
    )
    met_expr = pd.read_csv(CRPC_RA_METS_EXPRESSION_PATH, sep="\t", index_col=0)
    met_expr.index = pd.Index([str(gene_name) for gene_name in met_expr.index])
    met_expr.columns = pd.Index([str(column_name).strip() for column_name in met_expr.columns])
    return met_expr


def _build_crpc_ra_met_info(columns: Sequence[str]) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for column_name in columns:
        parsed = _parse_crpc_ra_met_column(column_name)
        if parsed is None:
            continue
        records.append({
            "met_sample": str(column_name),
            "patient_id": parsed["patient_id"],
            "lesion_code": parsed["lesion_code"],
            "tissue_label": parsed["tissue_label"],
            "tissue_bucket": parsed["tissue_bucket"],
        })
    if not records:
        empty_df = pd.DataFrame(columns=["patient_id", "lesion_code", "tissue_label", "tissue_bucket"])
        empty_df.index = pd.Index([], name="met_sample")
        return empty_df
    return pd.DataFrame.from_records(records).set_index("met_sample")


def _weighted_series_mean(values: pd.Series, weights: pd.Series) -> float:
    aligned_weights = pd.to_numeric(weights.reindex(values.index), errors="coerce")
    aligned_values = pd.to_numeric(values, errors="coerce")
    valid = np.isfinite(aligned_values.values) & np.isfinite(aligned_weights.values) & (aligned_weights.values > 0)
    if not bool(valid.any()):
        return np.nan
    return float(np.average(aligned_values.values[valid], weights=aligned_weights.values[valid]))


def _crpc_ra_bootstrap_correlation_ci(
    x_values: pd.Series,
    y_values: pd.Series,
    *,
    method: str,
    n_resamples: int = CRPC_RA_BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> Tuple[float, float]:
    valid = np.isfinite(pd.to_numeric(x_values, errors="coerce").values) & np.isfinite(pd.to_numeric(y_values, errors="coerce").values)
    x = pd.to_numeric(x_values, errors="coerce").values[valid]
    y = pd.to_numeric(y_values, errors="coerce").values[valid]
    if len(x) < MIN_CORRELATION_N:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    estimates: List[float] = []
    for _ in range(n_resamples):
        sample_idx = rng.integers(0, len(x), size=len(x))
        x_boot = pd.Series(x[sample_idx])
        y_boot = pd.Series(y[sample_idx])
        est = x_boot.corr(y_boot, method=method)
        if np.isfinite(est):
            estimates.append(float(est))
    if not estimates:
        return (np.nan, np.nan)
    return (
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
    )


def _crpc_ra_group_difference_test(
    summary_df: pd.DataFrame,
    *,
    metric_col: str,
    group_col: str,
    group_label: str,
    n_bootstrap: int = CRPC_RA_BOOTSTRAP_RESAMPLES,
    n_permutations: int = CRPC_RA_PERMUTATION_RESAMPLES,
    seed: int = 42,
) -> Dict[str, Any]:
    test_df = summary_df[[metric_col, group_col]].copy()
    test_df[metric_col] = pd.to_numeric(test_df[metric_col], errors="coerce")
    test_df[group_col] = test_df[group_col].astype(bool)
    test_df = test_df.dropna(subset=[metric_col])
    group_true = test_df.loc[test_df[group_col], metric_col].values.astype(np.float64)
    group_false = test_df.loc[~test_df[group_col], metric_col].values.astype(np.float64)
    if len(group_true) < 2 or len(group_false) < 2:
        return {
            "comparison": group_label,
            "metric": metric_col,
            "n_group_true": int(len(group_true)),
            "n_group_false": int(len(group_false)),
            "difference_mean": np.nan,
            "permutation_p": np.nan,
            "bootstrap_ci_lo": np.nan,
            "bootstrap_ci_hi": np.nan,
        }

    observed = float(np.mean(group_true) - np.mean(group_false))
    combined = np.concatenate([group_true, group_false])
    true_count = len(group_true)
    rng = np.random.default_rng(seed)

    permutation_stats = np.empty(n_permutations, dtype=np.float64)
    for perm_idx in range(n_permutations):
        permuted = rng.permutation(combined)
        permutation_stats[perm_idx] = float(np.mean(permuted[:true_count]) - np.mean(permuted[true_count:]))
    permutation_p = float((np.sum(np.abs(permutation_stats) >= abs(observed)) + 1) / (n_permutations + 1))

    bootstrap_stats = np.empty(n_bootstrap, dtype=np.float64)
    for boot_idx in range(n_bootstrap):
        sample_true = group_true[rng.integers(0, len(group_true), size=len(group_true))]
        sample_false = group_false[rng.integers(0, len(group_false), size=len(group_false))]
        bootstrap_stats[boot_idx] = float(np.mean(sample_true) - np.mean(sample_false))

    return {
        "comparison": group_label,
        "metric": metric_col,
        "n_group_true": int(len(group_true)),
        "n_group_false": int(len(group_false)),
        "difference_mean": observed,
        "permutation_p": permutation_p,
        "bootstrap_ci_lo": float(np.percentile(bootstrap_stats, 2.5)),
        "bootstrap_ci_hi": float(np.percentile(bootstrap_stats, 97.5)),
    }


def _crpc_ra_fit_huber_regressions(
    summary_df: pd.DataFrame,
    *,
    n_bootstrap: int = CRPC_RA_BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> pd.DataFrame:
    from sklearn.linear_model import HuberRegressor

    specs = [
        ("gvw_mae", ["log1p_n_mets"]),
        ("pearson_r", ["log1p_n_mets"]),
        ("gvw_mae", ["log1p_n_mets", "tissue_entropy", "liver_containing", "bone_containing"]),
        ("pearson_r", ["log1p_n_mets", "tissue_entropy", "liver_containing", "bone_containing"]),
    ]
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []

    for outcome, predictors in specs:
        model_df = summary_df[[outcome, *predictors]].copy()
        for predictor in predictors:
            if model_df[predictor].dtype == bool:
                model_df[predictor] = model_df[predictor].astype(int)
        model_df[outcome] = pd.to_numeric(model_df[outcome], errors="coerce")
        for predictor in predictors:
            model_df[predictor] = pd.to_numeric(model_df[predictor], errors="coerce")
        model_df = model_df.dropna()
        if len(model_df) < len(predictors) + 4:
            continue

        model = HuberRegressor(max_iter=1000)
        try:
            model.fit(model_df[predictors].values, model_df[outcome].values)
        except ValueError:
            continue
        term_names = ["intercept", *predictors]
        coefficients = np.concatenate([[model.intercept_], model.coef_]).astype(np.float64)

        boot_coefs: List[np.ndarray] = []
        for _ in range(n_bootstrap):
            sample_idx = rng.integers(0, len(model_df), size=len(model_df))
            boot_df = model_df.iloc[sample_idx]
            if len(boot_df[predictors].drop_duplicates()) < max(2, len(predictors)):
                continue
            boot_model = HuberRegressor(max_iter=1000)
            try:
                boot_model.fit(boot_df[predictors].values, boot_df[outcome].values)
            except ValueError:
                continue
            boot_coefs.append(np.concatenate([[boot_model.intercept_], boot_model.coef_]).astype(np.float64))

        for term_idx, term_name in enumerate(term_names):
            if boot_coefs:
                boot_term = np.asarray([coef[term_idx] for coef in boot_coefs], dtype=np.float64)
                ci_lo = float(np.percentile(boot_term, 2.5))
                ci_hi = float(np.percentile(boot_term, 97.5))
            else:
                ci_lo = np.nan
                ci_hi = np.nan
            rows.append({
                "outcome": outcome,
                "model": " + ".join(predictors),
                "term": term_name,
                "coefficient": float(coefficients[term_idx]),
                "bootstrap_ci_lo": ci_lo,
                "bootstrap_ci_hi": ci_hi,
                "n_patients": int(len(model_df)),
            })

    return pd.DataFrame(rows)


def _build_crpc_ra_patient_gene_table(
    patient_id: str,
    sample_name: str,
    truth_series: pd.Series,
    pred_series: pd.Series,
    met_expr: pd.DataFrame,
    gene_weights: pd.Series,
) -> pd.DataFrame:
    common_genes = truth_series.index.intersection(pred_series.index).intersection(met_expr.index)
    if len(common_genes) == 0 or met_expr.shape[1] == 0:
        return pd.DataFrame()

    truth_aligned = pd.to_numeric(truth_series.loc[common_genes], errors="coerce")
    pred_aligned = pd.to_numeric(pred_series.loc[common_genes], errors="coerce")
    met_aligned = met_expr.loc[common_genes].apply(pd.to_numeric, errors="coerce")

    met_mean = met_aligned.mean(axis=1)
    met_sd = met_aligned.std(axis=1, ddof=0)
    met_min = met_aligned.min(axis=1)
    met_max = met_aligned.max(axis=1)
    met_range = met_max - met_min
    with np.errstate(divide="ignore", invalid="ignore"):
        met_cv = np.divide(met_sd, np.abs(met_mean), out=np.full_like(met_sd, np.nan, dtype=np.float64), where=np.abs(met_mean) > 1e-8)

    gene_df = pd.DataFrame({
        "patient_id": patient_id,
        "sample": sample_name,
        "gene": common_genes,
        "truth": truth_aligned.values.astype(np.float64),
        "pred": pred_aligned.values.astype(np.float64),
        "met_mean": met_mean.values.astype(np.float64),
        "met_sd": met_sd.values.astype(np.float64),
        "met_range": met_range.values.astype(np.float64),
        "met_cv": met_cv.values.astype(np.float64),
        "max_minus_mean": (met_max - met_mean).values.astype(np.float64),
        "min_minus_mean": (met_min - met_mean).values.astype(np.float64),
        "n_mets_expr": int(met_expr.shape[1]),
        "weight": pd.to_numeric(gene_weights.reindex(common_genes), errors="coerce").values.astype(np.float64),
    })
    gene_df["signed_residual"] = gene_df["pred"] - gene_df["truth"]
    gene_df["abs_error"] = np.abs(gene_df["signed_residual"])
    gene_df["squared_error"] = gene_df["signed_residual"] ** 2

    finite_mask = np.isfinite(gene_df[["truth", "pred", "met_mean", "met_sd", "met_range", "abs_error"]]).all(axis=1)
    return gene_df.loc[finite_mask].reset_index(drop=True)


def _summarize_crpc_ra_gene_table(
    gene_df: pd.DataFrame,
    gene_weights: pd.Series,
    *,
    gene_subset: Optional[set[str]] = None,
    prefix: str = "",
) -> Dict[str, Any]:
    if gene_subset is not None:
        summary_df = gene_df[gene_df["gene"].isin(gene_subset)].copy()
    else:
        summary_df = gene_df.copy()
    if summary_df.empty:
        return {}

    truth_series = pd.Series(summary_df["truth"].values, index=summary_df["gene"].values)
    pred_series = pd.Series(summary_df["pred"].values, index=summary_df["gene"].values)
    abs_error = pd.Series(summary_df["abs_error"].values, index=summary_df["gene"].values)
    signed_residual = pd.Series(summary_df["signed_residual"].values, index=summary_df["gene"].values)
    squared_error = pd.Series(summary_df["squared_error"].values, index=summary_df["gene"].values)
    met_sd = pd.Series(summary_df["met_sd"].values, index=summary_df["gene"].values)
    met_range = pd.Series(summary_df["met_range"].values, index=summary_df["gene"].values)
    _, pearson_r, _, spearman_rho, _ = truth_pred_correlation_values(
        truth_series.values,
        pred_series.values,
    )

    return {
        f"{prefix}n_genes": int(len(summary_df)),
        f"{prefix}mae": float(abs_error.mean()),
        f"{prefix}median_absolute_error": float(abs_error.median()),
        f"{prefix}rmse": float(np.sqrt(squared_error.mean())),
        f"{prefix}gvw_mae": _weighted_series_mean(abs_error, gene_weights),
        f"{prefix}gvw_rmse": float(np.sqrt(_weighted_series_mean(squared_error, gene_weights))),
        f"{prefix}pearson_r": pearson_r,
        f"{prefix}spearman_rho": spearman_rho,
        f"{prefix}median_signed_residual": float(signed_residual.median()),
        f"{prefix}gvw_signed_residual": _weighted_series_mean(signed_residual, gene_weights),
        f"{prefix}median_met_sd": float(met_sd.median()),
        f"{prefix}mean_met_sd": float(met_sd.mean()),
        f"{prefix}gvw_met_sd": _weighted_series_mean(met_sd, gene_weights),
        f"{prefix}median_met_range": float(met_range.median()),
        f"{prefix}gvw_met_range": _weighted_series_mean(met_range, gene_weights),
        f"{prefix}fraction_genes_met_range_gt1": float((met_range > 1.0).mean()),
        f"{prefix}fraction_genes_met_range_gt2": float((met_range > 2.0).mean()),
    }


def _build_crpc_ra_closest_truth_rows(
    patient_id: str,
    sample_name: str,
    pred_series: pd.Series,
    truth_series: pd.Series,
    met_expr: pd.DataFrame,
    met_info: pd.DataFrame,
) -> List[Dict[str, Any]]:
    aligned_pred = pd.to_numeric(pred_series.reindex(met_expr.index), errors="coerce")
    aligned_truth = pd.to_numeric(truth_series.reindex(met_expr.index), errors="coerce")
    rows: List[Dict[str, Any]] = []

    def _mae_against(target_series: pd.Series) -> float:
        valid = np.isfinite(aligned_pred.values) & np.isfinite(target_series.values)
        if int(valid.sum()) == 0:
            return np.nan
        return float(np.mean(np.abs(aligned_pred.values[valid] - target_series.values[valid])))

    rows.append({
        "patient_id": patient_id,
        "sample": sample_name,
        "comparison_group": "reference",
        "comparison_label": "Average met truth",
        "mae": _mae_against(aligned_truth),
    })

    individual_rows: List[Dict[str, Any]] = []
    for met_sample in met_expr.columns:
        target_series = pd.to_numeric(met_expr[met_sample], errors="coerce")
        individual_rows.append({
            "patient_id": patient_id,
            "sample": sample_name,
            "comparison_group": "individual_met",
            "comparison_label": str(met_sample),
            "mae": _mae_against(target_series),
        })
    rows.extend(individual_rows)
    valid_individual = [row for row in individual_rows if np.isfinite(row["mae"])]
    if valid_individual:
        rows.append({
            "patient_id": patient_id,
            "sample": sample_name,
            "comparison_group": "summary",
            "comparison_label": "Best individual met",
            "mae": float(min(valid_individual, key=lambda row: row["mae"])["mae"]),
        })

    tissue_rows: List[Dict[str, Any]] = []
    for tissue_bucket, tissue_samples in met_info.groupby("tissue_bucket"):
        bucket_cols = [column_name for column_name in tissue_samples.index if column_name in met_expr.columns]
        if not bucket_cols:
            continue
        tissue_series = pd.to_numeric(met_expr[bucket_cols].mean(axis=1), errors="coerce")
        tissue_rows.append({
            "patient_id": patient_id,
            "sample": sample_name,
            "comparison_group": "tissue_mean",
            "comparison_label": f"{tissue_bucket} mean",
            "mae": _mae_against(tissue_series),
        })
    rows.extend(tissue_rows)
    valid_tissue = [row for row in tissue_rows if np.isfinite(row["mae"])]
    if valid_tissue:
        rows.append({
            "patient_id": patient_id,
            "sample": sample_name,
            "comparison_group": "summary",
            "comparison_label": "Best tissue mean",
            "mae": float(min(valid_tissue, key=lambda row: row["mae"])["mae"]),
        })

    rows.append({
        "patient_id": patient_id,
        "sample": sample_name,
        "comparison_group": "summary",
        "comparison_label": "Max-expression met",
        "mae": _mae_against(pd.to_numeric(met_expr.max(axis=1), errors="coerce")),
    })
    rows.append({
        "patient_id": patient_id,
        "sample": sample_name,
        "comparison_group": "summary",
        "comparison_label": "Min-expression met",
        "mae": _mae_against(pd.to_numeric(met_expr.min(axis=1), errors="coerce")),
    })
    return rows


def _plot_crpc_ra_summary_heatmap(summary_df: pd.DataFrame, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plot_df = summary_df.copy().sort_values(["composition_class", "patient_id"])
    if plot_df.empty:
        return

    binary_cols = [
        "LN_only",
        "bone_only",
        "bone_containing",
        "liver_containing",
        "visceral_containing",
        "mixed_tissue",
    ]
    metric_cols = [
        "n_mets",
        "n_tissue_types",
        "tissue_entropy",
        "dominant_tissue_fraction",
        "gvw_mae",
        "pearson_r",
        "gvw_met_sd",
        "gvw_met_range",
    ]

    binary_frame = plot_df[binary_cols].astype(float)
    metric_frame = plot_df[metric_cols].apply(pd.to_numeric, errors="coerce").astype(float)
    for column in metric_frame.columns:
        finite = np.isfinite(metric_frame[column].values)
        if int(finite.sum()) == 0:
            continue
        column_min = float(metric_frame.loc[finite, column].min())
        column_max = float(metric_frame.loc[finite, column].max())
        if np.isclose(column_min, column_max):
            metric_frame.loc[finite, column] = 0.5
        else:
            metric_frame.loc[finite, column] = (metric_frame.loc[finite, column] - column_min) / (column_max - column_min)

    figure_height = max(6.0, 0.28 * len(plot_df) + 2.0)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.5, figure_height),
        gridspec_kw={"width_ratios": [1.2, 1.8]},
    )

    sns.heatmap(
        binary_frame,
        ax=axes[0],
        cmap="Greys",
        cbar=False,
        linewidths=0.5,
        linecolor="white",
        yticklabels=plot_df["patient_id"],
    )
    axes[0].set_title("Tissue Composition Flags", fontsize=11)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Patient")
    axes[0].tick_params(axis="x", rotation=45)

    sns.heatmap(
        metric_frame,
        ax=axes[1],
        cmap="viridis",
        cbar_kws={"label": "Scaled value"},
        linewidths=0.5,
        linecolor="white",
        yticklabels=False,
    )
    axes[1].set_title("Sampling / Accuracy / Heterogeneity", fontsize=11)
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=45)

    fig.suptitle("CRPC-RA Metastasis Composition vs Label Representativeness", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_crpc_ra_metric_scatter(
    summary_df: pd.DataFrame,
    *,
    x_col: str,
    x_label: str,
    y_specs: Sequence[Tuple[str, str]],
    name: str,
    title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plot_df = summary_df.copy()
    plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
    palette = dict(zip(
        CRPC_RA_COMPOSITION_ORDER,
        sns.color_palette("Set2", n_colors=len(CRPC_RA_COMPOSITION_ORDER)),
    ))

    fig, axes = plt.subplots(1, len(y_specs), figsize=(6 * len(y_specs), 5.5), squeeze=False)
    axes_flat = axes.ravel()
    for axis, (y_col, y_label) in zip(axes_flat, y_specs):
        local_df = plot_df[["patient_id", "composition_class", x_col, y_col]].copy()
        local_df[y_col] = pd.to_numeric(local_df[y_col], errors="coerce")
        local_df = local_df.dropna(subset=[x_col, y_col])
        if local_df.empty:
            axis.axis("off")
            continue
        sns.scatterplot(
            data=local_df,
            x=x_col,
            y=y_col,
            hue="composition_class",
            hue_order=[label for label in CRPC_RA_COMPOSITION_ORDER if label in set(local_df["composition_class"])],
            palette=palette,
            ax=axis,
            s=70,
            edgecolor="black",
            linewidth=0.5,
        )
        for row in local_df.itertuples(index=False):
            axis.text(getattr(row, x_col), getattr(row, y_col), row.patient_id, fontsize=6, alpha=0.8)
        n_corr, rho_stat, rho_p = generic_correlation_values(
            local_df[x_col].values,
            local_df[y_col].values,
            method="spearman",
        )
        if n_corr >= MIN_CORRELATION_N and np.isfinite(rho_stat):
            coeffs = np.polyfit(local_df[x_col].values.astype(np.float64), local_df[y_col].values.astype(np.float64), 1)
            x_line = np.linspace(float(local_df[x_col].min()), float(local_df[x_col].max()), 100)
            axis.plot(x_line, np.polyval(coeffs, x_line), color="#444444", lw=1.2, ls="--")
            axis.text(
                0.03,
                0.97,
                f"Spearman ρ = {rho_stat:.3f}\n{format_pval(rho_p)}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8),
            )
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.grid(True, alpha=0.25)
        legend = axis.get_legend()
        if legend is not None:
            legend.remove()

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles and labels:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), framealpha=0.8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_crpc_ra_boxstrip(
    summary_df: pd.DataFrame,
    *,
    category_col: str,
    y_specs: Sequence[Tuple[str, str]],
    name: str,
    title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plot_df = summary_df.copy()
    order = [label for label in CRPC_RA_COMPOSITION_ORDER if label in set(plot_df[category_col])]
    if not order:
        return

    fig, axes = plt.subplots(1, len(y_specs), figsize=(5.5 * len(y_specs), 5.5), squeeze=False)
    for axis, (y_col, y_label) in zip(axes.ravel(), y_specs):
        local_df = plot_df[[category_col, y_col]].copy()
        local_df[y_col] = pd.to_numeric(local_df[y_col], errors="coerce")
        local_df = local_df.dropna()
        if local_df.empty:
            axis.axis("off")
            continue
        sns.boxplot(data=local_df, x=category_col, y=y_col, order=order, ax=axis, color="#D8D8D8", fliersize=0)
        with seeded_strip_jitter():
            sns.stripplot(data=local_df, x=category_col, y=y_col, order=order, ax=axis, color="#2E5EAA", size=6, jitter=0.18, alpha=0.75)
        axis.set_xlabel("")
        axis.set_ylabel(y_label)
        axis.tick_params(axis="x", rotation=45)
        axis.grid(True, axis="y", alpha=0.25)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_crpc_ra_quartile_error(quartile_df: pd.DataFrame, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if quartile_df.empty:
        return
    group_order = ["All", *[CRPC_RA_SHORTLIST_DISPLAY.get(name, name) for name in CRPC_RA_SHORTLIST_DISPLAY]]
    available_groups = [group_name for group_name in group_order if group_name in set(quartile_df["gene_group"])]
    if not available_groups:
        return

    fig, axes = plt.subplots(1, len(available_groups), figsize=(5.0 * len(available_groups), 5.0), squeeze=False)
    for axis, group_name in zip(axes.ravel(), available_groups):
        group_df = quartile_df[quartile_df["gene_group"] == group_name]
        if group_df.empty:
            axis.axis("off")
            continue
        for _, patient_df in group_df.groupby("patient_id"):
            axis.plot(patient_df["quartile"], patient_df["mean_abs_error"], color="#BBBBBB", alpha=0.35, lw=1.0)
        overall = group_df.groupby("quartile", as_index=False)["mean_abs_error"].mean()
        axis.plot(overall["quartile"], overall["mean_abs_error"], color="#CC3311", marker="o", lw=2.0)
        axis.set_title(group_name)
        axis.set_xlabel("Met-SD Quartile")
        axis.set_ylabel("Mean Absolute Error")
        axis.set_xticks([1, 2, 3, 4])
        axis.grid(True, alpha=0.25)
    fig.suptitle("Prediction Error vs Within-Patient Met Heterogeneity", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_crpc_ra_closest_truth_heatmap(closest_df: pd.DataFrame, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    selected_labels = [
        "Average met truth",
        "Best individual met",
        "LN mean",
        "BONE mean",
        "LIVER mean",
        "Best tissue mean",
        "Max-expression met",
        "Min-expression met",
    ]
    plot_df = closest_df[closest_df["comparison_label"].isin(selected_labels)].copy()
    if plot_df.empty:
        return
    wide = plot_df.pivot(index="patient_id", columns="comparison_label", values="mae")
    available_labels = [label for label in selected_labels if label in wide.columns]
    if not available_labels:
        return
    wide = wide[available_labels]
    rank_wide = wide.rank(axis=1, method="min", na_option="keep")
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(available_labels)), max(6, 0.28 * len(rank_wide) + 2.0)))
    sns.heatmap(rank_wide, cmap="viridis_r", linewidths=0.5, linecolor="white", cbar_kws={"label": "MAE rank (1 = closest)"}, ax=ax)
    ax.set_title("Proteus Closeness to Average vs Specific Met Truths", fontsize=12, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Patient")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_crpc_ra_pathway_truth_scatter(pathway_df: pd.DataFrame, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if pathway_df.empty:
        return
    pathways = [label for label in (CRPC_RA_SHORTLIST_DISPLAY.get("ARG.10", "ARG.10"), CRPC_RA_SHORTLIST_DISPLAY.get("NE.10", "NE.10"), CRPC_RA_SHORTLIST_DISPLAY.get("CCP.31", "CCP.31")) if label in set(pathway_df["pathway_display"])]
    if not pathways:
        return
    palette = dict(zip(
        CRPC_RA_COMPOSITION_ORDER,
        sns.color_palette("Set2", n_colors=len(CRPC_RA_COMPOSITION_ORDER)),
    ))
    fig, axes = plt.subplots(1, len(pathways), figsize=(5.5 * len(pathways), 5.2), squeeze=False)
    for axis, pathway_label in zip(axes.ravel(), pathways):
        local_df = pathway_df[pathway_df["pathway_display"] == pathway_label].dropna(subset=["truth_score", "pred_score"]).copy()
        if local_df.empty:
            axis.axis("off")
            continue
        sns.scatterplot(data=local_df, x="truth_score", y="pred_score", hue="composition_class", palette=palette, ax=axis, s=70, edgecolor="black", linewidth=0.5)
        for row in local_df.itertuples(index=False):
            axis.text(row.truth_score, row.pred_score, row.patient_id, fontsize=6, alpha=0.75)
        lo = float(min(local_df["truth_score"].min(), local_df["pred_score"].min()))
        hi = float(max(local_df["truth_score"].max(), local_df["pred_score"].max()))
        axis.plot([lo, hi], [lo, hi], ls="--", lw=1.0, color="#888888")
        _, rho_stat, rho_p = generic_correlation_values(
            local_df["truth_score"].values,
            local_df["pred_score"].values,
            method="spearman",
        )
        if np.isfinite(rho_stat):
            axis.text(0.03, 0.97, f"Spearman ρ = {rho_stat:.3f}\n{format_pval(rho_p)}", transform=axis.transAxes, ha="left", va="top", fontsize=8, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8))
        axis.set_title(pathway_label)
        axis.set_xlabel("Average-met score")
        axis.set_ylabel("Proteus score")
        legend = axis.get_legend()
        if legend is not None:
            legend.remove()
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles and labels:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), framealpha=0.8)
    fig.suptitle("Proteus vs Average-Met Pathway Scores", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_crpc_ra_pathway_scatter(
    pathway_df: pd.DataFrame,
    *,
    x_col: str,
    x_label: str,
    name: str,
    title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if pathway_df.empty:
        return
    pathways = [label for label in (CRPC_RA_SHORTLIST_DISPLAY.get("ARG.10", "ARG.10"), CRPC_RA_SHORTLIST_DISPLAY.get("NE.10", "NE.10"), CRPC_RA_SHORTLIST_DISPLAY.get("CCP.31", "CCP.31")) if label in set(pathway_df["pathway_display"])]
    if not pathways:
        return
    palette = dict(zip(
        CRPC_RA_COMPOSITION_ORDER,
        sns.color_palette("Set2", n_colors=len(CRPC_RA_COMPOSITION_ORDER)),
    ))
    fig, axes = plt.subplots(1, len(pathways), figsize=(5.5 * len(pathways), 5.2), squeeze=False)
    for axis, pathway_label in zip(axes.ravel(), pathways):
        local_df = pathway_df[pathway_df["pathway_display"] == pathway_label].copy()
        local_df[x_col] = pd.to_numeric(local_df[x_col], errors="coerce")
        local_df = local_df.dropna(subset=[x_col, "abs_residual"])
        if local_df.empty:
            axis.axis("off")
            continue
        sns.scatterplot(data=local_df, x=x_col, y="abs_residual", hue="composition_class", palette=palette, ax=axis, s=70, edgecolor="black", linewidth=0.5)
        for row in local_df.itertuples(index=False):
            axis.text(getattr(row, x_col), row.abs_residual, row.patient_id, fontsize=6, alpha=0.75)
        axis.set_title(pathway_label)
        axis.set_xlabel(x_label)
        axis.set_ylabel("Absolute pathway residual")
        axis.grid(True, alpha=0.25)
        legend = axis.get_legend()
        if legend is not None:
            legend.remove()
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles and labels:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), framealpha=0.8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_crpc_ra_pathway_boxstrip(pathway_df: pd.DataFrame, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if pathway_df.empty:
        return
    order = [label for label in CRPC_RA_COMPOSITION_ORDER if label in set(pathway_df["composition_class"])]
    if not order:
        return
    pathways = [label for label in (CRPC_RA_SHORTLIST_DISPLAY.get("ARG.10", "ARG.10"), CRPC_RA_SHORTLIST_DISPLAY.get("NE.10", "NE.10"), CRPC_RA_SHORTLIST_DISPLAY.get("CCP.31", "CCP.31")) if label in set(pathway_df["pathway_display"])]
    if not pathways:
        return
    fig, axes = plt.subplots(2, len(pathways), figsize=(5.0 * len(pathways), 9.0), squeeze=False)
    for col_idx, pathway_label in enumerate(pathways):
        pathway_local = pathway_df[pathway_df["pathway_display"] == pathway_label]
        for row_idx, metric_col in enumerate(("abs_residual", "signed_residual")):
            axis = axes[row_idx, col_idx]
            local_df = pathway_local[["composition_class", metric_col]].copy()
            local_df[metric_col] = pd.to_numeric(local_df[metric_col], errors="coerce")
            local_df = local_df.dropna()
            if local_df.empty:
                axis.axis("off")
                continue
            sns.boxplot(data=local_df, x="composition_class", y=metric_col, order=order, ax=axis, color="#D8D8D8", fliersize=0)
            with seeded_strip_jitter():
                sns.stripplot(data=local_df, x="composition_class", y=metric_col, order=order, ax=axis, color="#2E5EAA", size=6, jitter=0.18, alpha=0.75)
            axis.set_title(f"{pathway_label} — {'Absolute' if metric_col == 'abs_residual' else 'Signed'} residual")
            axis.set_xlabel("")
            axis.set_ylabel("Residual")
            axis.tick_params(axis="x", rotation=45)
            axis.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Pathway Residuals by Tissue Composition", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def run_crpc_ra_metastasis_composition_analysis(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    cohort_out: str,
    *,
    subtypes_df: Optional[pd.DataFrame],
    mdn_tables: Optional[Dict[str, Any]] = None,
    n_draws: int,
    overwrite: bool,
) -> None:
    analysis_out = ensure_dir(os.path.join(cohort_out, CRPC_RA_METS_ANALYSIS_DIRNAME))

    truth_wide = truth_wide.loc[~truth_wide.index.duplicated(keep="first")]
    pred_wide = pred_wide.loc[~pred_wide.index.duplicated(keep="first")]

    sampling_meta = _load_crpc_ra_sampling_metadata()
    met_expr = _load_crpc_ra_met_expression()
    met_expr = met_expr.loc[~met_expr.index.duplicated(keep="first")]

    present_excluded_met_samples = [
        sample_name
        for sample_name in CRPC_RA_METS_EXCLUDED_SAMPLES
        if sample_name in met_expr.columns
    ]
    exclusion_note_path = os.path.join(analysis_out, "excluded_met_samples.txt")
    with open(exclusion_note_path, "w", encoding="utf-8") as handle:
        handle.write("CRPC-RA metastasis composition analysis met/RNA-seq exclusions\n")
        handle.write("Configured exclusions:\n")
        for sample_name in CRPC_RA_METS_EXCLUDED_SAMPLES:
            handle.write(f"- {sample_name}\n")
        if present_excluded_met_samples:
            handle.write("\nExcluded from this run:\n")
            for sample_name in present_excluded_met_samples:
                handle.write(f"- {sample_name}\n")
        else:
            handle.write("\nNo configured exclusions were present in the met expression matrix for this run.\n")

    if present_excluded_met_samples:
        print(
            "    CRPC-RA metastasis composition: excluding configured met/RNA-seq samples: "
            + ", ".join(present_excluded_met_samples)
        )
        met_expr = met_expr.drop(columns=present_excluded_met_samples)

    met_info = _build_crpc_ra_met_info(met_expr.columns)
    if met_info.empty:
        print("    [skip] CRPC-RA metastasis composition: no met-level sample columns could be parsed")
        return

    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    patient_sample_pairs: List[Tuple[str, str]] = []
    for sample_name in common_samples:
        patient_id = _crpc_ra_patient_id_from_validation_sample(sample_name)
        if patient_id is None:
            continue
        if patient_id not in sampling_meta.index:
            continue
        if patient_id not in set(met_info["patient_id"]):
            continue
        patient_sample_pairs.append((patient_id, str(sample_name)))

    if not patient_sample_pairs:
        print("    [skip] CRPC-RA metastasis composition: no evaluable patients after alignment")
        return

    shared_genes = truth_wide.index.intersection(pred_wide.index).intersection(met_expr.index)
    if len(shared_genes) < 10:
        print("    [skip] CRPC-RA metastasis composition: too few common genes")
        return

    selected_samples = [sample_name for _, sample_name in patient_sample_pairs]
    truth_aligned = truth_wide.loc[shared_genes, selected_samples]
    pred_aligned = pred_wide.loc[shared_genes, selected_samples]
    met_expr = met_expr.loc[shared_genes]
    gene_weights = pd.Series(compute_gene_variance(truth_aligned), dtype=float)
    shortlist_sets = load_shortlist_sets()
    shortlist_gene_sets = {
        set_name: set(gene_list).intersection(shared_genes)
        for set_name, gene_list in shortlist_sets.items()
    }

    # Blood RNA label, predictions, their draws and every metastasis are ranked over the same genes.
    score_universe = ranking_universe(truth_aligned, pred_aligned, met_expr)
    truth_program_scores = score_expression(truth_aligned, shortlist_sets, score_universe, SHORTLIST_MIN_SIZE)
    pred_program_scores = score_predictions(
        pred_aligned, shortlist_sets, score_universe, SHORTLIST_MIN_SIZE, mdn_tables=mdn_tables, n_draws=n_draws, seed=MDN_DRAW_SEED,
    )
    truth_shortlist_scores, pred_shortlist_scores = truth_program_scores.ssgsea, pred_program_scores.ssgsea
    pred_shortlist_scores_median = (
        pred_program_scores.ssgsea_mc_median if pred_program_scores.ssgsea_mc_median is not None else pd.DataFrame()
    )

    patient_rows: List[Dict[str, Any]] = []
    gene_rows_parts: List[pd.DataFrame] = []
    comparator_rows: List[Dict[str, Any]] = []
    pathway_rows: List[Dict[str, Any]] = []

    for patient_id, sample_name in patient_sample_pairs:
        patient_met_cols = [column_name for column_name in met_info.index if met_info.loc[column_name, "patient_id"] == patient_id]
        if not patient_met_cols:
            continue
        patient_met_expr = met_expr[patient_met_cols]
        gene_df = _build_crpc_ra_patient_gene_table(
            patient_id,
            sample_name,
            truth_aligned[sample_name],
            pred_aligned[sample_name],
            patient_met_expr,
            gene_weights,
        )
        if gene_df.empty:
            continue
        gene_rows_parts.append(gene_df)

        patient_row: Dict[str, Any] = {
            "patient_id": patient_id,
            "sample": sample_name,
        }
        if patient_id in sampling_meta.index:
            patient_row.update(sampling_meta.loc[patient_id].to_dict())
        patient_row["n_mets_expr"] = int(patient_met_expr.shape[1])
        if subtypes_df is not None and sample_name in subtypes_df.index:
            if "tfx" in subtypes_df.columns:
                patient_row["tfx"] = float(pd.to_numeric(pd.Series([subtypes_df.loc[sample_name, "tfx"]]), errors="coerce").iloc[0])
            if "subtype" in subtypes_df.columns:
                patient_row["subtype"] = str(subtypes_df.loc[sample_name, "subtype"])

        patient_row.update(_summarize_crpc_ra_gene_table(gene_df, gene_weights))
        for set_name, genes in shortlist_gene_sets.items():
            if not genes:
                continue
            set_prefix = f"{_crpc_ra_safe_token(set_name)}_"
            patient_row.update(_summarize_crpc_ra_gene_table(gene_df, gene_weights, gene_subset=genes, prefix=set_prefix))
        patient_rows.append(patient_row)

        patient_met_info = met_info.loc[patient_met_cols]
        comparator_rows.extend(
            _build_crpc_ra_closest_truth_rows(
                patient_id,
                sample_name,
                gene_df.set_index("gene")["pred"],
                gene_df.set_index("gene")["truth"],
                patient_met_expr,
                patient_met_info,
            )
        )

        if shortlist_sets and not truth_shortlist_scores.empty and not pred_shortlist_scores.empty and sample_name in truth_shortlist_scores.columns and sample_name in pred_shortlist_scores.columns:
            patient_met_program_scores = score_expression(patient_met_expr, shortlist_sets, score_universe, SHORTLIST_MIN_SIZE)
            patient_met_scores = patient_met_program_scores.ssgsea
            if not patient_met_scores.empty:
                for pathway_name in patient_met_scores.index.intersection(truth_shortlist_scores.index).intersection(pred_shortlist_scores.index):
                    display_name = CRPC_RA_SHORTLIST_DISPLAY.get(pathway_name, pathway_name)
                    met_score_values = pd.to_numeric(patient_met_scores.loc[pathway_name], errors="coerce")
                    pred_score = pd.to_numeric(pd.Series([pred_shortlist_scores.loc[pathway_name, sample_name]]), errors="coerce").iloc[0]
                    truth_score = pd.to_numeric(pd.Series([truth_shortlist_scores.loc[pathway_name, sample_name]]), errors="coerce").iloc[0]
                    if not np.isfinite(pred_score) or not np.isfinite(truth_score):
                        continue
                    pred_score_median = np.nan
                    if (
                        not pred_shortlist_scores_median.empty
                        and pathway_name in pred_shortlist_scores_median.index
                        and sample_name in pred_shortlist_scores_median.columns
                    ):
                        pred_score_median = pd.to_numeric(
                            pd.Series([pred_shortlist_scores_median.loc[pathway_name, sample_name]]),
                            errors="coerce",
                        ).iloc[0]
                    path_row: Dict[str, Any] = {
                        "patient_id": patient_id,
                        "sample": sample_name,
                        "pathway": pathway_name,
                        "pathway_display": display_name,
                        "pred_score": float(pred_score),
                        "pred_score_mcmedian": float(pred_score_median) if np.isfinite(pred_score_median) else np.nan,
                        "truth_score": float(truth_score),
                        "signed_residual": float(pred_score - truth_score),
                        "abs_residual": float(abs(pred_score - truth_score)),
                        "met_score_mean": float(met_score_values.mean()),
                        "met_score_sd": float(met_score_values.std(ddof=0)),
                        "met_score_range": float(met_score_values.max() - met_score_values.min()),
                        "pred_score_standardized": float(pred_program_scores.standardized.loc[pathway_name, sample_name]),
                        "truth_score_standardized": float(truth_program_scores.standardized.loc[pathway_name, sample_name]),
                        "met_score_standardized_mean": float(patient_met_program_scores.standardized.loc[pathway_name].mean()),
                    }
                    if patient_id in sampling_meta.index:
                        path_row.update(sampling_meta.loc[patient_id].to_dict())
                    pathway_rows.append(path_row)

    if not patient_rows or not gene_rows_parts:
        print("    [skip] CRPC-RA metastasis composition: no evaluable patient summaries")
        return

    patient_summary = pd.DataFrame.from_records(patient_rows)
    patient_summary = patient_summary.sort_values(["composition_class", "patient_id"]).reset_index(drop=True)
    gene_rows_df = pd.concat(gene_rows_parts, ignore_index=True)
    comparator_df = pd.DataFrame.from_records(comparator_rows)
    pathway_df = pd.DataFrame.from_records(pathway_rows)

    if not pathway_df.empty:
        patient_summary = patient_summary.merge(
            pathway_df.pivot(index="patient_id", columns="pathway_display", values="abs_residual").add_prefix("pathway_abs_residual_"),
            how="left",
            left_on="patient_id",
            right_index=True,
        )

    quartile_rows: List[Dict[str, Any]] = []
    group_sets: Dict[str, Optional[set[str]]] = {"All": None}
    for set_name, genes in shortlist_gene_sets.items():
        group_sets[CRPC_RA_SHORTLIST_DISPLAY.get(set_name, set_name)] = genes
    for group_name, genes in group_sets.items():
        group_df = gene_rows_df if genes is None else gene_rows_df[gene_rows_df["gene"].isin(genes)].copy()
        for patient_id, patient_gene_df in group_df.groupby("patient_id"):
            if len(patient_gene_df) < 4:
                continue
            ranked = patient_gene_df["met_sd"].rank(method="first")
            try:
                quartiles = pd.qcut(ranked, 4, labels=[1, 2, 3, 4])
            except ValueError:
                continue
            patient_gene_df = patient_gene_df.assign(heterogeneity_quartile=pd.to_numeric(quartiles, errors="coerce"))
            for quartile_idx in [1, 2, 3, 4]:
                quartile_df = patient_gene_df[patient_gene_df["heterogeneity_quartile"] == quartile_idx]
                if quartile_df.empty:
                    continue
                quartile_rows.append({
                    "gene_group": group_name,
                    "patient_id": patient_id,
                    "quartile": int(quartile_idx),
                    "mean_abs_error": float(quartile_df["abs_error"].mean()),
                    "mean_met_sd": float(quartile_df["met_sd"].mean()),
                    "n_genes": int(len(quartile_df)),
                })
    quartile_summary = pd.DataFrame.from_records(quartile_rows)

    correlation_rows: List[Dict[str, Any]] = []
    correlation_specs = [
        ("log1p_n_mets", "log1p(n_mets)"),
        ("tissue_entropy", "Tissue entropy"),
        ("dominant_tissue_fraction", "Dominant tissue fraction"),
        ("gvw_met_sd", "GVW met SD"),
        ("median_met_sd", "Median met SD"),
        ("gvw_met_range", "GVW met range"),
    ]
    for outcome, outcome_label in (("gvw_mae", "GVW-MAE"), ("pearson_r", "Pearson r")):
        for predictor, predictor_label in correlation_specs:
            local_df = patient_summary[[outcome, predictor]].copy()
            local_df[outcome] = pd.to_numeric(local_df[outcome], errors="coerce")
            local_df[predictor] = pd.to_numeric(local_df[predictor], errors="coerce")
            local_df = local_df.dropna()
            if len(local_df) < MIN_CORRELATION_N:
                continue
            _, rho_stat, rho_p = generic_correlation_values(
                local_df[predictor].values,
                local_df[outcome].values,
                method="spearman",
            )
            if not np.isfinite(rho_stat):
                continue
            ci_lo, ci_hi = _crpc_ra_bootstrap_correlation_ci(local_df[predictor], local_df[outcome], method="spearman")
            correlation_rows.append({
                "outcome": outcome_label,
                "predictor": predictor_label,
                "spearman_rho": rho_stat,
                "p_value": rho_p,
                "bootstrap_ci_lo": ci_lo,
                "bootstrap_ci_hi": ci_hi,
                "n_patients": int(len(local_df)),
            })
    correlation_df = pd.DataFrame.from_records(correlation_rows)

    regression_df = _crpc_ra_fit_huber_regressions(patient_summary)

    group_test_rows: List[Dict[str, Any]] = []
    comparison_specs = [
        ("liver_containing", "Liver-containing vs non-liver"),
        ("bone_containing", "Bone-containing vs non-bone"),
        ("LN_only", "LN-only vs non-LN-only"),
        ("visceral_containing", "Visceral-containing vs non-visceral"),
    ]
    for metric_col in ("gvw_mae", "pearson_r", "median_signed_residual", "gvw_signed_residual"):
        for group_col, group_label in comparison_specs:
            group_test_rows.append(
                _crpc_ra_group_difference_test(
                    patient_summary,
                    metric_col=metric_col,
                    group_col=group_col,
                    group_label=group_label,
                )
            )
    group_test_df = pd.DataFrame.from_records(group_test_rows)

    sampling_meta.loc[patient_summary["patient_id"].tolist()].to_csv(os.path.join(analysis_out, "sampling_metadata.tsv"), sep="\t")
    met_info[met_info["patient_id"].isin(set(patient_summary["patient_id"]))].to_csv(os.path.join(analysis_out, "met_metadata.tsv"), sep="\t")
    patient_summary.to_csv(os.path.join(analysis_out, "patient_summary.tsv"), sep="\t", index=False)
    gene_rows_df.to_csv(os.path.join(analysis_out, "patient_gene_heterogeneity.tsv"), sep="\t", index=False)
    comparator_df.to_csv(os.path.join(analysis_out, "closest_truth_mae.tsv"), sep="\t", index=False)
    correlation_df.to_csv(os.path.join(analysis_out, "correlation_tests.tsv"), sep="\t", index=False)
    regression_df.to_csv(os.path.join(analysis_out, "robust_regression.tsv"), sep="\t", index=False)
    group_test_df.to_csv(os.path.join(analysis_out, "composition_group_tests.tsv"), sep="\t", index=False)
    if not quartile_summary.empty:
        quartile_summary.to_csv(os.path.join(analysis_out, "heterogeneity_quartiles.tsv"), sep="\t", index=False)
    if not pathway_df.empty:
        pathway_df.to_csv(os.path.join(analysis_out, "pathway_summary.tsv"), sep="\t", index=False)

    maybe(
        _plot_crpc_ra_summary_heatmap,
        overwrite,
        patient_summary,
        os.path.join(analysis_out, "patient_tissue_accuracy_heatmap"),
    )
    maybe(
        _plot_crpc_ra_metric_scatter,
        overwrite,
        patient_summary,
        x_col="log1p_n_mets",
        x_label="log(1 + n_mets)",
        y_specs=(("gvw_mae", "GVW-MAE"), ("pearson_r", "Pearson r")),
        name=os.path.join(analysis_out, "accuracy_vs_n_mets"),
        title="Patient Accuracy vs Number of Sampled Metastases",
    )
    maybe(
        _plot_crpc_ra_metric_scatter,
        overwrite,
        patient_summary,
        x_col="tissue_entropy",
        x_label="Tissue entropy",
        y_specs=(("gvw_mae", "GVW-MAE"), ("pearson_r", "Pearson r")),
        name=os.path.join(analysis_out, "accuracy_vs_tissue_entropy"),
        title="Patient Accuracy vs Tissue-Source Heterogeneity",
    )
    maybe(
        _plot_crpc_ra_metric_scatter,
        overwrite,
        patient_summary,
        x_col="dominant_tissue_fraction",
        x_label="Dominant tissue fraction",
        y_specs=(("gvw_mae", "GVW-MAE"), ("pearson_r", "Pearson r")),
        name=os.path.join(analysis_out, "accuracy_vs_dominant_tissue_fraction"),
        title="Patient Accuracy vs Dominant Tissue Fraction",
    )
    heterogeneity_plot_summary = patient_summary.loc[
        pd.to_numeric(patient_summary["n_mets_expr"], errors="coerce") > 1
    ].copy()
    maybe(
        _plot_crpc_ra_metric_scatter,
        overwrite,
        heterogeneity_plot_summary,
        x_col="gvw_met_sd",
        x_label="GVW-weighted met SD",
        y_specs=(("gvw_mae", "GVW-MAE"), ("pearson_r", "Pearson r")),
        name=os.path.join(analysis_out, "accuracy_vs_met_heterogeneity"),
        title="Patient Accuracy vs Met-Level Expression Heterogeneity",
    )
    maybe(
        _plot_crpc_ra_boxstrip,
        overwrite,
        patient_summary,
        category_col="composition_class",
        y_specs=(("gvw_mae", "GVW-MAE"), ("pearson_r", "Pearson r"), ("gvw_signed_residual", "GVW signed residual")),
        name=os.path.join(analysis_out, "accuracy_by_composition_class"),
        title="Patient Accuracy by Tissue Composition",
    )
    maybe(
        _plot_crpc_ra_boxstrip,
        overwrite,
        patient_summary,
        category_col="composition_class",
        y_specs=(("median_signed_residual", "Median signed residual"), ("gvw_signed_residual", "GVW signed residual")),
        name=os.path.join(analysis_out, "signed_residual_by_composition_class"),
        title="Signed Residual Direction by Tissue Composition",
    )
    if not quartile_summary.empty:
        maybe(
            _plot_crpc_ra_quartile_error,
            overwrite,
            quartile_summary,
            os.path.join(analysis_out, "absolute_error_vs_met_sd_quartiles"),
        )
    if not comparator_df.empty:
        maybe(
            _plot_crpc_ra_closest_truth_heatmap,
            overwrite,
            comparator_df,
            os.path.join(analysis_out, "closest_truth_comparator_rank_heatmap"),
        )
    if not pathway_df.empty:
        maybe(
            _plot_crpc_ra_pathway_truth_scatter,
            overwrite,
            pathway_df,
            os.path.join(analysis_out, "pathway_scores_vs_average_truth"),
        )
        maybe(
            _plot_crpc_ra_pathway_scatter,
            overwrite,
            pathway_df,
            x_col="tissue_entropy",
            x_label="Tissue entropy",
            name=os.path.join(analysis_out, "pathway_residual_vs_tissue_entropy"),
            title="Pathway Residuals vs Tissue Entropy",
        )
        maybe(
            _plot_crpc_ra_pathway_scatter,
            overwrite,
            pathway_df,
            x_col="met_score_sd",
            x_label="Met-level pathway SD",
            name=os.path.join(analysis_out, "pathway_residual_vs_met_score_sd"),
            title="Pathway Residuals vs Pathway Heterogeneity",
        )
        maybe(
            _plot_crpc_ra_pathway_boxstrip,
            overwrite,
            pathway_df,
            os.path.join(analysis_out, "pathway_residuals_by_composition_class"),
        )

    print(
        f"    CRPC-RA metastasis composition: {len(patient_summary)} patients, "
        f"{len(gene_rows_df)} patient-gene rows"
    )
