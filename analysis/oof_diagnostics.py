"""Diagnostics of held-out-fold predictions: residual, interval and activity-odds-ratio behaviour by gene and sample."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import ensure_dir, format_pval, mdn_pit_values_wide, MIN_CORRELATION_N, PROJECT_ROOT
from analysis.plot_utils import plot_pit_histogram
from analysis.common import load_filtered_subtypes_for_reference, maybe, MDN_PARAM_KEYS, require_existing_path

__all__ = ['generic_correlation_values', 'nice_square_ticks', 'truth_pred_correlation_values', 'write_oof_validation_diagnostics']


def _load_mane_gene_meta_features() -> pd.DataFrame:
    """Load MANE-derived gene meta-features for OOF error diagnostics."""
    path = PROJECT_ROOT / "reference" / "MANE.GRCh38.v1.3.UniversalReference.tsv"
    require_existing_path(path, description="MANE gene metadata table")
    meta = pd.read_csv(path, sep="\t")
    required = {"symbol", "chr_start", "chr_end", "NumExons", "mRNA_size", "transcript_length"}
    missing = required.difference(meta.columns)
    if missing:
        raise ValueError(f"MANE reference is missing required columns: {sorted(missing)}")

    out = meta[["symbol", "chr_start", "chr_end", "NumExons", "mRNA_size", "transcript_length"]].copy()
    out = out.rename(
        columns={
            "symbol": "gene",
            "NumExons": "num_exons",
            "mRNA_size": "coding_length",
            "transcript_length": "transcript_length",
        }
    )
    out["gene_length"] = (
        pd.to_numeric(out["chr_end"], errors="coerce")
        - pd.to_numeric(out["chr_start"], errors="coerce")
        + 1.0
    ).abs()
    for column in ("num_exons", "coding_length", "transcript_length", "gene_length"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.drop_duplicates(subset="gene", keep="first").set_index("gene")
    return out[["num_exons", "gene_length", "coding_length", "transcript_length"]]


def _flatten_oof_diagnostics(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    ci_lo_wide: Optional[pd.DataFrame],
    ci_hi_wide: Optional[pd.DataFrame],
    activity_odds_ratio_wide: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Build a gene-sample diagnostic table from aligned OOF prediction surfaces."""
    common_genes = truth_wide.index.intersection(pred_wide.index)
    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    if ci_lo_wide is not None:
        common_genes = common_genes.intersection(ci_lo_wide.index)
        common_samples = common_samples.intersection(ci_lo_wide.columns)
    if ci_hi_wide is not None:
        common_genes = common_genes.intersection(ci_hi_wide.index)
        common_samples = common_samples.intersection(ci_hi_wide.columns)
    if activity_odds_ratio_wide is not None:
        common_genes = common_genes.intersection(activity_odds_ratio_wide.index)
        common_samples = common_samples.intersection(activity_odds_ratio_wide.columns)
    common_samples = pd.Index([sample for sample in common_samples if not str(sample).startswith("PHT")])
    if len(common_genes) == 0 or len(common_samples) == 0:
        return pd.DataFrame()

    truth = truth_wide.loc[common_genes, common_samples].astype(float)
    pred = pred_wide.loc[common_genes, common_samples].astype(float)
    residual = pred - truth
    rows = pd.DataFrame(
        {
            "gene": np.repeat(common_genes.to_numpy(dtype=object), len(common_samples)),
            "sample": np.tile(common_samples.to_numpy(dtype=object), len(common_genes)),
            "truth": truth.to_numpy(dtype=np.float64).ravel(),
            "prediction_mean": pred.to_numpy(dtype=np.float64).ravel(),
            "signed_residual": residual.to_numpy(dtype=np.float64).ravel(),
            "absolute_residual": np.abs(residual.to_numpy(dtype=np.float64)).ravel(),
        }
    )
    if ci_lo_wide is not None and ci_hi_wide is not None:
        ci_width = (
            ci_hi_wide.loc[common_genes, common_samples].astype(float)
            - ci_lo_wide.loc[common_genes, common_samples].astype(float)
        )
        rows["ci_width"] = ci_width.to_numpy(dtype=np.float64).ravel()
    if activity_odds_ratio_wide is not None:
        activity_odds_ratio = activity_odds_ratio_wide.loc[
            common_genes, common_samples
        ].astype(float).to_numpy(dtype=np.float64).ravel()
        rows["activity_odds_ratio"] = activity_odds_ratio
        rows["absolute_activity_odds_ratio"] = np.abs(activity_odds_ratio)
    return rows.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["truth", "prediction_mean", "signed_residual", "absolute_residual"]
    )


def truth_pred_correlation_values(
    truth_values: Sequence[float],
    pred_values: Sequence[float],
) -> Tuple[int, float, float, float, float]:
    """Return n, Pearson r/p, and Spearman rho/p for finite paired values."""
    from scipy.stats import pearsonr, spearmanr

    truth = np.asarray(truth_values, dtype=np.float64)
    pred = np.asarray(pred_values, dtype=np.float64)
    valid = np.isfinite(truth) & np.isfinite(pred)
    truth = truth[valid]
    pred = pred[valid]
    n_pairs = int(len(truth))
    if n_pairs < MIN_CORRELATION_N:
        return n_pairs, np.nan, np.nan, np.nan, np.nan
    if float(np.ptp(truth)) == 0.0 or float(np.ptp(pred)) == 0.0:
        return n_pairs, 0.0, np.nan, 0.0, np.nan
    pearson_stat = pearsonr(truth, pred)
    spearman_stat = spearmanr(truth, pred)
    return (
        n_pairs,
        float(pearson_stat.statistic),
        float(pearson_stat.pvalue),
        float(spearman_stat.statistic),
        float(spearman_stat.pvalue),
    )


def generic_correlation_values(
    x_values: Sequence[float],
    y_values: Sequence[float],
    *,
    method: str = "spearman",
) -> Tuple[int, float, float]:
    """Return finite-pair count, correlation statistic, and p-value."""
    from scipy.stats import pearsonr, spearmanr

    x_arr = np.asarray(x_values, dtype=np.float64)
    y_arr = np.asarray(y_values, dtype=np.float64)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]
    n_pairs = int(len(x_arr))
    if n_pairs < MIN_CORRELATION_N:
        return n_pairs, np.nan, np.nan
    if float(np.ptp(x_arr)) == 0.0 or float(np.ptp(y_arr)) == 0.0:
        return n_pairs, 0.0, np.nan
    method_name = method.lower()
    if method_name == "spearman":
        result = spearmanr(x_arr, y_arr)
    elif method_name == "pearson":
        result = pearsonr(x_arr, y_arr)
    else:
        raise ValueError(f"Unsupported correlation method: {method}")
    return n_pairs, float(result.statistic), float(result.pvalue)


def nice_square_ticks(axis_lo: float, axis_hi: float, *, target_ticks: int = 5) -> np.ndarray:
    """Return rounded, human-readable ticks spanning [axis_lo, axis_hi]."""
    lo = float(axis_lo)
    hi = float(axis_hi)
    if not np.isfinite(lo) or not np.isfinite(hi):
        return np.array([0.0, 1.0], dtype=np.float64)
    if hi <= lo:
        hi = lo + 1.0

    span = hi - lo
    raw_step = span / max(target_ticks - 1, 1)
    step_power = float(10.0 ** np.floor(np.log10(max(raw_step, 1e-12))))
    step = step_power
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        candidate = step_power * mult
        if candidate >= raw_step:
            step = candidate
            break

    tick_lo = float(np.floor(lo / step) * step)
    tick_hi = float(np.ceil(hi / step) * step)
    ticks = np.arange(tick_lo, tick_hi + 0.5 * step, step, dtype=np.float64)

    while ticks.size > 7:
        step *= 2.0
        tick_lo = float(np.floor(lo / step) * step)
        tick_hi = float(np.ceil(hi / step) * step)
        ticks = np.arange(tick_lo, tick_hi + 0.5 * step, step, dtype=np.float64)

    return np.round(ticks, 10)


def _plot_diagnostic_scatter(
    x_values: pd.Series,
    y_values: pd.Series,
    name: str,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    log_x: bool = False,
) -> None:
    """Binned diagnostic summary for OOF residuals versus uncertainty/activity surfaces."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    _ensure_dir_for_plot = os.path.dirname(name)
    if _ensure_dir_for_plot:
        os.makedirs(_ensure_dir_for_plot, exist_ok=True)
    x = pd.to_numeric(x_values, errors="coerce")
    y = pd.to_numeric(y_values, errors="coerce")
    valid = x.notna() & y.notna()
    if log_x:
        valid = valid & (x > 0.0)
    if int(valid.sum()) < MIN_CORRELATION_N:
        return
    x = x.loc[valid]
    y = y.loc[valid]
    rho = np.nan
    p_value = np.nan
    if float(np.ptp(x.values)) > 0.0 and float(np.ptp(y.values)) > 0.0:
        corr = spearmanr(x.values, y.values)
        rho = float(corr.statistic)
        p_value = float(corr.pvalue)

    x_arr = x.to_numpy(dtype=np.float64)
    y_arr = y.to_numpy(dtype=np.float64)
    if log_x:
        bin_edges = np.geomspace(float(x_arr.min()), float(x_arr.max()), num=25)
    else:
        quantiles = np.linspace(0.0, 1.0, num=25, dtype=np.float64)
        bin_edges = np.quantile(x_arr, quantiles)
        bin_edges = np.unique(bin_edges)
        if bin_edges.size < 3:
            bin_edges = np.linspace(float(x_arr.min()), float(x_arr.max()), num=25)

    if bin_edges.size < 3:
        return

    centers: List[float] = []
    medians: List[float] = []
    lo_band: List[float] = []
    hi_band: List[float] = []
    counts: List[int] = []
    for left_edge, right_edge in zip(bin_edges[:-1], bin_edges[1:]):
        if log_x:
            in_bin = (x_arr >= float(left_edge)) & (x_arr <= float(right_edge))
        else:
            in_bin = (x_arr >= float(left_edge)) & (x_arr <= float(right_edge))
        if int(in_bin.sum()) < 25:
            continue
        y_bin = y_arr[in_bin]
        if not np.isfinite(y_bin).any():
            continue
        centers.append(float(np.median(x_arr[in_bin])))
        medians.append(float(np.median(y_bin)))
        lo_band.append(float(np.quantile(y_bin, 0.25)))
        hi_band.append(float(np.quantile(y_bin, 0.75)))
        counts.append(int(in_bin.sum()))

    if not centers:
        return

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    if int(valid.sum()) > 5000:
        sample_idx = np.linspace(0, int(valid.sum()) - 1, num=5000, dtype=int)
        x_plot = x_arr[sample_idx]
        y_plot = y_arr[sample_idx]
    else:
        x_plot = x_arr
        y_plot = y_arr
    ax.scatter(
        x_plot,
        y_plot,
        s=6,
        color="#A9A9A9",
        alpha=0.10,
        edgecolors="none",
        rasterized=True,
    )
    ax.fill_between(centers, lo_band, hi_band, color="#4C78A8", alpha=0.24, linewidth=0.0)
    ax.plot(centers, medians, color="#1F4E79", linewidth=2.0)
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=1.0)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.text(
        0.03,
        0.97,
        f"Spearman rho = {rho:.3f}\n{format_pval(p_value) if np.isfinite(p_value) else 'p=NA'}\nn = {int(valid.sum()):,}\nBins = {len(centers)}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#CCCCCC"},
    )
    fig.tight_layout()
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_diagnostic_distribution(
    values: pd.Series,
    name: str,
    *,
    xlabel: str,
    title: str,
    lower_threshold: Optional[float] = None,
    upper_threshold: Optional[float] = None,
) -> None:
    """Histogram diagnostic with optional AOR threshold markers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _ensure_dir_for_plot = os.path.dirname(name)
    if _ensure_dir_for_plot:
        os.makedirs(_ensure_dir_for_plot, exist_ok=True)
    vals = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size < 10:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.hist(vals, bins=80, color="#4C78A8", alpha=0.72, edgecolor="white", linewidth=0.2)
    if lower_threshold is not None and np.isfinite(lower_threshold):
        ax.axvline(float(lower_threshold), color="#CC3311", linestyle="--", linewidth=1.4, label="Inactive threshold")
    if upper_threshold is not None and np.isfinite(upper_threshold):
        ax.axvline(float(upper_threshold), color="#228833", linestyle="--", linewidth=1.4, label="Active threshold")
    if lower_threshold is not None or upper_threshold is not None:
        ax.legend(fontsize=8, loc="best")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Gene-sample pairs")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_tfx_vs_gene_rmse(
    sample_df: pd.DataFrame,
    name: str,
    *,
    title: str,
) -> None:
    """Scatter patient TFx against per-sample RMSE across genes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = os.path.dirname(name)
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)

    plot_df = sample_df[["tfx", "gene_rmse"]].copy()
    plot_df["tfx"] = pd.to_numeric(plot_df["tfx"], errors="coerce")
    plot_df["gene_rmse"] = pd.to_numeric(plot_df["gene_rmse"], errors="coerce")
    plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(plot_df) < 2:
        return

    rho = np.nan
    p_value = np.nan
    if len(plot_df) >= MIN_CORRELATION_N and float(np.ptp(plot_df["tfx"].values)) > 0.0 and float(np.ptp(plot_df["gene_rmse"].values)) > 0.0:
        _, rho, p_value = generic_correlation_values(
            plot_df["tfx"].values,
            plot_df["gene_rmse"].values,
            method="spearman",
        )

    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    ax.scatter(
        plot_df["tfx"].values,
        plot_df["gene_rmse"].values,
        s=42,
        color="#4C78A8",
        edgecolor="black",
        linewidth=0.4,
        alpha=0.85,
        zorder=3,
    )
    if len(plot_df) >= 2 and float(np.ptp(plot_df["tfx"].values)) > 0.0:
        slope, intercept = np.polyfit(plot_df["tfx"].values, plot_df["gene_rmse"].values, 1)
        x_line = np.linspace(float(plot_df["tfx"].min()), float(plot_df["tfx"].max()), num=100)
        ax.plot(x_line, slope * x_line + intercept, color="#1F4E79", linewidth=1.6, zorder=2)
    ax.set_xlabel("Tumor fraction (TFx)")
    ax.set_ylabel("Sample-level gene RMSE")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(color="#E5E5E5", linewidth=0.8)
    annotation = [f"n = {len(plot_df)}"]
    if np.isfinite(rho):
        annotation.append(f"Spearman rho = {rho:.3f}")
    if np.isfinite(p_value):
        annotation.append(format_pval(p_value))
    ax.text(
        0.03,
        0.97,
        "\n".join(annotation),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#CCCCCC"},
    )
    fig.tight_layout()
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _save_pit_diagnostics(
    truth_wide: pd.DataFrame,
    mdn_tables: Dict[str, Optional[pd.DataFrame]],
    out_dir: str,
    *,
    overwrite: bool,
    title: str,
) -> None:
    """Write MDN PIT values, summary statistics, and histogram diagnostics."""
    if not all(mdn_tables.get(key) is not None for key in MDN_PARAM_KEYS):
        print("  [skip] PIT diagnostics: MDN parameter surfaces unavailable")
        return

    pit_values = mdn_pit_values_wide(
        truth_wide,
        mdn_tables["p0_wide"],
        mdn_tables["pi_gamma_wide"],
        mdn_tables["pi_normal_wide"],
        mdn_tables["gamma_beta_wide"],
        mdn_tables["normal_mean_wide"],
        mdn_tables["normal_stdev_wide"],
    )
    pit_values = np.asarray(pit_values, dtype=np.float64)
    pit_values = pit_values[np.isfinite(pit_values)]
    pit_values = pit_values[(pit_values >= 0.0) & (pit_values <= 1.0)]
    if pit_values.size == 0:
        print("  [skip] PIT diagnostics: no finite PIT values")
        return

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"pit": pit_values}).to_csv(
        os.path.join(out_dir, "pit_values.tsv"),
        sep="\t",
        index=False,
    )
    summary = pd.DataFrame(
        [
            {
                "n": int(pit_values.size),
                "mean": float(np.mean(pit_values)),
                "variance": float(np.var(pit_values)),
                "q05": float(np.quantile(pit_values, 0.05)),
                "q50": float(np.quantile(pit_values, 0.50)),
                "q95": float(np.quantile(pit_values, 0.95)),
            }
        ]
    )
    summary.to_csv(os.path.join(out_dir, "pit_summary.tsv"), sep="\t", index=False)
    maybe(
        plot_pit_histogram,
        overwrite,
        pit_values,
        os.path.join(out_dir, "pit_histogram"),
        title=title,
    )


def write_oof_validation_diagnostics(
    cv_full: Dict[str, Any],
    cohort_map: Dict[str, str],
    out_dir: str,
    *,
    overwrite: bool,
    activity_threshold_summary: Optional[Dict[str, Any]],
) -> None:
    """Write OOF residual, AOR, CI-width, PIT, and gene-meta diagnostics."""
    truth_wide = cv_full.get("truth_wide")
    pred_wide = cv_full.get("pred_wide")
    if truth_wide is None or pred_wide is None:
        print("  [skip] OOF diagnostics: truth/prediction surfaces unavailable")
        return
    ci_lo_wide = cv_full.get("ci_lo_wide")
    ci_hi_wide = cv_full.get("ci_hi_wide")
    activity_odds_ratio_wide = cv_full.get("activity_odds_ratio_wide")
    lower_threshold = (
        float(activity_threshold_summary["lower_threshold"])
        if activity_threshold_summary is not None else None
    )
    upper_threshold = (
        float(activity_threshold_summary["upper_threshold"])
        if activity_threshold_summary is not None else None
    )
    gene_meta = _load_mane_gene_meta_features()

    diagnostic_specs: List[Tuple[str, str, Tuple[str, ...]]] = [
        ("OOF_CRPC-RA", "CRPC-RA", ("CRPC-RA",)),
        ("OOF_SCLC", "SCLC", ("SCLC",)),
        ("OOF_Patient", "Patient", ("CRPC-RA", "SCLC")),
    ]
    summary_rows: List[Dict[str, Any]] = []
    for label, cohort_label, cohorts in diagnostic_specs:
        samples = [sample for sample in pred_wide.columns if cohort_map.get(str(sample)) in cohorts]
        samples = [sample for sample in samples if sample in truth_wide.columns]
        if len(samples) < 2:
            continue

        diag_dir = ensure_dir(os.path.join(out_dir, label))
        pair_df = _flatten_oof_diagnostics(
            truth_wide[samples],
            pred_wide[samples],
            ci_lo_wide[samples] if ci_lo_wide is not None else None,
            ci_hi_wide[samples] if ci_hi_wide is not None else None,
            activity_odds_ratio_wide[samples] if activity_odds_ratio_wide is not None else None,
        )
        if pair_df.empty:
            continue

        pair_summary = {
            "label": label,
            "cohort": cohort_label,
            "n_pairs": int(len(pair_df)),
            "n_genes": int(pair_df["gene"].nunique()),
            "n_samples": int(pair_df["sample"].nunique()),
            "mean_signed_residual": float(pair_df["signed_residual"].mean()),
            "median_signed_residual": float(pair_df["signed_residual"].median()),
            "mean_absolute_residual": float(pair_df["absolute_residual"].mean()),
            "median_absolute_residual": float(pair_df["absolute_residual"].median()),
            "rmse": float(np.sqrt(np.mean(np.square(pair_df["signed_residual"].values)))),
        }
        maybe(
            _plot_diagnostic_distribution,
            overwrite,
            pair_df["signed_residual"],
            os.path.join(diag_dir, "signed_residual_distribution"),
            xlabel="Signed residual (prediction - truth)",
            title=f"{label}: signed residual distribution",
        )
        if "activity_odds_ratio" in pair_df.columns:
            maybe(
                _plot_diagnostic_scatter,
                overwrite,
                pair_df["activity_odds_ratio"],
                pair_df["absolute_residual"],
                os.path.join(diag_dir, "aor_vs_absolute_residual"),
                xlabel="Activity odds ratio",
                ylabel="Absolute residual |prediction - truth|",
                title=f"{label}: AOR vs absolute residual",
            )
            maybe(
                _plot_diagnostic_scatter,
                overwrite,
                pair_df["absolute_activity_odds_ratio"],
                pair_df["absolute_residual"],
                os.path.join(diag_dir, "absolute_aor_vs_absolute_residual"),
                xlabel="Absolute activity odds ratio",
                ylabel="Absolute residual |prediction - truth|",
                title=f"{label}: absolute AOR vs absolute residual",
            )
            maybe(
                _plot_diagnostic_distribution,
                overwrite,
                pair_df["activity_odds_ratio"],
                os.path.join(diag_dir, "aor_distribution"),
                xlabel="Activity odds ratio",
                title=f"{label}: AOR distribution",
                lower_threshold=lower_threshold,
                upper_threshold=upper_threshold,
            )
        if "ci_width" in pair_df.columns:
            maybe(
                _plot_diagnostic_scatter,
                overwrite,
                pair_df["ci_width"],
                pair_df["absolute_residual"],
                os.path.join(diag_dir, "ci_width_vs_absolute_residual"),
                xlabel="90% CI width",
                ylabel="Absolute residual |prediction - truth|",
                title=f"{label}: CI width vs absolute residual",
                log_x=True,
            )
            maybe(
                _plot_diagnostic_distribution,
                overwrite,
                pair_df["ci_width"],
                os.path.join(diag_dir, "ci_width_distribution"),
                xlabel="90% CI width",
                title=f"{label}: CI width distribution",
            )

        gene_df = pair_df.groupby("gene", sort=False).agg(
            n_pairs=("signed_residual", "size"),
            signed_residual_mean=("signed_residual", "mean"),
            rmse=("signed_residual", lambda values: float(np.sqrt(np.mean(np.square(values))))),
        )
        gene_df = gene_df.join(gene_meta, how="left")
        gene_df.to_csv(os.path.join(diag_dir, "gene_rmse_meta_features.tsv"), sep="\t")
        for feature_name, x_label, log_x in [
            ("num_exons", "Number of exons (log scale)", True),
            ("gene_length", "Gene length (bp, log scale)", True),
            ("coding_length", "MANE mRNA size (log scale)", True),
        ]:
            if feature_name in gene_df.columns:
                maybe(
                    _plot_diagnostic_scatter,
                    overwrite,
                    gene_df[feature_name],
                    gene_df["rmse"],
                    os.path.join(diag_dir, f"{feature_name}_vs_gene_rmse"),
                    xlabel=x_label,
                    ylabel="Gene-level RMSE",
                    title=f"{label}: {x_label} vs gene RMSE",
                    log_x=log_x,
                )

        sample_tfx: Dict[str, float] = {}
        for cohort_name in cohorts:
            cohort_samples = [sample_name for sample_name in samples if cohort_map.get(str(sample_name)) == cohort_name]
            if not cohort_samples:
                continue
            cohort_subtypes = load_filtered_subtypes_for_reference(
                cohort_name,
                cohort_samples,
                minimum_tfx=0.0,
                report_context=f"Calibration {cohort_name}",
            )
            if cohort_subtypes is None or "tfx" not in cohort_subtypes.columns:
                continue
            tfx_series = pd.to_numeric(cohort_subtypes["tfx"], errors="coerce")
            for sample_name, tfx_value in tfx_series.items():
                if np.isfinite(tfx_value):
                    sample_tfx[str(sample_name)] = float(tfx_value)

        sample_df = pair_df.groupby("sample", sort=False).agg(
            n_genes=("signed_residual", "size"),
            gene_rmse=("signed_residual", lambda values: float(np.sqrt(np.mean(np.square(values))))),
        )
        sample_df["tfx"] = sample_df.index.to_series().map(sample_tfx)
        maybe(
            _plot_tfx_vs_gene_rmse,
            overwrite,
            sample_df,
            os.path.join(diag_dir, "tfx_vs_gene_rmse"),
            title=f"{label}: TFx vs sample-level gene RMSE",
        )
        summary_rows.append(pair_summary)

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "oof_diagnostic_summary.tsv"), sep="\t", index=False)

    pit_truth = cv_full.get("truth_wide")
    if pit_truth is not None:
        pit_keep = [sample for sample in pit_truth.columns if not str(sample).startswith("PHT")]
        if pit_keep:
            _save_pit_diagnostics(
                pit_truth[pit_keep],
                {
                    key: (
                        cv_full.get(key)[[sample for sample in pit_keep if sample in cv_full.get(key).columns]]
                        if cv_full.get(key) is not None else None
                    )
                    for key in MDN_PARAM_KEYS
                },
                out_dir,
                overwrite=overwrite,
                title="MDN PIT — OOF",
            )
