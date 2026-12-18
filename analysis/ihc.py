"""Agreement of predicted expression with immunohistochemistry scores (CRPC-RA, BLCA-RA)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from analysis.analysis_utils import ensure_dir, format_pval, load_palette, MIN_CORRELATION_N
from analysis.plot_utils import add_tfx_size_legend
from analysis.estimands import aor_bound
from analysis.common import (
    ambiguous_sample_mask_for_gene,
    build_prefix_map,
    crpc_ra_display_subtypes,
    maybe,
    require_relative_input_path,
)

__all__ = ['IHC_FILES', 'ihc_heatmap', 'run_ihc_analysis']


# ---------------------------------------------------------------------------
# IHC correlation analysis
# ---------------------------------------------------------------------------

# Cohorts with IHC protein scoring data in reference/.
IHC_FILES: Dict[str, str] = {
    "BLCA-RA": "reference/BLCA-RA_IHC-Scores.tsv",
    "CRPC-RA": "reference/CRPC-RA_IHC-Scores.tsv",
}

# Protein → gene name mapping for cases where they differ.
_IHC_PROTEIN_TO_GENE: Dict[str, str] = {
    "PSA": "KLK3",
}


def _ihc_scatter(
    ihc_vals: np.ndarray,
    expr_vals: np.ndarray,
    sample_names: Sequence[str],
    protein: str,
    gene: str,
    expr_label: str,
    name: str,
    *,
    subtypes_df: Optional[pd.DataFrame] = None,
    tfx_dict: Optional[Dict[str, float]] = None,
    ambiguous_mask: Optional[pd.Series] = None,
) -> None:
    """Scatter: IHC protein score vs RNA-Seq expression (truth or predicted)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    from scipy.stats import spearmanr, t as t_dist

    if ambiguous_mask is not None:
        mask_series = ambiguous_mask.reindex(pd.Index(sample_names)).fillna(False)
        confident = ~mask_series.to_numpy(dtype=bool)
    else:
        mask_series = pd.Series(False, index=pd.Index(sample_names))
        confident = np.ones(len(sample_names), dtype=bool)

    if int(confident.sum()) >= MIN_CORRELATION_N:
        rho_result = spearmanr(ihc_vals[confident], expr_vals[confident])
        rho_val = float(rho_result.statistic)
        p_val = float(rho_result.pvalue)
        fit_x = ihc_vals[confident]
        fit_y = expr_vals[confident]
    else:
        rho_val = np.nan
        p_val = np.nan
        fit_x = np.array([], dtype=np.float64)
        fit_y = np.array([], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    pal = load_palette()
    seen_subtypes: set[str] = set()
    point_x: List[float] = []
    point_y: List[float] = []
    for sample_name, ihc_val, expr_val in zip(sample_names, ihc_vals, expr_vals):
        is_ambiguous = bool(mask_series.get(sample_name, False))
        subtype = "Unknown"
        color = "#999999"
        marker = "o"
        if subtypes_df is not None and sample_name in subtypes_df.index:
            if "subtype" in subtypes_df.columns:
                subtype = str(subtypes_df.loc[sample_name, "subtype"])
            color = pal.get(subtype, "#999999")
            if "status" in subtypes_df.columns and str(subtypes_df.loc[sample_name, "status"]) == "holdout":
                marker = "D"
        seen_subtypes.add(subtype)
        size = max(30, (tfx_dict or {}).get(sample_name, 1.0) * 300)
        if is_ambiguous:
            ax.scatter(
                ihc_val,
                expr_val,
                s=size,
                facecolors="none",
                edgecolors=color,
                marker=marker,
                linewidths=2.0,
                alpha=1.0,
                zorder=4,
            )
        else:
            ax.scatter(
                ihc_val,
                expr_val,
                s=size,
                c=color,
                marker=marker,
                edgecolors="black",
                linewidths=0.5,
                alpha=0.78,
                zorder=3,
            )
        point_x.append(float(ihc_val))
        point_y.append(float(expr_val))

    # An IHC score and log2(CPM+1) are different scales, so each axis is fitted to its own values;
    # the limits are fixed from the points so that the fit line and its band cross the whole panel.
    ax.margins(0.08)
    ax.autoscale_view()
    x_limits, y_limits = ax.get_xlim(), ax.get_ylim()
    if len(fit_x) >= MIN_CORRELATION_N and float(np.ptp(fit_x)) > 0.0:
        coeffs = np.polyfit(fit_x, fit_y, 1)
        x_line = np.linspace(x_limits[0], x_limits[1], 100)
        fit_fn = np.poly1d(coeffs)
        ax.plot(x_line, np.polyval(coeffs, x_line), "k-", lw=1, zorder=1)

        n = len(fit_x)
        if n >= MIN_CORRELATION_N:
            x_vals = np.asarray(fit_x, dtype=np.float64)
            y_vals = np.asarray(fit_y, dtype=np.float64)
            residuals = y_vals - fit_fn(x_vals)
            s_err = np.sqrt(np.sum(residuals ** 2) / (n - 2))
            mean_x = np.mean(x_vals)
            sxx = np.sum((x_vals - mean_x) ** 2)
            if sxx > 0:
                t_val = t_dist.ppf(0.975, n - 2)
                y_line = fit_fn(x_line)
                ci = t_val * s_err * np.sqrt(1 / n + (x_line - mean_x) ** 2 / sxx)
                ax.fill_between(
                    x_line,
                    y_line - ci,
                    y_line + ci,
                    color="gray",
                    alpha=0.25,
                    zorder=0,
                )

    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))

    handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=pal.get(subtype, "#999999"), markeredgecolor="black",
            markersize=8, label=subtype,
        )
        for subtype in sorted(seen_subtypes)
    ]
    if handles:
        ax.legend(handles=handles, title="Subtype", bbox_to_anchor=(1.02, 1),
                  loc="upper left", fontsize=8)

    ax.set_xlabel(f"IHC Score ({protein})")
    ax.set_ylabel(f"{expr_label} log\u2082(CPM+1) ({gene})")
    ax.set_title(f"{protein} IHC vs {expr_label} — {gene}")
    if np.isfinite(rho_val) and np.isfinite(p_val):
        spearman_line = f"Spearman ρ = {rho_val:.3f}  ({format_pval(p_val)})"
    else:
        spearman_line = "Spearman ρ = NA  (p=NA)"
    note_lines = [spearman_line, f"n = {int(confident.sum()) if ambiguous_mask is not None else len(ihc_vals)}"]
    if ambiguous_mask is not None and int(mask_series.sum()) > 0:
        note_lines.append(f"{int(mask_series.sum())} low-confidence excluded from fit/stats")
    fig.subplots_adjust(right=0.72)
    fig.text(
        0.74,
        0.74,
        "\n".join(note_lines),
        ha="left",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#CCCCCC"},
    )
    marker_note = []
    if ambiguous_mask is not None and int(mask_series.sum()) > 0:
        marker_note.append("Hollow = low-confidence")
    if marker_note:
        fig.text(0.74, 0.16, " ; ".join(marker_note), ha="left", va="bottom", fontsize=8)
    if tfx_dict is not None:
        add_tfx_size_legend(
            ax,
            [tfx_dict.get(sample_name, np.nan) for sample_name in sample_names],
            bbox_to_anchor=(1.18, 0.28),
            min_size=30.0,
            scale=300.0,
            default_size=300.0,
        )
    ax.set_box_aspect(1)

    fig.tight_layout()
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def ihc_heatmap(
    rho_df: pd.DataFrame,
    name: str,
    title: str = "IHC Correlation",
) -> None:
    """Heatmap: 3 columns of Spearman rho (truth vs IHC, pred vs IHC, truth vs pred)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.colors import TwoSlopeNorm

    proteins = rho_df["protein"].tolist()
    data = rho_df[["rho_truth_ihc", "rho_pred_ihc", "rho_truth_pred"]].values

    fig, ax = plt.subplots(figsize=(4, max(3, 0.4 * len(proteins) + 1)))

    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    cmap = LinearSegmentedColormap.from_list(
        "proteus_black_center_diverging",
        ["#2166AC", "#000000", "#B2182B"],
        N=256,
    )
    im = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Truth vs IHC", "Pred vs IHC", "Truth vs Pred"],
                       rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(proteins)))
    ax.set_yticklabels(proteins, fontsize=9)

    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, label="Spearman \u03c1", shrink=0.8)

    fig.tight_layout()
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def run_ihc_analysis(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    cohort: str,
    out_dir: str,
    *,
    ci_lo_wide: Optional[pd.DataFrame] = None,
    ci_hi_wide: Optional[pd.DataFrame] = None,
    activity_odds_ratio_wide: Optional[pd.DataFrame] = None,
    lower_threshold: Optional[float] = None,
    upper_threshold: Optional[float] = None,
    active_confidence_wide: Optional[pd.DataFrame] = None,
    active_threshold: Optional[float] = None,
    subtypes_df: Optional[pd.DataFrame] = None,
    tfx_dict: Optional[Dict[str, float]] = None,
    dim_ambiguous: bool = False,
    overwrite: bool = False,
) -> None:
    """IHC correlation analysis for cohorts with IHC protein scoring data.

    For each protein with IHC data that maps to a gene in the truth/prediction
    set, produces scatter plots (IHC vs truth, IHC vs pred) and a summary
    heatmap showing three columns of Spearman rho per protein:
      - Truth RNA-Seq vs IHC score
      - Predicted expression vs IHC score
      - Truth RNA-Seq vs predicted expression
    """
    from scipy.stats import spearmanr

    ihc_rel = IHC_FILES.get(cohort)
    if ihc_rel is None:
        return
    ihc_path = require_relative_input_path(
        ihc_rel,
        description=f"IHC scores for {cohort}",
    )

    ihc_out = ensure_dir(os.path.join(out_dir, "IHC"))
    print(f"    ── IHC correlation ({cohort}) ──")
    display_subtypes_df = crpc_ra_display_subtypes(subtypes_df) if cohort == "CRPC-RA" else subtypes_df

    ihc_df = pd.read_csv(ihc_path, sep="\t")
    # Strip whitespace from sample names (some IHC files have trailing spaces)
    ihc_df["sample"] = ihc_df["sample"].str.strip()
    ihc_df = ihc_df.set_index("sample")

    # Parse protein columns: use _mean columns (or _final for PSA).
    proteins: List[str] = []
    ihc_col_map: Dict[str, str] = {}
    for col in ihc_df.columns:
        if col.endswith("_mean"):
            protein = col[:-5]
            proteins.append(protein)
            ihc_col_map[protein] = col
        elif col == "PSA_final":
            proteins.append("PSA")
            ihc_col_map["PSA"] = col

    # Map bare IHC sample names → prefixed truth/pred column names
    pmap = build_prefix_map(truth_wide.columns, cohort)

    rows: List[Dict[str, Any]] = []
    rows_gated: List[Dict[str, Any]] = []
    for protein in proteins:
        gene = _IHC_PROTEIN_TO_GENE.get(protein, protein)
        if gene not in truth_wide.index or gene not in pred_wide.index:
            continue

        col = ihc_col_map[protein]
        ihc_series = pd.to_numeric(ihc_df[col], errors="coerce")

        # Align samples across IHC, truth, and pred
        ihc_vals, truth_vals, pred_vals = [], [], []
        aligned_samples: List[str] = []
        for sample_bare, ihc_val in ihc_series.items():
            if not np.isfinite(ihc_val):
                continue
            prefixed = pmap.get(str(sample_bare), str(sample_bare))
            if prefixed in truth_wide.columns and prefixed in pred_wide.columns:
                t_val = float(truth_wide.loc[gene, prefixed])
                p_val = float(pred_wide.loc[gene, prefixed])
                if np.isfinite(t_val) and np.isfinite(p_val):
                    ihc_vals.append(ihc_val)
                    truth_vals.append(t_val)
                    pred_vals.append(p_val)
                    aligned_samples.append(prefixed)

        if len(ihc_vals) < MIN_CORRELATION_N:
            continue

        ihc_arr = np.array(ihc_vals, dtype=np.float64)
        truth_arr = np.array(truth_vals, dtype=np.float64)
        pred_arr = np.array(pred_vals, dtype=np.float64)

        # Scatter dimming preserves the existing dim_ambiguous behaviour and
        # the passed activity thresholds; correlation gating (below) always
        # uses the run's fixed |AOR| abstention band (--aor_threshold).
        scatter_ambiguous_mask = None
        if dim_ambiguous:
            scatter_ambiguous_mask = ambiguous_sample_mask_for_gene(
                activity_odds_ratio_wide,
                gene,
                aligned_samples,
                lower_threshold=lower_threshold,
                upper_threshold=upper_threshold,
            )

        # AOR-gated selection: drop points inside the run's fixed |AOR| band.
        gated_ambiguous_mask = (
            ambiguous_sample_mask_for_gene(
                activity_odds_ratio_wide,
                gene,
                aligned_samples,
                lower_threshold=-aor_bound(),
                upper_threshold=aor_bound(),
            )
            if activity_odds_ratio_wide is not None
            else None
        )
        gated_confident = (
            ~gated_ambiguous_mask.to_numpy(dtype=bool)
            if gated_ambiguous_mask is not None
            else np.ones(len(aligned_samples), dtype=bool)
        )
        n_low_confidence = int(len(aligned_samples) - int(gated_confident.sum()))

        # Ungated correlations use every aligned point.
        rows.append({
            "protein": protein,
            "gene": gene,
            "n": len(ihc_arr),
            "n_low_confidence": n_low_confidence,
            "rho_truth_ihc": float(spearmanr(truth_arr, ihc_arr).statistic),
            "rho_pred_ihc": float(spearmanr(pred_arr, ihc_arr).statistic),
            "rho_truth_pred": float(spearmanr(truth_arr, pred_arr).statistic),
        })

        # AOR-gated correlations drop the low-confidence points first.
        n_gated = int(gated_confident.sum())
        if n_gated >= MIN_CORRELATION_N:
            g_truth_ihc = float(spearmanr(truth_arr[gated_confident], ihc_arr[gated_confident]).statistic)
            g_pred_ihc = float(spearmanr(pred_arr[gated_confident], ihc_arr[gated_confident]).statistic)
            g_truth_pred = float(spearmanr(truth_arr[gated_confident], pred_arr[gated_confident]).statistic)
        else:
            g_truth_ihc = np.nan
            g_pred_ihc = np.nan
            g_truth_pred = np.nan
        rows_gated.append({
            "protein": protein,
            "gene": gene,
            "n": n_gated,
            "n_dropped_low_confidence": n_low_confidence,
            "rho_truth_ihc": g_truth_ihc,
            "rho_pred_ihc": g_pred_ihc,
            "rho_truth_pred": g_truth_pred,
        })

        # Per-protein scatter plots
        maybe(_ihc_scatter, overwrite,
             ihc_arr, truth_arr, aligned_samples, protein, gene, "Truth",
             os.path.join(ihc_out, f"truth_vs_ihc_{protein}"),
                             subtypes_df=display_subtypes_df, tfx_dict=tfx_dict, ambiguous_mask=scatter_ambiguous_mask)
        maybe(_ihc_scatter, overwrite,
             ihc_arr, pred_arr, aligned_samples, protein, gene, "Predicted",
             os.path.join(ihc_out, f"pred_vs_ihc_{protein}"),
                             subtypes_df=display_subtypes_df, tfx_dict=tfx_dict, ambiguous_mask=scatter_ambiguous_mask)

    if not rows:
        print("    [skip] No IHC-gene matches found")
        return

    rho_df = pd.DataFrame(rows)
    rho_df.to_csv(os.path.join(ihc_out, "ihc_correlations.tsv"),
                  sep="\t", index=False)
    rho_gated_df = pd.DataFrame(rows_gated)
    rho_gated_df.to_csv(os.path.join(ihc_out, "ihc_correlations_aor_gated.tsv"),
                        sep="\t", index=False)
    print(f"    IHC correlations: {len(rows)} proteins (all samples, and without those with |AOR| <= {aor_bound():g})")

    # Summary heatmaps: all samples, and with the samples inside the run's |AOR| band dropped.
    maybe(ihc_heatmap, overwrite, rho_df,
           os.path.join(ihc_out, "ihc_correlation_heatmap"),
           title=f"IHC Correlation — {cohort}")
    maybe(ihc_heatmap, overwrite, rho_gated_df,
           os.path.join(ihc_out, "ihc_correlation_heatmap_aor_gated"),
           title=f"IHC Correlation (|AOR| > {aor_bound():g} only) — {cohort}")
