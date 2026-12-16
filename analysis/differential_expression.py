"""Differential expression (limma-trend with PI90-derived observation weights) and gene-set enrichment."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import ensure_dir, PROJECT_ROOT
from analysis.enrichment_utils import convert_entrez_gmt as _convert_entrez_gmt, load_gmt as _load_gmt
from analysis.plot_utils import enrichment_dot_plot, volcano_plot
from analysis.common import maybe, require_existing_path

__all__ = ['GSEA_HALLMARK_GMT', 'compare_limma_designs', 'fit_limma', 'load_shortlist_sets', 'precision_weights', 'run_weighted_limma_suite']


# GMT files for GSEA
GSEA_HALLMARK_GMT = PROJECT_ROOT / "reference" / "h.all.v2026.1.Hs.symbols.gmt"
_GSEA_SHORTLIST_GMT = PROJECT_ROOT / "reference" / "gsva_genesets_shortlist.gmt"
_GSEA_SHORTLIST_SETS = {"ARG.10", "NE.10", "CCP.31"}
_ENTREZ_SYMBOL_OVERRIDES: Dict[str, str] = {
    "25859": "PART1",
}


def _run_gsea(
    de_results: pd.DataFrame,
    out_dir: str,
    overwrite: bool,
    contrast: str = "NEPC-ARPC",
    tag: str = "",
    extra_gene_sets: Optional[Dict[str, List[str]]] = None,
) -> None:
    """Run GSEA (prerank) on limma DE results using gseapy.

    Runs against Hallmark pathways and the CRPC shortlist gene sets
    (ARG.10, NE.10, CCP.31).  Saves results TSVs and enrichment dot plots.

    Parameters
    ----------
    tag : str
        Suffix appended to output subdirectory names.
    """
    import gseapy as gp

    # Build ranked gene list: gene → limma t-statistic (better ranking than logFC
    # because it accounts for variance, recommended for GSEA prerank)
    if "t" in de_results.columns:
        rank_col = "t"
    else:
        rank_col = "logFC"
    rank_series = de_results[rank_col].dropna()
    rank_series = rank_series[~rank_series.index.duplicated(keep="first")]
    rank_series = rank_series.sort_values(ascending=False)

    gsea_out = ensure_dir(os.path.join(out_dir, f"GSEA{tag}"))

    # --- (1) Hallmark pathways ---
    require_existing_path(GSEA_HALLMARK_GMT, description="Hallmark GMT")
    hallmark_sets = _load_gmt(GSEA_HALLMARK_GMT, description="Hallmark GMT")
    print(f"    GSEA Hallmark{tag}: {len(hallmark_sets)} gene sets, "
          f"{len(rank_series)} ranked genes")

    hallmark_out = ensure_dir(os.path.join(gsea_out, "Hallmark"))
    hallmark_tsv = os.path.join(hallmark_out, f"gsea_hallmark_results{tag}.tsv")

    if overwrite or not os.path.exists(hallmark_tsv):
        res_h = gp.prerank(
            rnk=rank_series,
            gene_sets=hallmark_sets,
            outdir=hallmark_out,
            min_size=10,
            max_size=500,
            permutation_num=1000,
            seed=42,
            no_plot=True,
            verbose=False,
        )
        res_h_df = res_h.res2d
        res_h_df.to_csv(hallmark_tsv, sep="\t", index=False)
        print("    Hallmark GSEA results saved")
    else:
        res_h_df = pd.read_csv(hallmark_tsv, sep="\t")

    # Enrichment dot plot
    maybe(enrichment_dot_plot, overwrite, res_h_df,
           os.path.join(hallmark_out, "enrichment_dotplot_hallmark"),
           contrast_name=contrast, title="GSEA Hallmark Pathways")

    sig_h = res_h_df[pd.to_numeric(res_h_df.get("FDR q-val", res_h_df.get("fdr", pd.Series())),
                                   errors="coerce") < 0.25]
    print(f"    Hallmark: {len(sig_h)} sets at FDR<0.25")

    # --- (2) CRPC shortlist (Entrez → Symbol) ---
    require_existing_path(_GSEA_SHORTLIST_GMT, description="shortlist GMT")
    raw_sets = _load_gmt(_GSEA_SHORTLIST_GMT, description="shortlist GMT")
    # Filter to requested sets
    raw_sets = {k: v for k, v in raw_sets.items() if k in _GSEA_SHORTLIST_SETS}
    if raw_sets:
        converted_sets = _convert_entrez_gmt(
            raw_sets,
            mane_reference_path=PROJECT_ROOT / "reference" / "MANE.GRCh38.v1.3.UniversalReference.tsv",
            overrides=_ENTREZ_SYMBOL_OVERRIDES,
        )
        for name, genes in converted_sets.items():
            print(f"    GSEA shortlist: {name} → {len(genes)} genes "
                  f"(e.g. {', '.join(genes[:4])})")

        shortlist_out = ensure_dir(os.path.join(gsea_out, "Shortlist"))
        shortlist_tsv = os.path.join(shortlist_out, f"gsea_shortlist_results{tag}.tsv")

        if overwrite or not os.path.exists(shortlist_tsv):
            res_s = gp.prerank(
                rnk=rank_series,
                gene_sets=converted_sets,
                outdir=shortlist_out,
                min_size=3,
                max_size=500,
                permutation_num=1000,
                seed=42,
                no_plot=True,
                verbose=False,
            )
            res_s_df = res_s.res2d
            res_s_df.to_csv(shortlist_tsv, sep="\t", index=False)
            print("    Shortlist GSEA results saved")
        else:
            res_s_df = pd.read_csv(shortlist_tsv, sep="\t")

        # Enrichment dot plot
        maybe(enrichment_dot_plot, overwrite, res_s_df,
               os.path.join(shortlist_out, "enrichment_dotplot_shortlist"),
               contrast_name=contrast,
               title="GSEA: ARG.10 / NE.10 / CCP.31")

        combined_out = ensure_dir(os.path.join(gsea_out, "Hallmark_Shortlist"))
        combined_df = pd.concat([res_h_df, res_s_df], axis=0, ignore_index=True)
        maybe(
            enrichment_dot_plot,
            overwrite,
            combined_df,
            os.path.join(combined_out, "enrichment_dotplot_hallmark_shortlist"),
            contrast_name=contrast,
            n_top=len(combined_df),
            title="GSEA: Hallmark + ARG.10 / NE.10 / CCP.31",
        )

        # Print per-set summary
        for _, row in res_s_df.iterrows():
            fdr_col = "FDR q-val" if "FDR q-val" in res_s_df.columns else "fdr"
            nes_col = "NES" if "NES" in res_s_df.columns else "nes"
            term_col = "Term" if "Term" in res_s_df.columns else "Name"
            print(f"      {row.get(term_col, '?')}: "
                  f"NES={float(row.get(nes_col, float('nan'))):.3f}, "
                  f"FDR={float(row.get(fdr_col, float('nan'))):.3g}")

    if extra_gene_sets:
        filtered_extra_sets = {
            set_name: list(dict.fromkeys(genes))
            for set_name, genes in extra_gene_sets.items()
            if genes
        }
        if filtered_extra_sets:
            custom_out = ensure_dir(os.path.join(gsea_out, "Custom"))
            custom_tsv = os.path.join(custom_out, f"gsea_custom_results{tag}.tsv")

            if overwrite or not os.path.exists(custom_tsv):
                res_custom = gp.prerank(
                    rnk=rank_series,
                    gene_sets=filtered_extra_sets,
                    outdir=custom_out,
                    min_size=3,
                    max_size=500,
                    permutation_num=1000,
                    seed=42,
                    no_plot=True,
                    verbose=False,
                )
                res_custom_df = res_custom.res2d
                res_custom_df.to_csv(custom_tsv, sep="\t", index=False)
                print("    Custom-signature GSEA results saved")
            else:
                res_custom_df = pd.read_csv(custom_tsv, sep="\t")

            maybe(
                enrichment_dot_plot,
                overwrite,
                res_custom_df,
                os.path.join(custom_out, "enrichment_dotplot_custom"),
                contrast_name=contrast,
                title="GSEA: custom pharmacodynamic signatures",
            )


def _run_limma_de(
    pred_wide: pd.DataFrame,
    subtypes_df: pd.DataFrame,
    out_dir: str,
    overwrite: bool,
    contrast: str = "NEPC-ARPC",
    padj_thresh: float = 0.05,
    lfc_thresh: float = 1.0,
    tag: str = "",
    weights_wide: Optional[pd.DataFrame] = None,
    apply_expression_filter: bool = True,
    block_column: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Run weighted limma-trend DE on one matrix via rpy2.

    Without ``block_column`` the design holds the contrast groups only. With
    it, every level of that column (a patient) is a blocking term, so the
    contrast is estimated within patients.
    """
    prepared = _prepare_limma_inputs(
        pred_wide,
        subtypes_df,
        contrast,
        weights_wide=weights_wide,
        apply_expression_filter=apply_expression_filter,
        block_column=block_column,
    )
    if prepared is None:
        return None

    expr = prepared["expr"]
    groups = prepared["groups"]
    groups_in_contrast = prepared["groups_in_contrast"]
    counts = {group_name: int((groups == group_name).sum()) for group_name in groups_in_contrast}
    print(
        f"    limma-trend DE: {' vs '.join(f'{counts[g]} {g}' for g in groups_in_contrast)} "
        f"({expr.shape[0]} genes)"
    )

    de_results = _execute_limma_de(
        expr,
        groups,
        contrast,
        weights=prepared["weights"],
        block=prepared["blocks"],
    )

    contrast_tag = contrast.replace("-", "_vs_")
    de_path = os.path.join(out_dir, f"limma_DE_{contrast_tag}{tag}.tsv")
    de_results.to_csv(de_path, sep="\t")
    print("    DE results saved")

    maybe(
        volcano_plot,
        overwrite,
        de_results,
        os.path.join(out_dir, f"volcano_{contrast_tag}{tag}"),
        padj_thresh=padj_thresh,
        lfc_thresh=lfc_thresh,
        contrast_name=contrast,
    )

    sig = de_results[
        (de_results["adj.P.Val"] < padj_thresh)
        & (de_results["logFC"].abs() > lfc_thresh)
    ]
    n_up = int((sig["logFC"] > 0).sum())
    n_down = int((sig["logFC"] < 0).sum())
    print(
        f"    DE summary: {len(sig)} significant genes "
        f"({n_up} {groups_in_contrast[0]}-up, {n_down} {groups_in_contrast[1]}-up) "
        f"at padj<{padj_thresh}, |logFC|>{lfc_thresh}"
    )

    return de_results


def _normalize_precision_weight_matrix(
    raw_weights_wide: Optional[pd.DataFrame],
    *,
    weight_floor: Optional[float] = None,
    weight_ceiling: Optional[float] = None,
) -> Optional[pd.DataFrame]:
    """Normalize a raw precision proxy into comparable limma observation weights.

    Limma uses weights on a relative scale, so we keep every weighted scheme on
    the same global footing by centering to a mean of 1 before any optional
    clipping and then centering again afterward. The first centering makes the
    requested clip window comparable across weighting formulas, while the second
    preserves the overall average leverage so weighted and unweighted fits
    remain directly comparable at the global scale.
    """
    if raw_weights_wide is None or raw_weights_wide.empty:
        return None

    weights = raw_weights_wide.apply(pd.to_numeric, errors="coerce")
    weight_values = weights.to_numpy(dtype=np.float64, copy=True)
    valid = np.isfinite(weight_values) & (weight_values > 0.0)
    if not bool(valid.any()):
        return None

    initial_mean = float(np.mean(weight_values[valid]))
    if not np.isfinite(initial_mean) or initial_mean <= 0.0:
        return None
    weight_values[valid] = weight_values[valid] / initial_mean
    if weight_floor is not None and weight_ceiling is not None:
        weight_values[valid] = np.clip(weight_values[valid], float(weight_floor), float(weight_ceiling))

    final_mean = float(np.mean(weight_values[valid]))
    if not np.isfinite(final_mean) or final_mean <= 0.0:
        return None
    weight_values[valid] = weight_values[valid] / final_mean
    return pd.DataFrame(weight_values, index=weights.index, columns=weights.columns)


def _raw_precision_weights_from_ci_width(
    ci_lo: Optional[pd.DataFrame],
    ci_hi: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """Map CI90 width to an inverse-variance-style raw precision proxy.

    For a fixed central interval family, width squared is proportional to the
    corresponding variance up to a constant factor. Using ``(1 / CI90)^2`` keeps
    the weighting rule faithful to the requested inverse-variance logic while
    letting the shared normalization step control the final leverage range.
    """
    if ci_lo is None or ci_hi is None:
        return None
    common_genes = ci_lo.index.intersection(ci_hi.index)
    common_samples = ci_lo.columns.intersection(ci_hi.columns)
    if len(common_genes) == 0 or len(common_samples) == 0:
        return None
    width = ci_hi.loc[common_genes, common_samples].astype(float) - ci_lo.loc[common_genes, common_samples].astype(float)
    width_values = width.to_numpy(dtype=np.float64, copy=True)
    raw_values = np.full(width_values.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(width_values) & (width_values > 0.0)
    if not bool(valid.any()):
        return None
    stabilized_width = np.maximum(width_values[valid], 1e-6)
    raw_values[valid] = np.square(1.0 / stabilized_width)
    return pd.DataFrame(raw_values, index=width.index, columns=width.columns)


def run_weighted_limma_suite(
    expr_wide: pd.DataFrame,
    subtypes_df: pd.DataFrame,
    out_dir: str,
    overwrite: bool,
    *,
    bundle: Dict[str, Any],
    contrast: str = "NEPC-ARPC",
    extra_gene_sets: Optional[Dict[str, List[str]]] = None,
    block_column: Optional[str] = None,
) -> None:
    """Run mean-prediction limma/GSEA across the shared weight modes.

    ``block_column`` names a column of ``subtypes_df`` (the patient) to block
    on for paired designs; unpaired callers leave it unset.

    All predicted-expression limma fits now use the same subtype-only design and
    the same observation-level precision-weight contract across cohorts. The raw
    CI90 precision proxy is computed first, then the weighted modes are either
    normalized directly or normalized, clipped, and renormalized under each
    requested leverage band so the output files are directly comparable across
    datasets.
    """
    if block_column is None:
        print("    limma design: subtype-only contrast; TFx is not included as a covariate")
    else:
        print(f"    limma design: ~ 0 + group + {block_column} (patient-blocked); TFx is not included as a covariate")
    print("    limma empirical Bayes: trend=TRUE, robust=TRUE")
    print("    limma precision weights: the model's uncertainty surfaces")

    raw_ci90_weights = _raw_precision_weights_from_ci_width(bundle.get("ci_lo_wide"), bundle.get("ci_hi_wide"))

    de_expr = _run_limma_de(
        expr_wide,
        subtypes_df,
        out_dir,
        overwrite,
        contrast=contrast,
        tag="_mean_unweighted",
        weights_wide=None,
        apply_expression_filter=True,
        block_column=block_column,
    )
    if de_expr is not None:
        _run_gsea(
            de_expr,
            out_dir,
            overwrite,
            contrast=contrast,
            tag="_mean_unweighted",
            extra_gene_sets=extra_gene_sets,
        )

    print("    limma weight normalization: mean-1 (unclipped)")
    unclipped_weights = _normalize_precision_weight_matrix(raw_ci90_weights)
    if unclipped_weights is None:
        print("    [skip] limma weighted_ci90_unclipped: precision weights unavailable")
    else:
        tag = "_mean_weighted_ci90_unclipped"
        de_expr = _run_limma_de(
            expr_wide,
            subtypes_df,
            out_dir,
            overwrite,
            contrast=contrast,
            tag=tag,
            weights_wide=unclipped_weights,
            apply_expression_filter=True,
            block_column=block_column,
        )
        if de_expr is not None:
            _run_gsea(
                de_expr,
                out_dir,
                overwrite,
                contrast=contrast,
                tag=tag,
                extra_gene_sets=extra_gene_sets,
            )


def compare_limma_designs(blocked_dir: str, group_only_dir: str, *, contrast: str, padj_thresh: float = 0.05, lfc_thresh: float = 1.0) -> None:
    """Tabulate how the patient-blocked fit differs from the group-only fit of the same samples."""
    contrast_tag = contrast.replace("-", "_vs_")
    summary_rows: List[Dict[str, Any]] = []
    for tag in ("_mean_unweighted", "_mean_weighted_ci90_unclipped"):
        paths = [os.path.join(directory, f"limma_DE_{contrast_tag}{tag}.tsv") for directory in (blocked_dir, group_only_dir)]
        if not all(os.path.exists(path) for path in paths):
            continue
        blocked, group_only = (pd.read_csv(path, sep="\t", index_col=0) for path in paths)
        columns = ["logFC", "t", "P.Value", "adj.P.Val"]
        merged = blocked[columns].add_suffix("_patient_blocked").join(group_only[columns].add_suffix("_group_only"), how="outer")
        merged.to_csv(os.path.join(blocked_dir, f"design_comparison{tag}.tsv"), sep="\t")
        significant = {
            name: (merged[f"adj.P.Val_{name}"] < padj_thresh) & (merged[f"logFC_{name}"].abs() > lfc_thresh)
            for name in ("patient_blocked", "group_only")
        }
        summary_rows.append({
            "weights": tag.lstrip("_"), "n_genes": int(len(merged)),
            "n_significant_patient_blocked": int(significant["patient_blocked"].sum()),
            "n_significant_group_only": int(significant["group_only"].sum()),
            "n_significant_both": int((significant["patient_blocked"] & significant["group_only"]).sum()),
            "max_abs_logFC_difference": float((merged["logFC_patient_blocked"] - merged["logFC_group_only"]).abs().max()),
            "spearman_t_statistics": float(merged["t_patient_blocked"].corr(merged["t_group_only"], method="spearman")),
        })
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(os.path.join(blocked_dir, "design_comparison_summary.tsv"), sep="\t", index=False)
        for row in summary_rows:
            print(
                f"    limma design comparison ({row['weights']}): {row['n_significant_patient_blocked']} significant patient-blocked, "
                f"{row['n_significant_group_only']} group-only, {row['n_significant_both']} in both"
            )


def _prepare_limma_inputs(
    pred_wide: pd.DataFrame,
    subtypes_df: pd.DataFrame,
    contrast: str,
    *,
    weights_wide: Optional[pd.DataFrame] = None,
    apply_expression_filter: bool = True,
    block_column: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Filter and align limma inputs, optional observation weights and optional patient blocks.

    Expression, weights, groups and blocks are all taken in the order of the
    retained sample identifiers, so the design rows match the matrix columns.
    A blocked design must hold exactly one sample per block in each contrast
    group; anything else is rejected, never silently unpaired.

    When enabled, the shared limma expression filter drops genes with any NA in
    the aligned matrix and then retains only genes with log2(CPM+1) > 1.0 in at
    least 3 samples.
    """
    groups_in_contrast = contrast.replace(" ", "").split("-")
    if len(groups_in_contrast) != 2:
        raise ValueError(f"Contrast must be 'GroupA-GroupB', got: {contrast}")
    required_groups = set(groups_in_contrast)

    valid = subtypes_df[subtypes_df["subtype"].isin(required_groups)]
    common = [sample for sample in pred_wide.columns if sample in valid.index]

    if len(common) < 3:
        print(f"    [skip] limma DE: only {len(common)} samples in {required_groups}")
        return None

    expr = pred_wide[common]
    n_total = expr.shape[0]

    na_mask = expr.isna().any(axis=1)
    n_na = int(na_mask.sum())
    expr = expr.loc[~na_mask]

    expressed_mask = (expr > 1.0).sum(axis=1) >= 3 if apply_expression_filter else pd.Series(True, index=expr.index)
    n_low = int((~expressed_mask).sum())
    expr = expr.loc[expressed_mask]
    weights = None
    if weights_wide is not None:
        weights = weights_wide.reindex(index=expr.index, columns=common).apply(pd.to_numeric, errors="coerce")
        invalid_weights = ~np.isfinite(weights.values) | (weights.values <= 0.0)
        if bool(invalid_weights.any()):
            invalid_gene_mask = pd.Series(invalid_weights.any(axis=1), index=weights.index)
            n_invalid_weight_genes = int(invalid_gene_mask.sum())
            expr = expr.loc[~invalid_gene_mask]
            weights = weights.loc[expr.index]
            print(f"    limma DE: dropped {n_invalid_weight_genes} genes with invalid precision weights")

    print(
        f"    Gene filter: {n_total} total → dropped {n_na} NA, "
        f"{n_low} low-expression → {expr.shape[0]} genes retained"
    )

    if expr.shape[0] == 0:
        print("    [skip] limma DE: no genes passed filtering")
        return None

    groups = valid.loc[common, "subtype"].values
    counts = {group_name: int((groups == group_name).sum()) for group_name in groups_in_contrast}
    if any(count == 0 for count in counts.values()):
        print(f"    [skip] limma DE: missing one contrast group after filtering: {counts}")
        return None

    blocks = None
    if block_column is not None:
        if block_column not in valid.columns:
            raise ValueError(f"limma blocking column {block_column!r} is absent from the sample table")
        blocks = valid.loc[common, block_column].astype(str).values
        per_block = pd.crosstab(pd.Series(blocks, name="block"), pd.Series(groups, name="group")).reindex(columns=groups_in_contrast, fill_value=0)
        unpaired = per_block.index[(per_block != 1).any(axis=1)].tolist()
        if unpaired:
            raise ValueError(
                f"Patient-blocked limma needs exactly one sample per patient in each of {groups_in_contrast}; "
                f"not satisfied for: {unpaired}"
            )
        print(f"    limma blocks: {per_block.shape[0]} patients, each with one {groups_in_contrast[0]} and one {groups_in_contrast[1]} sample")

    return {
        "expr": expr,
        "common_samples": common,
        "groups": groups,
        "groups_in_contrast": groups_in_contrast,
        "weights": weights,
        "blocks": blocks,
    }


def _load_limma_bridge() -> Tuple[Any, Any, Any]:
    """Load the rpy2 bridge objects and source the limma helper script."""
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter

    r_script = str(PROJECT_ROOT / "analysis" / "limma_de.R")
    ro.r.source(r_script)
    return ro, pandas2ri, localconverter


def _execute_limma_de(
    expr: pd.DataFrame,
    groups: Sequence[str],
    contrast: str,
    *,
    weights: Optional[pd.DataFrame] = None,
    block: Optional[Sequence[str]] = None,
    covariates: Optional[pd.DataFrame] = None,
    treat_lfc: Optional[float] = None,
    bridge: Optional[Tuple[Any, Any, Any]] = None,
) -> pd.DataFrame:
    """Execute one limma differential-expression fit through the R bridge."""
    ro, pandas2ri, localconverter = _load_limma_bridge() if bridge is None else bridge
    converter = ro.default_converter + pandas2ri.converter
    with localconverter(converter):
        r_expr = ro.conversion.get_conversion().py2rpy(expr)
        r_groups = ro.StrVector(list(groups))
        r_weights = ro.NULL
        if weights is not None:
            r_weights = ro.conversion.get_conversion().py2rpy(weights)
        r_block = ro.NULL if block is None else ro.StrVector([str(value) for value in block])
        r_covariates = ro.NULL if covariates is None else ro.conversion.get_conversion().py2rpy(covariates)
        r_treat = ro.NULL if treat_lfc is None else float(treat_lfc)
        de_r = ro.globalenv["run_limma_de"](r_expr, r_groups, contrast, r_weights, r_block, r_covariates, r_treat)
        de_results = ro.conversion.get_conversion().rpy2py(de_r)
    return pd.DataFrame(de_results)


def precision_weights(bundle: Mapping[str, Any]) -> Optional[pd.DataFrame]:
    """The observation weights of the weighted fits: (1 / PI90 width)^2, scaled to mean 1; None without intervals."""
    return _normalize_precision_weight_matrix(_raw_precision_weights_from_ci_width(bundle.get("ci_lo_wide"), bundle.get("ci_hi_wide")))


def fit_limma(
    pred_wide: pd.DataFrame,
    sample_table: pd.DataFrame,
    contrast: str,
    *,
    weights_wide: Optional[pd.DataFrame] = None,
    block_column: Optional[str] = None,
    covariate_columns: Sequence[str] = (),
    treat_lfc: Optional[float] = None,
) -> Optional[pd.DataFrame]:
    """One limma-trend fit of ``contrast`` (groups in ``sample_table['subtype']``) with the shared gene filter.

    ``covariate_columns`` are numeric columns of ``sample_table`` added to the
    design; their per-gene coefficient, t and P value are returned beside the
    contrast. ``treat_lfc`` tests |log2FC| above that value (TREAT) instead
    of a change of any size. None when the inputs do not support a fit.
    """
    prepared = _prepare_limma_inputs(pred_wide, sample_table, contrast, weights_wide=weights_wide, block_column=block_column)
    if prepared is None:
        return None
    covariates = None
    if covariate_columns:
        covariates = sample_table.loc[prepared["common_samples"], list(covariate_columns)].astype(float)
        if not np.isfinite(covariates.to_numpy()).all():
            raise ValueError(f"limma covariates {list(covariate_columns)} must be finite for every sample of the contrast.")
    return _execute_limma_de(
        prepared["expr"], prepared["groups"], contrast, weights=prepared["weights"], block=prepared["blocks"],
        covariates=covariates, treat_lfc=treat_lfc,
    )


def load_shortlist_sets() -> Dict[str, List[str]]:
    """Load the configured shortlist sets used for per-sample scoring."""
    require_existing_path(_GSEA_SHORTLIST_GMT, description="shortlist GMT")
    raw_sets = _load_gmt(_GSEA_SHORTLIST_GMT, description="shortlist GMT")
    raw_sets = {k: v for k, v in raw_sets.items() if k in _GSEA_SHORTLIST_SETS}
    if not raw_sets:
        return {}
    return _convert_entrez_gmt(
        raw_sets,
        mane_reference_path=PROJECT_ROOT / "reference" / "MANE.GRCh38.v1.3.UniversalReference.tsv",
        overrides=_ENTREZ_SYMBOL_OVERRIDES,
    )
