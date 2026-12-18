"""Small-sample views of a paired two-visit comparison, and what else changed between the visits.

Written for the cycle 1 (pretreatment) against end-stage pairs of the CRPC-RA /
CRPC-Pluvicto overlap patients (``.../Pluvicto_pharmacodynamics/paired_variants``).
With eight pairs a gene-by-gene false-discovery threshold over the whole
transcriptome has little power, and the two visits differ in more than time:
tumor fraction, sequencing depth and how the blood was collected. The variants
below keep the patient-blocked limma fit and change one thing each.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from analysis import estimands as est
from analysis import plot_utils as plots
from analysis.analysis_utils import benjamini_hochberg
from analysis.cohorts import TDS_FOLDS, load_tds_split
from analysis.common import warn_missing_input, write_table
from analysis.comparators import load_oof_fields, tds_fold_prediction_path
from analysis.differential_expression import fit_limma, run_gsea

__all__ = [
    "TREAT_LFC", "RELIABLE_GENE_FRACTION", "PRIMARY_VARIANT", "heldout_gene_reliability", "weighted_benjamini_hochberg",
    "sign_flip_test", "run_paired_variants",
]

# Fold change tested by TREAT: a 20% change, within the range limma recommends for the test. Proteus
# predictions are compressed towards the gene mean, so a doubling (|log2FC| > 1) is rarely predicted
# (about 2% of genes reach it in these pairs) and a formal test of a large change calls nothing.
TREAT_LFC = float(np.log2(1.2))
# Share of the tested genes, by held-out accuracy, kept by the gene filter.
RELIABLE_GENE_FRACTION = 0.25
# The volcanoes draw the manuscript thresholds (estimands.DE_PADJ, DE_ABS_LFC); the summary table also
# counts genes at looser cuts, which is how the sensitivity of each variant is read.
_SUMMARY_CUTS = ((est.DE_PADJ, est.DE_ABS_LFC), (0.05, 0.5), (0.05, 0.0), (0.10, 0.5), (0.10, 0.0))
# The manuscript's fit: patient-blocked and adjusted for every covariate. Its preranked GSEA is the one that is run.
PRIMARY_VARIANT = "adjusted_tfx_depth"
# Genes called at this nominal level are counted by the global test.
_GLOBAL_ALPHA = 0.01
_MAX_SIGN_FLIPS = 4096
_RELIABILITY_COHORT = "CRPC-RA"


def heldout_gene_reliability(cache_dir: Optional[Path] = None) -> Optional[pd.Series]:
    """Spearman correlation of each gene across the CRPC-RA patients of TDS cross-validation, each predicted by its held-out fold.

    None of those patients is in the paired comparison, so ranking or
    weighting genes by this value does not use the paired samples.
    """
    missing = [tds_fold_prediction_path(fold) for fold in TDS_FOLDS if not tds_fold_prediction_path(fold).exists()]
    if missing:
        warn_missing_input("held-out gene reliability (TDS cross-validation predictions)", missing[0])
        return None
    fields = load_oof_fields(["truth", "prediction_mean"], cache_dir)
    split = load_tds_split()
    patients = [sample for sample in split.loc[split["Cohort"] == _RELIABILITY_COHORT, "Sample"] if sample in fields["truth"].columns]
    correlation = est.gene_spearman(
        fields["truth"][patients].to_numpy(dtype=np.float64), fields["prediction_mean"][patients].to_numpy(dtype=np.float64),
    )
    return pd.Series(correlation.rho, index=fields["truth"].index, name="heldout_rho")


def weighted_benjamini_hochberg(p_values: pd.Series, weights: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted P values of ``p / w`` with the weights scaled to mean 1 (Genovese, Roeder and Wasserman 2006).

    The false-discovery rate is controlled when the weights do not depend on
    the P values. A gene with weight 0 can never be called.
    """
    weights = weights.reindex(p_values.index).fillna(0.0).clip(lower=0.0)
    if not (weights > 0).any():
        raise ValueError("Weighted Benjamini-Hochberg needs at least one positive weight.")
    weights = weights / weights.mean()
    with np.errstate(divide="ignore"):
        scaled = np.where(weights > 0, np.minimum(p_values.to_numpy(dtype=float) / weights.to_numpy(dtype=float), 1.0), 1.0)
    return pd.Series(np.asarray(benjamini_hochberg(scaled)), index=p_values.index)


def _paired_t_p(differences: np.ndarray) -> np.ndarray:
    n = differences.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = differences.mean(axis=1) / (differences.std(axis=1, ddof=1) / np.sqrt(n))
    return 2.0 * stats.t.sf(np.abs(t), n - 1)


def sign_flip_test(differences: np.ndarray, alpha: float = _GLOBAL_ALPHA, seed: int = est.BOOTSTRAP_SEED) -> Dict[str, float]:
    """Whether more genes change between the visits than chance allows, without naming any gene.

    The statistic is the number of genes whose paired t test has P below
    ``alpha``. Under no systematic change the sign of a patient's whole
    difference profile is arbitrary, so the statistic is recomputed with the
    sign of each patient flipped, all genes together, which keeps the
    correlation between genes. Every sign pattern is used when there are few
    enough patients; otherwise a seeded sample of them. The P value is
    one-sided and counts the observed pattern.
    """
    differences = differences[np.isfinite(differences).all(axis=1)]
    n = differences.shape[1]
    if 2 ** n <= _MAX_SIGN_FLIPS:
        patterns = np.array(list(product((1.0, -1.0), repeat=n)))
    else:
        rng = np.random.default_rng(seed)
        patterns = np.vstack([np.ones(n), rng.choice((1.0, -1.0), size=(_MAX_SIGN_FLIPS - 1, n))])
    counts = np.array([int((_paired_t_p(differences * pattern) < alpha).sum()) for pattern in patterns])
    observed = counts[0]
    return {
        "n_pairs": n, "n_genes": differences.shape[0], "alpha": alpha, "n_genes_below_alpha": int(observed),
        "expected_at_alpha": alpha * differences.shape[0], "null_median": float(np.median(counts)),
        "null_95th_percentile": float(np.percentile(counts, 95)), "n_sign_patterns": len(patterns),
        "p_value": float((counts >= observed).mean()),
    }


def _summary_row(variant: str, description: str, table: pd.DataFrame) -> Dict[str, object]:
    row: Dict[str, object] = {"variant": variant, "description": description, "n_genes_tested": len(table), "min_adjusted_p": float(table["adj.P.Val"].min())}
    for padj, lfc in _SUMMARY_CUTS:
        called = (table["adj.P.Val"] < padj) & (table["logFC"].abs() > lfc)
        row[f"n_adjP<{padj:g}_absLFC>{lfc:g}"] = int(called.sum())
    return row


def run_paired_variants(
    expression: pd.DataFrame,
    sample_table: pd.DataFrame,
    out_dir: str,
    *,
    contrast: str,
    block_column: str,
    weights: Optional[pd.DataFrame],
    covariates: Sequence[str],
    tissue_change: Optional[pd.Series],
    cache_dir: Optional[Path],
) -> None:
    """Variants of one patient-blocked two-visit contrast suited to few pairs, and the influence of the covariates.

    ``sample_table`` holds the visit in ``subtype``, the patient in
    ``block_column`` and the numeric ``covariates`` (tumor fraction, depth)
    of every sample. All fits use the precision ``weights`` of the standard
    weighted fit when given.

    Variants (each a table and a volcano; counts in ``variant_summary.tsv``):
      standard                the patient-blocked fit, for reference
      treat                   TREAT: tests |log2FC| > ``TREAT_LFC`` rather than filtering on the estimate
      reliability_weighted    false-discovery budget weighted by each gene's held-out accuracy
      reliable_genes          only the top ``RELIABLE_GENE_FRACTION`` of genes by held-out accuracy are tested
      adjusted_<covariates>   the change at no within-patient difference in the covariates

    Also written: a global sign-flip test, each covariate's per-gene
    association with the change, and the agreement of the changes with
    ``tissue_change`` (a per-gene tissue RNA difference that shares the
    biological contrast but none of the cfDNA collection differences).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    contrast_tag = contrast.replace("-", "_vs_")
    first, second = contrast.split("-")
    design = sample_table[["subtype", block_column, *covariates]]
    # The samples that enter every fit, with their patient, visit, tumor fraction and depth.
    sample_table.rename_axis("sample").reset_index().to_csv(out / "paired_sample_metadata.tsv", sep="\t", index=False)

    def fit(**options) -> Optional[pd.DataFrame]:
        return fit_limma(expression, design, contrast, weights_wide=weights, block_column=block_column, **options)

    standard = fit()
    if standard is None:
        return
    variants: Dict[str, Tuple[str, pd.DataFrame]] = {"standard": ("patient-blocked limma-trend", standard)}
    treat = fit(treat_lfc=TREAT_LFC)
    if treat is not None:
        variants["treat"] = (f"TREAT test of |log2FC| > {TREAT_LFC:.3g} (a {100 * (2 ** TREAT_LFC - 1):.0f}% change)", treat)

    reliability = heldout_gene_reliability(cache_dir)
    if reliability is not None:
        reliability = reliability.reindex(standard.index)
        weighted = standard.copy()
        weighted["heldout_rho"] = reliability
        weighted["adj.P.Val"] = weighted_benjamini_hochberg(standard["P.Value"], reliability)
        variants["reliability_weighted"] = ("Benjamini-Hochberg weighted by held-out gene accuracy (rho across TDS CRPC-RA patients, negative set to 0)", weighted)
        kept = reliability.dropna().sort_values(ascending=False, kind="stable").index[: int(np.ceil(RELIABLE_GENE_FRACTION * reliability.notna().sum()))]
        filtered = standard.loc[standard.index.isin(kept)].copy()
        filtered["heldout_rho"] = reliability.reindex(filtered.index)
        filtered["adj.P.Val"] = np.asarray(benjamini_hochberg(filtered["P.Value"].to_numpy()))
        variants["reliable_genes"] = (f"only the top {100 * RELIABLE_GENE_FRACTION:g}% of genes by held-out accuracy tested", filtered)

    # Each covariate alone, then all together; a fit needs residual degrees of freedom left after the patient blocks.
    n_pairs = sample_table[block_column].nunique()
    usable = [name for name in covariates if np.isfinite(sample_table[name].to_numpy(dtype=float)).all()]
    for name in covariates:
        if name not in usable:
            print(f"    [skip] paired variants: {name} is not recorded for every sample; no {name}-adjusted fit")
    adjusted_sets = [[name] for name in usable] + ([usable] if len(usable) > 1 else [])
    influence_rows: List[Dict[str, object]] = []
    for names in adjusted_sets:
        if n_pairs - 1 - len(names) < 2:
            print(f"    [skip] paired variants: {n_pairs} pairs leave too few residual degrees of freedom to adjust for {names}")
            continue
        adjusted = fit(covariate_columns=names)
        if adjusted is None:
            continue
        label = "adjusted_" + "_".join(names)
        # An intercept, the visit, one term per patient beyond the first and the covariates: with
        # complete pairs the residual degrees of freedom are (pairs - 1) - covariates.
        n_columns = n_pairs + 1 + len(names)
        if not ((adjusted["design_rank"] == n_columns).all() and (adjusted["df_residual"] == 2 * n_pairs - n_columns).all()):
            raise ValueError(f"{label}: the fitted design does not have rank {n_columns} with {2 * n_pairs - n_columns} residual degrees of freedom.")
        variants[label] = (f"{first} - {second} at no within-patient difference in {', '.join(names)}", adjusted)
        shared = adjusted.index.intersection(standard.index)
        for name in names:
            q = np.asarray(benjamini_hochberg(adjusted[f"P.Value_{name}"].to_numpy()))
            influence_rows.append({
                "fit": label, "covariate": name, "n_genes": len(adjusted),
                "n_genes_P<0.05": int((adjusted[f"P.Value_{name}"] < 0.05).sum()), "expected_P<0.05": 0.05 * len(adjusted),
                "n_genes_adjP<0.05": int((q < 0.05).sum()), "median_abs_coefficient": float(adjusted[f"coef_{name}"].abs().median()),
                "spearman_logFC_adjusted_vs_standard": float(adjusted.loc[shared, "logFC"].corr(standard.loc[shared, "logFC"], method="spearman")),
                "median_abs_logFC_shift": float((adjusted.loc[shared, "logFC"] - standard.loc[shared, "logFC"]).abs().median()),
            })
    if influence_rows:
        write_table(pd.DataFrame(influence_rows), out / "covariate_influence.tsv")

    for label, (_, table) in variants.items():
        table.to_csv(out / f"limma_DE_{contrast_tag}_{label}.tsv", sep="\t")
        plots.volcano_plot(table, str(out / f"volcano_{contrast_tag}_{label}"), contrast_name=contrast)
    if PRIMARY_VARIANT in variants:
        primary = variants[PRIMARY_VARIANT][1]
        print(
            f"    paired variants: primary fit {PRIMARY_VARIANT}: {n_pairs} patients, {2 * n_pairs} samples, "
            f"{int(primary['df_residual'].iloc[0])} residual degrees of freedom, {len(primary)} genes"
        )
        run_gsea(primary, str(out), overwrite=True, contrast=contrast, tag=f"_{PRIMARY_VARIANT}")
    else:
        print(f"    [skip] paired variants: no {PRIMARY_VARIANT} fit, so no preranked GSEA")
    summary = pd.DataFrame([_summary_row(label, description, table) for label, (description, table) in variants.items()])
    write_table(summary, out / "variant_summary.tsv")

    by_patient = sample_table.reset_index().pivot(index=block_column, columns="subtype", values=sample_table.index.name or "index")
    genes = standard.index
    differences = (
        expression.loc[genes, by_patient[first].tolist()].to_numpy(dtype=np.float64)
        - expression.loc[genes, by_patient[second].tolist()].to_numpy(dtype=np.float64)
    )
    global_test = sign_flip_test(differences)
    write_table(pd.DataFrame([global_test]), out / "global_sign_flip_test.tsv")
    print(
        f"    paired variants: {global_test['n_genes_below_alpha']} genes at P < {_GLOBAL_ALPHA:g} "
        f"(null median {global_test['null_median']:.0f}; sign-flip P = {global_test['p_value']:.3g} over {global_test['n_sign_patterns']} patterns)"
    )

    if tissue_change is not None:
        paired = pd.DataFrame({"cfdna_logFC": standard["logFC"], "cfdna_P": standard["P.Value"], "tissue_difference": tissue_change.reindex(genes)})
        if reliability is not None:
            paired["heldout_rho"] = reliability
        paired = paired.dropna(subset=["cfdna_logFC", "tissue_difference"])
        write_table(paired.rename_axis("gene").reset_index(), out / "tissue_direction.tsv")
        subsets = {"all tested genes": paired, f"cfDNA P < {_GLOBAL_ALPHA:g}": paired.loc[paired["cfdna_P"] < _GLOBAL_ALPHA]}
        if reliability is not None:
            cut = paired["heldout_rho"].quantile(1.0 - RELIABLE_GENE_FRACTION)
            subsets[f"top {100 * RELIABLE_GENE_FRACTION:g}% by held-out accuracy"] = paired.loc[paired["heldout_rho"] >= cut]
        rows = []
        for name, rows_of_subset in subsets.items():
            if len(rows_of_subset) < est.MIN_CORRELATION_N:
                continue
            association = stats.spearmanr(rows_of_subset["cfdna_logFC"], rows_of_subset["tissue_difference"])
            same_sign = float((np.sign(rows_of_subset["cfdna_logFC"]) == np.sign(rows_of_subset["tissue_difference"])).mean())
            rows.append({"genes": name, "n_genes": len(rows_of_subset), "spearman_rho": float(association.statistic), "spearman_p": float(association.pvalue), "fraction_same_direction": same_sign})
        write_table(pd.DataFrame(rows), out / "tissue_direction_summary.tsv")
        plots.clinical_correlation_scatter(
            paired["tissue_difference"], paired["cfdna_logFC"], str(out / "tissue_direction"),
            xlabel="Tumor RNA, treated \u2212 untreated end-stage patients (log2)", ylabel=f"cfDNA prediction, {first} \u2212 {second} (log2FC)",
            title="Direction of change: cfDNA pairs against tissue",
        )
