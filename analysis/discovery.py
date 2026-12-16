"""Discovery_Patient group: cohorts without tumor RNA (CRPC-UW, CRPC-Pluvicto) and NEPC detection."""

from __future__ import annotations

import argparse
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    ensure_dir,
    gene_list_available,
    get_gene_list,
    load_holdout_predictions_proteus_full,
    load_palette,
    load_subtypes,
    MDN_DRAW_SEED,
    PROJECT_ROOT,
    STANDARD_GENE_SETS,
)
from analysis.program_scores import PROGRAM_SCORE_LABELS, SHORTLIST_MIN_SIZE, ProgramScores, ranking_universe, score_predictions
from analysis.pipeline_config import (
    DISCOVERY_COHORTS as CONFIG_DISCOVERY_COHORTS,
    DISCOVERY_PROTEUS_PATHS,
    VALIDATION_PATIENT_HOLDOUT_PATHS,
)
from analysis.plot_utils import roc_gene_calling, sample_expression_kde, single_heatmap
from analysis.common import (
    compute_score_roc_curve,
    filter_prediction_bundle_to_samples,
    is_pluvicto_discovery_cohort,
    load_filtered_subtypes_for_reference,
    load_main_tds_cv_full,
    maybe,
    MDN_PARAM_KEYS,
    prepare_proteus_analysis_bundle,
    report_sample_drops,
    require_existing_path,
    require_relative_input_path,
    section_results_dir,
    should_skip_section,
    write_run_manifest,
)
from analysis.differential_expression import load_shortlist_sets, run_weighted_limma_suite
from analysis.pam50 import run_pam50_analysis
from analysis.pluvicto import (
    run_pluvicto_clinical_correlations,
    score_pluvicto_programs,
    run_pluvicto_survival,
    select_pluvicto_baseline_samples,
)

__all__ = ['run_patient_discovery']


# ---------------------------------------------------------------------------
# Analysis group: Discovery_Patient
# ---------------------------------------------------------------------------

# Discovery cohorts: predictions available but no RNA-Seq truth labels.
# Format: (cohort_predictions_dir_name, subtype_label_name_or_None).
# subtype_label_name maps to labels/{name}_TFX_Subtype.tsv for annotation.
_DISCOVERY_COHORTS: List[Tuple[str, Optional[str]]] = [
    *CONFIG_DISCOVERY_COHORTS,
]


def _run_discovery_cohort(
    cohort: str,
    subtype_label: Optional[str],
    out_dir: str,
    args: argparse.Namespace,
) -> None:
    """Run Discovery_Patient analysis for a single cohort (no truth)."""
    cohort_out = ensure_dir(os.path.join(out_dir, cohort))

    label_name = subtype_label or cohort

    rel_path = DISCOVERY_PROTEUS_PATHS.get(cohort)
    path = require_relative_input_path(
        rel_path,
        description=f"Discovery_Patient Proteus predictions for {cohort}",
    )

    for model_name, path in [("Proteus", path)]:

        # Load full MDN parameters for uncertainty propagation
        full_data = load_holdout_predictions_proteus_full(str(path))
        subtypes_df = load_filtered_subtypes_for_reference(
            cohort,
            full_data["pred_wide"].columns,
            minimum_tfx=args.minimum_tfx,
            label_name=label_name,
            report_context=f"Discovery_Patient {cohort}",
        )
        if args.minimum_tfx > 0.0 and subtypes_df is not None:
            full_data = filter_prediction_bundle_to_samples(full_data, subtypes_df.index)
        if is_pluvicto_discovery_cohort(cohort):
            original_samples = [str(sample_name) for sample_name in full_data["pred_wide"].columns]
            keep_samples = select_pluvicto_baseline_samples(
                full_data["pred_wide"].columns,
            )
            baseline_drop_reasons: Dict[str, str] = {}
            for sample_name in original_samples:
                if sample_name in keep_samples:
                    continue
                if not sample_name.endswith("C1"):
                    baseline_drop_reasons[sample_name] = "non-baseline timepoint"
                else:
                    baseline_drop_reasons[sample_name] = "excluded by Pluvicto baseline selector"
            full_data = filter_prediction_bundle_to_samples(full_data, keep_samples)
            filter_label = "all *C1"
            print(
                f"    Pluvicto filter: {len(original_samples)} → {int(full_data['pred_wide'].shape[1])} samples "
                f"({filter_label})"
            )
            report_sample_drops(
                "Pluvicto discovery subset",
                original_samples,
                keep_samples,
                reason_by_sample=baseline_drop_reasons,
            )

        if subtypes_df is not None:
            retained_samples = [sample for sample in full_data["pred_wide"].columns if sample in subtypes_df.index]
            subtypes_df = subtypes_df.loc[retained_samples].copy()
            if is_pluvicto_discovery_cohort(cohort):
                print(
                    "    Pluvicto metadata: TFx from Pluvicto-Combined; "
                    "CRPC phenotypes are assigned only to explicitly matched overlap samples"
                )

        tfx_dict = subtypes_df["tfx"].to_dict() if subtypes_df is not None and "tfx" in subtypes_df.columns else None
        sub_dict = subtypes_df["subtype"].to_dict() if subtypes_df is not None and "subtype" in subtypes_df.columns else None
        analysis_data = prepare_proteus_analysis_bundle(full_data)
        pred = analysis_data["pred_wide"]

        model_out = cohort_out if model_name == "Proteus" else ensure_dir(os.path.join(cohort_out, model_name))
        print(f"    {model_name}: {pred.shape[0]} genes × {pred.shape[1]} samples")

        maybe(sample_expression_kde, args.overwrite, pred,
               os.path.join(model_out, "expression_profiles"),
               subtypes_df=subtypes_df)

        for gs_name in ["PC-Phenotyping", "Targets_CRPC", "PAM50"]:
            resolved = STANDARD_GENE_SETS.get(gs_name, gs_name)
            if not gene_list_available(resolved):
                continue
            genes = get_gene_list(resolved)
            maybe(
                single_heatmap, args.overwrite, pred, genes,
                os.path.join(model_out, f"heatmap_{gs_name}"),
                tfx_dict=tfx_dict, sub_dict=sub_dict,
            )

        pred.to_csv(os.path.join(model_out, "predictions_wide.tsv"), sep="\t")

        pam50_reference_subtypes = None
        pam50_reference_label = None
        if subtypes_df is not None and "subtype" in subtypes_df.columns:
            pam50_reference_subtypes = subtypes_df["subtype"]
            pam50_reference_label = "Metadata subtype"
        run_pam50_analysis(
            pred,
            model_out,
            args.overwrite,
            cohort_label=cohort,
            reference_subtypes=pam50_reference_subtypes,
            reference_label=pam50_reference_label,
        )
        # --- Limma DE + GSEA: ARPC vs NEPC for CRPC-UW ---
        if cohort == "CRPC-UW" and sub_dict is not None and subtypes_df is not None:
            run_weighted_limma_suite(
                pred,
                subtypes_df[["subtype"]],
                model_out,
                args.overwrite,
                bundle=analysis_data,
            )

        # --- CRPC-Pluvicto: baseline-only split analyses ---
        if is_pluvicto_discovery_cohort(cohort):
            hallmark_scores, shortlist_scores = score_pluvicto_programs(
                pred, analysis_data, model_out, n_draws=args.montecarlo_draws,
            )
            # Survival and the clinical correlations are run on each of the three scores of a program.
            for score_name, score_label in PROGRAM_SCORE_LABELS.items():
                hallmark, shortlist = hallmark_scores.tables().get(score_name), shortlist_scores.tables().get(score_name)
                if hallmark is None or shortlist is None:
                    continue
                run_pluvicto_survival(
                    pred, hallmark, shortlist, model_out, args.overwrite, args.minimum_tfx, tag=f"_{score_name}",
                )
                run_pluvicto_clinical_correlations(
                    pred, model_out, args.overwrite, shortlist_scores=shortlist, hallmark_scores=hallmark,
                    subtypes_df=subtypes_df, cohort_label=cohort, score_label=score_label, tag=f"_{score_name}",
                )


_NEPC_ROC_COHORTS: Tuple[str, ...] = ("CRPC-WCDT", "CRPC-UW", "CRPC-RA")
_NEPC_ROC_UNKNOWN_TOKENS = {"UNKNOWN", "UNKOWN", "NAN", ""}
# NE-like (NE-positive) subtypes for the detection truth. AMPC (amphicrine)
# co-expresses the AR and NE programs, so it is encoded as double-positive
# (NE-positive); DNPC (double-negative) lacks the NE program and stays NE-negative.
_NEPC_ROC_NE_POSITIVE_TOKENS = {"NEPC", "AMPC"}
_NEPC_ROC_PURE_TOKENS = {"ARPC", "NEPC"}


def _subtype_nepc_flag(subtype_text: object) -> Optional[int]:
    """Return 1 if a subtype annotation is NE-like, 0 if known but not, None if unknown.

    Cohort annotations mix comma- and slash-delimited multi-subtype strings
    (e.g. CRPC-UW ``ARPC,NEPC``, CRPC-RA ``NEPC/ARPC``).  Unknown placeholders
    are excluded so they never count as NE-negative truth.  AMPC is encoded as
    NE-positive (double-positive) and DNPC as NE-negative (double-negative).
    """
    raw = str(subtype_text).strip()
    tokens = [tok.strip().upper() for tok in re.split(r"[,/]", raw) if tok.strip()]
    known = [tok for tok in tokens if tok not in _NEPC_ROC_UNKNOWN_TOKENS]
    if not known:
        return None
    return int(any(tok in _NEPC_ROC_NE_POSITIVE_TOKENS for tok in known))


def _subtype_pure_arpc_nepc_flag(subtype_text: object) -> Optional[int]:
    """Return 1 for pure NEPC, 0 for pure ARPC, None otherwise.

    "Pure" means the annotation lists exactly one distinct known subtype and that
    subtype is ARPC or NEPC.  Mixed calls (e.g. ``ARPC,NEPC``, ``NEPC/DNPC``) and
    the double-positive/double-negative subtypes (AMPC, DNPC) are excluded.
    """
    raw = str(subtype_text).strip()
    tokens = [tok.strip().upper() for tok in re.split(r"[,/]", raw) if tok.strip()]
    known = {tok for tok in tokens if tok not in _NEPC_ROC_UNKNOWN_TOKENS}
    if len(known) != 1:
        return None
    token = next(iter(known))
    if token not in _NEPC_ROC_PURE_TOKENS:
        return None
    return int(token == "NEPC")


def _nepc_truth_series(cohort: str, *, pure: bool = False) -> pd.Series:
    """Build a per-sample NE-detection truth Series (1/0) for one cohort.

    With ``pure=False`` every known sample is labelled NE-like (1) vs not (0),
    treating AMPC as double-positive and DNPC as double-negative.  With
    ``pure=True`` only pure ARPC (0) / pure NEPC (1) samples are retained and all
    mixed / AMPC / DNPC samples are dropped.
    """
    if cohort == "CRPC-UW":
        path = require_existing_path(
            PROJECT_ROOT / "labels" / "CRPC-UW_TFX_Subtype-Mixed.tsv",
            description="CRPC-UW mixed subtype labels",
        )
        subtype = pd.read_csv(path, sep="\t").set_index("sample")["subtype"]
    else:
        subtype = load_subtypes(cohort)["subtype"]
    flag_fn = _subtype_pure_arpc_nepc_flag if pure else _subtype_nepc_flag
    labels: Dict[str, int] = {}
    for sample, text in subtype.items():
        flag = flag_fn(text)
        if flag is not None:
            labels[str(sample)] = flag
    return pd.Series(labels, dtype="int64")


def _nepc_cohort_mdn_bundle(cohort: str, minimum_tfx: float) -> Dict[str, Any]:
    """Load the full MDN prediction bundle (point + mixture params) for a cohort."""
    if cohort == "CRPC-WCDT":
        path = require_existing_path(
            PROJECT_ROOT / VALIDATION_PATIENT_HOLDOUT_PATHS[cohort],
            description=f"{cohort} holdout predictions",
        )
        return load_holdout_predictions_proteus_full(str(path))
    if cohort == "CRPC-UW":
        path = require_existing_path(
            PROJECT_ROOT / DISCOVERY_PROTEUS_PATHS[cohort],
            description=f"{cohort} discovery predictions",
        )
        return load_holdout_predictions_proteus_full(str(path))
    if cohort == "CRPC-RA":
        cv_bundle = load_main_tds_cv_full(minimum_tfx)
        if cv_bundle is None:
            raise ValueError("CRPC-RA NEPC ROC requires the canonical patient CV OOF bundle")
        cv_full = cv_bundle["cv_full"]
        cohort_map = cv_bundle["cohort_map"]
        pred_wide = cv_full["pred_wide"]
        keep = [s for s in pred_wide.columns if cohort_map.get(str(s)) == "CRPC-RA"]
        if not keep:
            raise ValueError("No CRPC-RA samples present in the canonical CV OOF bundle")
        return {
            key: (cv_full[key][keep] if cv_full.get(key) is not None else None)
            for key in ("pred_wide", *MDN_PARAM_KEYS)
        }
    raise ValueError(f"Unsupported NEPC ROC cohort: {cohort}")


def _ne_ar_scores(bundle: Dict[str, Any], n_draws: int) -> ProgramScores:
    """NE.10 and AR.10 scores of one cohort's predictions, ranked over every gene predicted for all of its samples."""
    shortlist_sets = load_shortlist_sets()
    missing = [name for name in ("NE.10", "ARG.10") if name not in shortlist_sets]
    if missing:
        raise ValueError(f"Shortlist GMT is missing the required gene sets {missing}")
    gene_sets = {"NE.10": shortlist_sets["NE.10"], "AR.10": shortlist_sets["ARG.10"]}
    pred_wide = bundle["pred_wide"]
    return score_predictions(
        pred_wide, gene_sets, ranking_universe(pred_wide), SHORTLIST_MIN_SIZE,
        mdn_tables=bundle, n_draws=n_draws, seed=MDN_DRAW_SEED,
    )


def _ne_minus_ar(scores: ProgramScores) -> pd.Series:
    """NE.10 minus AR.10 standardized expression score: positive is NE-like, negative AR-like.

    Both terms are in s.d. units of the TDS patient reference, so the
    difference needs no scaling on the samples being classified.
    """
    return scores.standardized.loc["NE.10"] - scores.standardized.loc["AR.10"]


def _run_nepc_detection_roc(out_dir: str, args: argparse.Namespace) -> None:
    """NE-detection ROC across CRPC cohorts for NE.10 and the NE-minus-AR composite.

    NE.10 is drawn for each of its three scores (ssGSEA enrichment of the
    predicted means, its median over draws, the standardized expression
    score); the composite is the NE.10 minus AR.10 standardized score, which
    folds in "not AR-like". Each is drawn for two truth encodings: ``all``
    (NE-like vs not, AMPC double-positive and DNPC double-negative) and
    ``pure`` (pure ARPC vs pure NEPC; mixed, AMPC and DNPC dropped).
    """
    roc_dir = ensure_dir(os.path.join(out_dir, "NEPC_Detection_ROC"))
    kind_titles = {**{name: f"NE.10 {label}" for name, label in PROGRAM_SCORE_LABELS.items()}, "composite": "NE.10 \u2212 AR.10 standardized expression score"}
    pdf_paths: Dict[Tuple[str, str], str] = {}
    for score_kind in kind_titles:
        for truth_set, truth_stem in (("all", ""), ("pure", "_pure")):
            pdf_paths[(score_kind, truth_set)] = os.path.join(roc_dir, f"nepc_detection_roc_{score_kind}{truth_stem}")
    if not args.overwrite and all(os.path.exists(f"{p}.pdf") for p in pdf_paths.values()):
        return

    print("\n  ── NEPC-detection ROC (NE.10 and NE.10 − AR.10) ──")
    truth_set_titles = {"all": "all subtypes", "pure": "pure ARPC vs NEPC"}
    curves: Dict[Tuple[str, str], Dict[str, Tuple]] = {key: {} for key in pdf_paths}
    input_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for cohort in _NEPC_ROC_COHORTS:
        truth_by_set = {
            "all": _nepc_truth_series(cohort),
            "pure": _nepc_truth_series(cohort, pure=True),
        }
        if all(truth.empty or truth.nunique() < 2 for truth in truth_by_set.values()):
            print(f"    [skip] {cohort}: no NE-detection truth set has both classes")
            continue
        bundle = _nepc_cohort_mdn_bundle(cohort, args.minimum_tfx)
        pred_wide = bundle["pred_wide"]
        if pred_wide is None or pred_wide.empty:
            print(f"    [skip] {cohort}: no predictions available")
            continue

        # The scores do not depend on the truth encoding: one pass per cohort serves both.
        scores = _ne_ar_scores(bundle, args.montecarlo_draws)
        score_by_kind: Dict[str, pd.Series] = {name: table.loc["NE.10"] for name, table in scores.tables().items() if name in PROGRAM_SCORE_LABELS}
        score_by_kind["composite"] = _ne_minus_ar(scores)
        for truth_set, truth in truth_by_set.items():
            if truth.empty or truth.nunique() < 2:
                continue
            for score_kind, score_series in score_by_kind.items():
                shared = [str(s) for s in score_series.index if str(s) in truth.index]
                labels = [int(truth[s]) for s in shared]
                scores = [float(score_series[s]) for s in shared]
                curve = compute_score_roc_curve(labels, scores)
                if curve is None:
                    print(f"    [skip] {cohort} ({score_kind}/{truth_set}): insufficient labelled samples")
                    continue
                curves[(score_kind, truth_set)][cohort] = curve
                summary_rows.append({
                    "cohort": cohort,
                    "score_kind": score_kind,
                    "truth_set": truth_set,
                    "auc": float(curve[2]),
                    "n_samples": int(curve[3]),
                    "n_nepc": int(np.sum(labels)),
                })
                for sample, label, score in zip(shared, labels, scores):
                    input_rows.append({
                        "cohort": cohort,
                        "score_kind": score_kind,
                        "truth_set": truth_set,
                        "sample": sample,
                        "nepc_present": int(label),
                        "score": float(score),
                    })

    if not any(curves.values()):
        print("    [skip] NEPC ROC: no cohort produced a valid curve")
        return

    for (score_kind, truth_set), pdf_path in pdf_paths.items():
        cohort_curves = curves[(score_kind, truth_set)]
        if not cohort_curves:
            continue
        roc_gene_calling(
            cohort_curves,
            pdf_path,
            title=f"NEPC Detection — {kind_titles[score_kind]} ({truth_set_titles[truth_set]})",
            model_order=list(_NEPC_ROC_COHORTS),
        )
    if input_rows:
        pd.DataFrame(input_rows).to_csv(
            os.path.join(roc_dir, "nepc_detection_roc_inputs.tsv"), sep="\t", index=False
        )
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(roc_dir, "nepc_detection_roc_summary.tsv"), sep="\t", index=False
        )
    print("    NEPC-detection ROC plots saved")


_CRPC_UW_PANEL_GROUP_ORDER: Tuple[str, ...] = ("ARPC", "NEPC", "MIXED")


def _crpc_uw_phenotype_records() -> pd.DataFrame:
    """Load CRPC-UW per-sample TFx, phenotype group, and represented subtypes.

    Samples are grouped into ARPC / NEPC / MIXED, where MIXED is any sample whose
    annotation lists more than one distinct subtype (e.g. ``ARPC,NEPC``).  The
    ``subtypes`` column preserves the ordered distinct tokens so the phenotype
    row can split mixed samples into two colored triangles.
    """
    path = require_existing_path(
        PROJECT_ROOT / "labels" / "CRPC-UW_TFX_Subtype-Mixed.tsv",
        description="CRPC-UW mixed subtype labels",
    )
    df = pd.read_csv(path, sep="\t")
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        sample = str(row["sample"])
        tfx = pd.to_numeric(row["tfx"], errors="coerce")
        tokens = [tok.strip().upper() for tok in re.split(r"[,/]", str(row["subtype"])) if tok.strip()]
        known = [tok for tok in tokens if tok not in _NEPC_ROC_UNKNOWN_TOKENS]
        if not known or pd.isna(tfx):
            continue
        unique = list(dict.fromkeys(known))
        group = "MIXED" if len(unique) > 1 else unique[0]
        records.append({
            "sample": sample,
            "tfx": float(tfx),
            "group": group,
            "subtypes": unique,
        })
    return pd.DataFrame(records)


def _plot_crpc_uw_phenotype_panel(
    records: pd.DataFrame,
    ar_scores: pd.Series,
    ne_scores: pd.Series,
    composite_scores: pd.Series,
    name: str,
    title: str,
    score_label: str,
) -> None:
    """Four-row CRPC-UW panel: TFx, AR.10/NE.10 dual bars, NE.10 minus AR.10, phenotype.

    Samples are split into ARPC / NEPC / MIXED groups (left→right) and ordered
    high→low TFx within each group.  The composite row shows the NE.10 minus
    AR.10 standardized expression score (positive = NE-like, negative = AR-like).  The
    phenotype row draws a solid square per pure-subtype sample and a diagonally
    split (two-triangle) square per mixed sample, colored by the two subtypes.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    palette = load_palette()
    arpc_color = palette.get("ARPC", "#0077BB")
    nepc_color = palette.get("NEPC", "#EE7733")
    mixed_color = palette.get("MIXED", "#D3D3FF")
    group_color = {"ARPC": arpc_color, "NEPC": nepc_color, "MIXED": mixed_color}
    subtype_color = {"ARPC": arpc_color, "NEPC": nepc_color}

    # Build the contiguous x layout: group blocks separated by a fixed gap,
    # high→low TFx within each block.
    positions: List[float] = []
    group_centers: Dict[str, float] = {}
    ordered_frames: List[pd.DataFrame] = []
    cursor = 0.0
    group_gap = 1.5
    for group in _CRPC_UW_PANEL_GROUP_ORDER:
        block = records[records["group"] == group].sort_values("tfx", ascending=False)
        if block.empty:
            continue
        start = cursor
        for _ in range(len(block)):
            positions.append(cursor)
            cursor += 1.0
        group_centers[group] = (start + cursor - 1.0) / 2.0
        ordered_frames.append(block)
        cursor += group_gap

    plot_df = pd.concat(ordered_frames, ignore_index=True)
    plot_df["x"] = positions
    x = plot_df["x"].to_numpy()
    ar_vals = np.array([float(ar_scores.get(s, np.nan)) for s in plot_df["sample"]])
    ne_vals = np.array([float(ne_scores.get(s, np.nan)) for s in plot_df["sample"]])
    composite_vals = np.array([float(composite_scores.get(s, np.nan)) for s in plot_df["sample"]])

    fig, (ax_tfx, ax_score, ax_comp, ax_pheno) = plt.subplots(
        4,
        1,
        figsize=(max(7.0, 0.32 * len(plot_df) + 2.5), 9.0),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 2.6, 1.8, 0.9], "hspace": 0.12},
    )

    # Row 1 — TFx bars (0–1), colored by phenotype group.
    ax_tfx.bar(
        x,
        plot_df["tfx"].to_numpy(),
        width=0.8,
        color=[group_color[g] for g in plot_df["group"]],
        edgecolor="black",
        linewidth=0.4,
    )
    ax_tfx.set_ylim(0.0, 1.0)
    ax_tfx.set_ylabel("Tumor fraction")
    ax_tfx.set_title(title)
    ax_tfx.spines["top"].set_visible(False)
    ax_tfx.spines["right"].set_visible(False)

    # Row 2 — AR.10 / NE.10 dual bars (the score as it is; a single split
    # bar would require renormalizing both scores to sum to 1 and discard the
    # native NES magnitude, so paired bars are used instead).
    bar_half = 0.2
    ax_score.bar(x - bar_half, ar_vals, width=2 * bar_half, color=arpc_color, label="AR.10", edgecolor="black", linewidth=0.3)
    ax_score.bar(x + bar_half, ne_vals, width=2 * bar_half, color=nepc_color, label="NE.10", edgecolor="black", linewidth=0.3)
    ax_score.axhline(0.0, color="#444444", linewidth=0.6)
    ax_score.set_ylabel(score_label[0].upper() + score_label[1:])
    ax_score.spines["top"].set_visible(False)
    ax_score.spines["right"].set_visible(False)
    ax_score.legend(frameon=False)

    # Row 3 — NE.10 minus AR.10 standardized expression score: positive (NE-like) is
    # drawn in the NEPC color, negative (AR-like) in the ARPC color, so "not
    # AR-like" reinforces "NE-like" on a single diverging axis.
    composite_colors = [
        nepc_color if (np.isfinite(v) and v >= 0.0) else arpc_color for v in composite_vals
    ]
    ax_comp.bar(x, composite_vals, width=0.8, color=composite_colors, edgecolor="black", linewidth=0.3)
    ax_comp.axhline(0.0, color="#444444", linewidth=0.6)
    ax_comp.set_ylabel("NE.10 − AR.10\n(standardized)")
    ax_comp.spines["top"].set_visible(False)
    ax_comp.spines["right"].set_visible(False)

    # Row 4 — phenotype squares: solid for pure subtypes, diagonally split for mixed.
    for xi, subtypes in zip(x, plot_df["subtypes"]):
        left, right, bottom, top = xi - 0.4, xi + 0.4, 0.1, 0.9
        if len(subtypes) <= 1:
            color = subtype_color.get(subtypes[0], group_color["MIXED"]) if subtypes else group_color["MIXED"]
            ax_pheno.add_patch(Rectangle((left, bottom), right - left, top - bottom, facecolor=color, edgecolor="black", linewidth=0.4))
        else:
            lower_color = subtype_color.get(subtypes[0], "#999999")
            upper_color = subtype_color.get(subtypes[1], "#999999")
            ax_pheno.add_patch(Polygon([(left, bottom), (right, bottom), (left, top)], closed=True, facecolor=lower_color, edgecolor="black", linewidth=0.4))
            ax_pheno.add_patch(Polygon([(right, bottom), (right, top), (left, top)], closed=True, facecolor=upper_color, edgecolor="black", linewidth=0.4))
    ax_pheno.set_ylim(0.0, 1.0)
    ax_pheno.set_yticks([])
    ax_pheno.set_ylabel("Phenotype")
    for spine in ax_pheno.spines.values():
        spine.set_visible(False)

    ax_pheno.set_xticks(x)
    ax_pheno.set_xticklabels(plot_df["sample"], rotation=90, fontsize=6)
    ax_pheno.set_xlim(x.min() - 0.8, x.max() + 0.8)

    # Group labels centered above each block.
    for group, center in group_centers.items():
        ax_tfx.text(center, 1.02, group, ha="center", va="bottom", fontsize=11, fontweight="bold", color=group_color[group], transform=ax_tfx.get_xaxis_transform())

    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _run_crpc_uw_phenotype_panel(out_dir: str, args: argparse.Namespace) -> None:
    """CRPC-UW TFx / AR.10 / NE.10 / phenotype panel, once per program score."""
    roc_dir = ensure_dir(os.path.join(out_dir, "NEPC_Detection_ROC"))
    pdf_paths = {name: os.path.join(roc_dir, f"crpc_uw_phenotype_panel_{name}") for name in PROGRAM_SCORE_LABELS}
    if not args.overwrite and all(os.path.exists(f"{path}.pdf") for path in pdf_paths.values()):
        return

    print("\n  ── CRPC-UW phenotype panel (TFx / AR.10 / NE.10) ──")
    records = _crpc_uw_phenotype_records()
    records = records[records["group"].isin(_CRPC_UW_PANEL_GROUP_ORDER)].reset_index(drop=True)
    if records.empty:
        print("    [skip] CRPC-UW phenotype panel: no labelled samples")
        return

    bundle = _nepc_cohort_mdn_bundle("CRPC-UW", args.minimum_tfx)
    pred_wide = bundle["pred_wide"]
    if pred_wide is None or pred_wide.empty:
        print("    [skip] CRPC-UW phenotype panel: no predictions available")
        return

    records = records[records["sample"].isin({str(sample) for sample in pred_wide.columns})].reset_index(drop=True)
    if records.empty:
        print("    [skip] CRPC-UW phenotype panel: no labelled samples have predictions")
        return

    scores = _ne_ar_scores(bundle, args.montecarlo_draws)
    composite = _ne_minus_ar(scores)
    export_rows: List[Dict[str, Any]] = []
    for score_name, table in scores.tables().items():
        if score_name not in PROGRAM_SCORE_LABELS:
            continue
        _plot_crpc_uw_phenotype_panel(
            records, table.loc["AR.10"], table.loc["NE.10"], composite, pdf_paths[score_name],
            f"CRPC-UW Phenotype Panel \u2014 AR.10 / NE.10 ({PROGRAM_SCORE_LABELS[score_name]})", PROGRAM_SCORE_LABELS[score_name],
        )
        for _, row in records.iterrows():
            sample = str(row["sample"])
            export_rows.append({
                "score": score_name, "sample": sample, "group": row["group"], "subtypes": ",".join(row["subtypes"]),
                "tfx": float(row["tfx"]), "ar10_score": float(table.at["AR.10", sample]), "ne10_score": float(table.at["NE.10", sample]),
                "ne_minus_ar_standardized": float(composite[sample]),
            })
    pd.DataFrame(export_rows).to_csv(os.path.join(roc_dir, "crpc_uw_phenotype_panel_inputs.tsv"), sep="\t", index=False)
    print("    CRPC-UW phenotype panel plots saved")


def run_patient_discovery(args: argparse.Namespace) -> None:
    """Discovery cohort analysis: cohorts scored without tumor RNA.

    Iterates over all configured discovery cohorts and generates heatmaps,
    expression profiles, and prediction exports for each available model.
    """
    print("\n" + "=" * 70)
    print("  ANALYSIS GROUP: Discovery_Patient")
    print("=" * 70)

    if should_skip_section("Discovery_Patient", args):
        return

    out_dir = section_results_dir("Discovery_Patient")
    write_run_manifest("Discovery_Patient", out_dir, args)
    # Default: iterate over all discovery cohorts
    for cohort, subtype_label in _DISCOVERY_COHORTS:
        print(f"\n  ── Cohort: {cohort} ──")
        _run_discovery_cohort(
            cohort,
            subtype_label,
            out_dir,
            args,
        )

    _run_nepc_detection_roc(out_dir, args)
    _run_crpc_uw_phenotype_panel(out_dir, args)

    print("\n  Done")
