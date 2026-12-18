"""Audit group: cohort routing, independence checks, the admixture condition grid and the model input schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd

from analysis.cohorts import (
    ELIGIBILITY, PHA_METRICS_PATH, PROJECT_ROOT, TDS_FOLDS, TDS_SPLIT_PATH, WGS_DEPTH_PATH, XGBOOST_CONFIGS, condition_table, leakage_audit,
    load_pha_metrics, load_tds_split, read_comparator_training_counts, read_oof_sample_folds, routing_table,
)
from analysis.common import RunSettings, write_table
from analysis.comparators import (
    DATASETS, METHODS, load_method_matrix, method_path, method_paths, method_registry_table, tds_fold_prediction_path,
)
from analysis.crpc_ra import pluvicto_pair_table

__all__ = ["MODEL_CONFIG_PATH", "audit_inputs", "run_audit"]

MODEL_CONFIG_PATH = PROJECT_ROOT / "trained_models" / "manuscript_model.json"


def audit_inputs() -> List[Path]:
    """Files the audit reads, present or pending."""
    return [
        TDS_SPLIT_PATH, PHA_METRICS_PATH, WGS_DEPTH_PATH, MODEL_CONFIG_PATH, method_path("Proteus", "PHS"),
        *[tds_fold_prediction_path(fold) for fold in TDS_FOLDS],
        *[path for path in XGBOOST_CONFIGS.values() if path.exists()],
    ]


def _feature_schema() -> pd.DataFrame:
    """Every model input in stored order, with mask channels told apart from measured signal."""
    from proteus.data.store import NUCLEOTIDE_CHANNELS, REFERENCE_SCALARS, SCALAR_FEATURES, SIGNAL_CHANNELS, SIGNAL_ENCODING

    reference_meaning = {
        "NumExons": "exon count of the MANE Select transcript",
        "transcript_length": "genomic span of the MANE Select transcript, chr_end - chr_start (bp); not a spliced length",
        "mRNA_size": "exonic bp listed by the reference table; larger than the MANE spliced length, so a proxy and not coding length",
    }
    rows = []
    for index, channel in enumerate(SIGNAL_CHANNELS):
        encoding = SIGNAL_ENCODING.get(channel)
        rows.append({
            "block": "promoter spatial tracks (2,000 bp, gene-oriented)", "index": index, "feature": channel,
            "kind": "mask: 1 where fragment-length statistics are undefined" if encoding is None else "measured cfDNA signal",
            "stored_encoding": "" if encoding is None else f"fill {encoding[0]:g}; clip [{encoding[1]:g}, {encoding[2]:g}]",
        })
    rows += [{"block": "promoter sequence (one-hot, gene-oriented)", "index": index, "feature": base, "kind": "reference sequence", "stored_encoding": ""}
             for index, base in enumerate(NUCLEOTIDE_CHANNELS)]
    for block in ("TSS-window regional scalars", "gene-body regional scalars"):
        rows += [{"block": block, "index": index, "feature": feature, "kind": "measured cfDNA summary", "stored_encoding": ""}
                 for index, feature in enumerate(SCALAR_FEATURES)]
    rows += [{"block": "reference scalars", "index": index, "feature": feature, "kind": reference_meaning[feature], "stored_encoding": ""}
             for index, feature in enumerate(REFERENCE_SCALARS)]
    return pd.DataFrame(rows)


def run_audit(settings: RunSettings) -> List[str]:
    """Routing, independence and condition tables behind Supplementary Table 1; fails loudly on any leak."""
    out_dir = settings.section_dir("Audit")
    write_table(routing_table(), out_dir / "cohort_routing.tsv")
    write_table(pd.DataFrame([
        {"population": name, "minimum_tfx": rule.minimum_tfx, "comparison": ">=" if rule.inclusive else ">", "basis": rule.basis}
        for name, rule in ELIGIBILITY.items()
    ]), out_dir / "eligibility_rules.tsv")
    write_table(method_registry_table(), out_dir / "method_registry.tsv")
    write_table(_feature_schema(), out_dir / "feature_schema.tsv")
    write_table(pd.DataFrame([json.loads(MODEL_CONFIG_PATH.read_text())]).T.rename_axis("setting").reset_index().rename(columns={0: "value"}), out_dir / "checkpoint_architecture.tsv")

    pha = load_pha_metrics()
    phs_samples = list(load_method_matrix("Proteus", "PHS", settings.cache_dir).columns)
    audit = leakage_audit(phs_samples, list(pha.index), read_oof_sample_folds(), read_comparator_training_counts())
    write_table(audit, out_dir / "leakage_audit.tsv")

    split = load_tds_split()
    write_table(split.groupby(["Cohort", "Fold"]).agg(n_samples=("Sample", "size"), n_units=("unit", "nunique")).reset_index(), out_dir / "tds_split_counts.tsv")
    conditions = condition_table(list(pha.index))
    grid = conditions.groupby(["cohort", "target_depth", "target_tfx"]).agg(
        n_mixtures=("unit", "size"), n_parents=("unit", "nunique"), n_donors=("donor", "nunique"),
        achieved_depth_mean=("achieved_depth", "mean"), achieved_depth_min=("achieved_depth", "min"), achieved_depth_max=("achieved_depth", "max"),
        achieved_tfx_mean=("achieved_tfx", "mean"), achieved_tfx_min=("achieved_tfx", "min"), achieved_tfx_max=("achieved_tfx", "max"),
        ichorcna_tfx_mean=("achieved_tfx_ichorcna", "mean"),
    ).reset_index()
    write_table(grid, out_dir / "PHA_condition_grid.tsv")
    parents = conditions.drop_duplicates("unit").set_index("unit")[["cohort", "parental_tfx"]]
    present = set(zip(conditions["unit"], conditions["donor"], conditions["target_tfx"], conditions["target_depth"]))
    absent = [
        {"unit": unit, "cohort": parents.at[unit, "cohort"], "donor": donor, "target_tfx": tfx, "target_depth": depth,
         "parental_tfx": parents.at[unit, "parental_tfx"],
         "reason": "parental tumor fraction below the target" if parents.at[unit, "parental_tfx"] < tfx else "not generated"}
        for unit in parents.index for donor in sorted(conditions["donor"].unique())
        for tfx in sorted(conditions["target_tfx"].unique()) for depth in sorted(conditions["target_depth"].unique())
        if (unit, donor, tfx, depth) not in present
    ]
    write_table(pd.DataFrame(absent), out_dir / "PHA_absent_cells.tsv")
    availability = [{
        "method": method, "dataset": dataset,
        "path": ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in paths) if paths else "not produced by design",
        "available": bool(paths) and all(path.exists() for path in paths),
    } for method in METHODS for dataset in DATASETS for paths in [method_paths(method, dataset)]]
    write_table(pd.DataFrame(availability), out_dir / "method_availability.tsv")
    overlap = pluvicto_pair_table()
    write_table(overlap, out_dir / "CRPC-RA_Pluvicto_overlap.tsv")
    leaked = overlap.loc[overlap["in_tds_training"], "patient"].tolist()
    if leaked:
        raise RuntimeError(f"Overlap patients present in TDS training; their cycle 1 / end-stage pairs are not independent: {leaked}")

    failed = audit.loc[audit["status"].ne("pass")]
    if not failed.empty:
        raise RuntimeError(f"Leakage audit failed: {failed[['check', 'violations']].to_dict('records')}")
    return [f"{len(audit)} independence checks passed", f"{len(absent)} admixture cells absent of {len(absent) + len(conditions)}"]
