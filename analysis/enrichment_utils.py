"""Shared enrichment and ssGSEA helpers for analysis workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd



def require_existing_path(path: Path, *, description: str) -> Path:
    """Return *path* when it exists, otherwise raise a precise file error."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required {description}: {path}")
    return path


def load_gmt(path: Path, *, description: str) -> Dict[str, List[str]]:
    """Parse a GMT file into a mapping from set name to gene symbols."""
    require_existing_path(path, description=description)

    genesets: Dict[str, List[str]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            genesets[parts[0]] = [gene_name for gene_name in parts[2:] if gene_name]
    return genesets


def prepare_expression_matrix_for_scores(
    expr_df: pd.DataFrame,
    *,
    context: str,
) -> pd.DataFrame:
    """Drop NaN-bearing rows before pathway scoring."""
    del context

    prepared = expr_df.copy()
    prepared.index = pd.Index([str(gene_name) for gene_name in prepared.index])
    if prepared.empty:
        return prepared

    invalid_rows = prepared.isna().any(axis=1)
    if bool(invalid_rows.any()):
        prepared = prepared.loc[~invalid_rows]
    return prepared


def build_entrez_to_symbol(
    mane_reference_path: Path,
    *,
    overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build an Entrez ID to gene symbol map from the MANE reference table."""
    require_existing_path(mane_reference_path, description="MANE universal reference table")

    mapping: Dict[str, str] = {}
    with open(mane_reference_path) as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            gene_id_raw = parts[0]
            symbol = parts[3] or (parts[14] if len(parts) > 14 else "")
            entrez = gene_id_raw.replace("GeneID:", "")
            if entrez and symbol:
                mapping[entrez] = symbol
    if overrides:
        mapping.update(overrides)
    return mapping


def convert_entrez_gmt(
    genesets: Dict[str, List[str]],
    *,
    mane_reference_path: Path,
    overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, List[str]]:
    """Convert Entrez-ID gene sets to gene-symbol gene sets via MANE."""
    entrez_to_symbol = build_entrez_to_symbol(
        mane_reference_path,
        overrides=overrides,
    )
    converted: Dict[str, List[str]] = {}
    for name, entrez_ids in genesets.items():
        symbols: List[str] = []
        unmapped: List[str] = []
        for entrez_id in entrez_ids:
            symbol = entrez_to_symbol.get(entrez_id)
            if symbol:
                symbols.append(symbol)
            else:
                unmapped.append(entrez_id)
        if unmapped:
            suffix = "..." if len(unmapped) > 5 else ""
            print(
                f"    GSEA: {name}: {len(unmapped)} unmapped Entrez IDs: "
                f"{unmapped[:5]}{suffix}"
            )
        converted[name] = symbols
    return converted


__all__ = [
    "build_entrez_to_symbol",
    "convert_entrez_gmt",
    "load_gmt",
    "prepare_expression_matrix_for_scores",
    "require_existing_path",
]