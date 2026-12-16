#!/usr/bin/env python3
"""Compare two analysis result trees: numbers in every shared table, page size and fonts of every shared PDF.

    python analysis/compare_results.py <baseline_dir> <candidate_dir> [--tolerance 1e-9] [--report parity.tsv]

Used to show that a change to the pipeline leaves published panels alone:
run the same group on the same inputs before and after, then compare. A
table differs when its shape, labels or any value (beyond ``--tolerance``
for numbers) differs. A PDF is ``identical drawing`` when its bytes match
once the creation and modification dates are removed, which matplotlib guarantees for the same
data and code. Otherwise its geometry (MediaBox) and embedded font names are
compared and the panel is listed for a visual check: a last-digit change in
a plotted number is enough to change the bytes.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

__all__ = ["compare_tables", "pdf_signature", "compare_trees", "main"]

_MEDIA_BOX = re.compile(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]")
_BASE_FONT = re.compile(rb"/BaseFont\s*/([A-Za-z0-9+\-_,]+)")
_PDF_DATE = re.compile(rb"/(?:CreationDate|ModDate)\s*\([^)]*\)")


def compare_tables(baseline: Path, candidate: Path, tolerance: float) -> str:
    """'identical', or a short description of the first kind of difference found."""
    first, second = pd.read_csv(baseline, sep="\t"), pd.read_csv(candidate, sep="\t")
    if first.shape != second.shape:
        return f"shape {first.shape} vs {second.shape}"
    if list(first.columns) != list(second.columns):
        return "column names or order differ"
    worst = 0.0
    for column in first.columns:
        left, right = first[column], second[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            left_values, right_values = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
            if not np.array_equal(np.isnan(left_values), np.isnan(right_values)):
                return f"missing values differ in {column}"
            difference = np.abs(left_values - right_values)
            worst = max(worst, float(np.nanmax(difference)) if np.isfinite(difference).any() else 0.0)
        elif not left.astype(str).equals(right.astype(str)):
            return f"text differs in {column}"
    return "identical" if worst <= tolerance else f"max abs numeric difference {worst:.3g}"


def pdf_signature(path: Path) -> Dict[str, object]:
    """Page boxes and embedded font names of a PDF, read without rendering it."""
    content = path.read_bytes()
    boxes = [tuple(round(float(value), 2) for value in match) for match in _MEDIA_BOX.findall(content)]
    fonts = sorted({name.decode().split("+")[-1] for name in _BASE_FONT.findall(content)})
    return {"pages": len(boxes), "boxes": boxes, "fonts": fonts}


def compare_trees(baseline: Path, candidate: Path, tolerance: float) -> pd.DataFrame:
    """One row per table or PDF found in either tree, with its comparison status."""
    rows: List[Dict[str, object]] = []
    names = sorted({
        path.relative_to(root) for root in (baseline, candidate)
        for path in root.rglob("*") if path.suffix in (".tsv", ".pdf") and "cache" not in path.parts
    })
    for name in names:
        first, second = baseline / name, candidate / name
        if not first.exists() or not second.exists():
            status = "only in baseline" if first.exists() else "only in candidate"
        elif name.suffix == ".tsv":
            status = compare_tables(first, second, tolerance)
        else:
            if _PDF_DATE.sub(b"", first.read_bytes()) == _PDF_DATE.sub(b"", second.read_bytes()):
                status = "identical drawing"
            else:
                before, after = pdf_signature(first), pdf_signature(second)
                status = "same geometry and fonts" if before == after else f"geometry or fonts differ: {before} vs {after}"
        rows.append({"file": str(name), "kind": name.suffix[1:], "status": status})
    return pd.DataFrame(rows)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compare two analysis result trees.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-9, help="Largest absolute numeric difference treated as identical.")
    parser.add_argument("--report", type=Path, default=None, help="Write the full comparison to this TSV.")
    args = parser.parse_args(argv)
    report = compare_trees(args.baseline, args.candidate, args.tolerance)
    if args.report is not None:
        report.to_csv(args.report, sep="\t", index=False)
    unchanged = report["status"].isin(["identical", "identical drawing"])
    redrawn = report["status"].eq("same geometry and fonts")
    status = report["status"].where(unchanged | redrawn, "DIFFERENT")
    print(status.groupby([report["kind"], status]).size().to_string())
    if redrawn.any():
        print("\nPanels drawn differently at the same size and fonts (check visually):")
        print(report.loc[redrawn, "file"].to_string(index=False))
    if not (unchanged | redrawn).all():
        print(report.loc[~(unchanged | redrawn)].to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
