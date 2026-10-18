"""Export / format fusion-gate coefficients. Handles binary sklearn layouts."""

from __future__ import annotations

from pathlib import Path
import csv
from typing import List, Tuple

FEATURE_NAMES = [
    "log1p_n_ratings", "mean_rating", "std_rating",
    "cf_confidence", "cb_confidence", "recency_score", "cf_cb_ratio",
]
CLASS_NAMES = {0: "CF", 1: "CB", 2: "Temporal"}


def coef_rows(clf) -> List[Tuple[str, List[float], float]]:
    """
    Returns list of (class_name, coef_vector, intercept).

    Binary logistic regression stores a single coef row for classes_[1]
    vs classes_[0]; we expand it to two readable rows (−coef / +coef).
    """
    classes = [int(c) for c in clf.classes_]
    coef = clf.coef_
    intercept = clf.intercept_
    if coef.ndim == 1:
        coef = coef.reshape(1, -1)

    rows: List[Tuple[str, List[float], float]] = []
    if len(classes) == 2 and coef.shape[0] == 1:
        c0, c1 = classes
        rows.append((CLASS_NAMES.get(c0, str(c0)), (-coef[0]).tolist(), float(-intercept[0])))
        rows.append((CLASS_NAMES.get(c1, str(c1)), coef[0].tolist(), float(intercept[0])))
        return rows

    for i, c in enumerate(classes):
        rows.append((
            CLASS_NAMES.get(c, str(c)),
            coef[i].tolist(),
            float(intercept[i]),
        ))
    return rows


def write_fusion_coefficients_csv(clf, path: Path) -> None:
    fieldnames = ["class"] + FEATURE_NAMES + ["intercept"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for name, coef, intercept in coef_rows(clf):
            row = {"class": name, "intercept": intercept}
            for j, fn in enumerate(FEATURE_NAMES):
                row[fn] = coef[j]
            writer.writerow(row)
