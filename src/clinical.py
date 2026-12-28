"""Breast vocabulary shared by fitting, case evaluation and RCF."""
import csv
import json
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BREAST_GROUPS = CONFIGS / "concept2group/breast.json"
BREAST_TABLE = CONFIGS / "tendencies/breast.csv"
CATEGORIES = {"Margin": "margin", "Orientation": "orientation", "Shape": "shape",
              "Echogenicity": "echo", "Calcification": "calcification",
              "Posterior Features": "posterior"}


def canonical_names(names):
    """Keep the legacy unqualified calcification label as an input alias only."""
    normalized = [" ".join(name.casefold().split()) for name in names]
    result = ["calcification (unspecified)" if name == "calcification" else name
              for name in normalized]
    if len(set(result)) != len(result):
        raise ValueError("Duplicate clinical concepts after name normalization.")
    return result


def breast_vocabulary(names=None):
    """Return ordered groups and signs for all descriptors or an explicit subset."""
    with BREAST_TABLE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = canonical_names([r["descriptor"] for r in rows])
    mapping = {k: CATEGORIES[r["category"]] for k, r in zip(keys, rows)}
    signs = {k: int(r["tendency"]) for k, r in zip(keys, rows)}
    if (len(keys) != 27 or set(mapping.values()) != set(CATEGORIES.values())
            or not set(signs.values()) <= {-1, 0, 1}
            or mapping != json.loads(BREAST_GROUPS.read_text(encoding="utf-8"))):
        raise ValueError("Breast grouping and clinical vocabulary are inconsistent.")
    selected = keys if names is None else list(names)
    groups, tendencies = {}, {}
    for name, key in zip(selected, canonical_names(selected)):
        if key not in mapping:
            raise ValueError(f"Unmapped breast labels including {name!r}. Supply a matching --group_mapping.")
        groups.setdefault(mapping[key], []).append(name)
        tendencies[name] = signs[key]
    return groups, tendencies
