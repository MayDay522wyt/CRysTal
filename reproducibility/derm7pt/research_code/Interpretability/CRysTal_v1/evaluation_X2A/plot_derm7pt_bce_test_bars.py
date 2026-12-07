#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Derm7pt BCE：用与 plot_ablation_x2a_breast_bars.py **完全相同** 的画布尺寸与样式，
只输出 **单指标图**（每张一圈 rn50 一行），不生成四联拼图；尺寸与 `plot_ablation_x2a_breast_bars.py`
中单 backbone 行一致，并支持 **显著性括号**（CR 为 baseline）。

数据来自 build_bce_method_comparison_table 的汇总 CSV（含 ± 的标准差）。

示例:
  cd .../CRysTal_v1/evaluation_X2A
  python plot_derm7pt_bce_test_bars.py --show-significance
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

import plot_ablation_x2a_breast_bars as br

_HERE = Path(__file__).resolve().parent

METRIC_MAP = {
    "feature_acc": "feat_acc",
    "tendency_acc": "tend_acc",
    "mcc": "mcc",
    "f1": "f1",
}


def _parse_cell(raw: str) -> tuple[float, float]:
    s = str(raw).strip()
    m = re.match(
        r"^([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*±\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)$",
        s,
    )
    if m:
        return float(m.group(1)), float(m.group(2))
    return float(s), 0.0


def _row_to_short(method_cell: str, kind: str) -> str | None:
    m = str(method_cell)
    k = str(kind).lower()
    if "CRysTal hier" in m:
        return "CR"
    if "LE_linear" in m:
        return "LE"
    if "biomedclip" in m.lower():
        return "BiomedCLIP-dissect"
    if "CD RN50" in m or ("CD" in m and "rn50" in m.lower() and "biomed" not in m.lower()):
        return "CLIP-dissect"
    if k == "cot" or m.startswith("CoT"):
        return "CoT"
    return None


def load_bce_table(
    df: pd.DataFrame,
    *,
    split: str = "test",
) -> tuple[dict, dict[str, int]]:
    """methods_data[method][\"rn50\"] = *_mean / *_var；seed_counts[method] = n_seeds。"""
    d = df[df["split"].astype(str).str.lower() == split.lower()].copy()
    if d.empty:
        raise ValueError(f"no rows with split={split!r}")

    methods_data: dict = {m: {} for m in br.METHOD_ORDER}
    seed_counts: dict[str, int] = {}

    for _, row in d.iterrows():
        sm = _row_to_short(str(row["method"]), str(row.get("kind", "")))
        if sm is None or sm not in br.METHOD_ORDER:
            continue
        cell: dict[str, float] = {}
        for metric_key, _ in br.METRICS:
            col = METRIC_MAP[metric_key]
            mu, std = _parse_cell(row[col])
            cell[f"{metric_key}_mean"] = mu
            cell[f"{metric_key}_var"] = std * std
        methods_data[sm]["rn50"] = cell
        seed_counts[sm] = int(float(row["n_seeds"])) if pd.notna(row.get("n_seeds")) else 1

    missing = [m for m in br.METHOD_ORDER if "rn50" not in methods_data[m]]
    if missing:
        raise ValueError(f"missing methods {missing}; have {list(zip(d['method'], d['kind']))}")
    return methods_data, seed_counts


def build_infer_data(methods_data: dict, seed_counts: dict[str, int]) -> dict:
    """与 breast._pairwise_sig_brackets_for_ax 兼容：infer[method][backbone][metric_key]。"""
    infer: dict = {}
    for m in br.METHOD_ORDER:
        cell = methods_data[m]["rn50"]
        n = int(seed_counts.get(m, 1))
        infer[m] = {
            "rn50": {
                mk: {
                    "mean": float(cell[f"{mk}_mean"]),
                    "var": float(cell[f"{mk}_var"]),
                    "n": n,
                }
                for mk, _ in br.METRICS
            }
        }
    return infer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--csv",
        type=Path,
        default=_HERE / "derm7pt_summary_260505" / "x2a_summary_v2_derm7pt_bce.csv",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_HERE / "derm7pt_summary_260505" / "figures" / "bce_test_rn50",
    )
    p.add_argument("--split", default="test")
    p.add_argument("--baseline", default="CR")
    p.add_argument(
        "--show-significance",
        action="store_true",
        help="相对 baseline 做 Welch / 单样本 t，BH 校正后画括号",
    )
    p.add_argument(
        "--sig-alpha",
        type=float,
        nargs=3,
        default=(0.001, 0.01, 0.05),
        metavar=("A3", "A2", "A1"),
    )
    args = p.parse_args()

    mpl.rcParams["hatch.linewidth"] = br.HATCH_LINEWIDTH
    methods_data, seed_counts = load_bce_table(pd.read_csv(args.csv), split=args.split)
    infer = (
        build_infer_data(methods_data, seed_counts) if args.show_significance else None
    )

    backbone_order = ["rn50"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for metric_key, _ in br.METRICS:
        fig, _axes = br.build_metric_row_figure(
            methods_data,
            metric_key,
            baseline_method=args.baseline,
            infer_data=infer,
            show_significance=bool(args.show_significance),
            sig_alpha_levels=tuple(args.sig_alpha),
            backbone_order=backbone_order,
        )
        base = args.out_dir / f"metric_{metric_key}_test_rn50_sig"
        if not args.show_significance:
            base = args.out_dir / f"metric_{metric_key}_test_rn50"
        br.save_figure_png_pdf(fig, base, dpi=300, transparent=True)
        plt.close(fig)
        print(f"[OK] {base}.png (.pdf)")


if __name__ == "__main__":
    main()
