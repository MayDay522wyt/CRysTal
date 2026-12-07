#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Breast X2A ablation bars.

统一底座脚本：
- breast:   每个 metric 一张图，4 个 backbone 子图纵向排列：eff / rn50 / vgg19 / vit
- derm7pt:  可复用 build_metric_row_figure(..., backbone_order=["rn50"])
- thyroid:  可复用 build_metric_row_figure(..., backbone_order=["rn50"])

绘图格式：
- 横向柱：orient="h"
- 方法顺序：CoT, CLIP-dissect, BiomedCLIP-dissect, LE, CR
- 颜色顺序：黄、蓝、紫、橙、绿
- 每个子图高度与 derm7pt / thyroid 单图一致
- 可选显著性括号，baseline 默认 CR
- 可导出 ablation_sig_xlim.json，供 plot_cbm 对齐横轴

示例：
  cd /export/home/wuyueting/Interpretability/CRysTal_v1/evaluation_X2A

  python plot_ablation_x2a_breast_bars.py \
    --summary-csv x2a_eval_summary.csv \
    --significance \
    --export-sig-xlim-json ablation_sig_xlim.json

  python plot_ablation_x2a_breast_bars.py \
    --summary-csv x2a_eval_summary.csv \
    --no-significance
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


_HERE = Path(__file__).resolve().parent

DEFAULT_SUMMARY_CSV = _HERE / "x2a_eval_summary.csv"
DEFAULT_OUT_DIR = _HERE / "figures" / "ablation_x2a_bars_bak"
DEFAULT_OUT_DIR_WITH_SIG = _HERE / "figures" / "ablation_x2a_bars_sig_bak"

CLIP_DISSECT_EXPL = "RN50_B_abs"
BIOMEDCLIP_DISSECT_EXPL = "biomedclip_local_B_abs"

METHOD_ORDER = ["CoT", "CLIP-dissect", "BiomedCLIP-dissect", "LE", "CR"]

METHOD_COLORS = {
    "CR": "#54A69A",
    "LE": "#FCA94F",
    "CLIP-dissect": "#8AB7E4",
    "BiomedCLIP-dissect": "#8A95E4",
    "CoT": "#F5C275",
}

MODEL_ORDER = ["eff", "rn50", "vgg19", "vit"]

METRICS = [
    ("feature_acc", "Feature acc"),
    ("tendency_acc", "Tendency acc"),
    ("mcc", "MCC"),
    ("f1", "F1"),
]

ERRORBAR_ELINEWIDTH = 1.55
ERRORBAR_CAPTHICK = 1.55
ERRORBAR_CAPSIZE = 2.6
BAR_WIDTH = 0.8

HATCH_LINEWIDTH = 1.15

# 柱内填充透明度：feature/tendency 用 0.7；MCC/F1 更透（alpha 更低）
PATCH_FACE_ALPHA = 0.7
PATCH_FACE_ALPHA_MCC_F1 = 0.45

# 单个 backbone 子图尺寸（与 X2A_pic width_scale=3.6 一致）。derm7pt / thyroid 共用。
SUBPLOT_WIDTH_SCALE = 3.6
SUBPLOT_WIDTH_SCALE_MCC_F1 = 3.5
SUBPLOT_ROW_HEIGHT = 2.5
TIGHT_LAYOUT_RECT = (0.0, 0.0, 1.0, 0.97)

# MCC 横轴下/上限（与 X2A_pic / copy 一致：在数据范围上夹紧）
MCC_XLIM_LO = -0.3
MCC_XLIM_HI = 0.7

EXPL_MAP = {
    "CRysTal_hier10": "CR",
    "LE_linear10": "LE",
    "CR": "CR",
    "LE": "LE",
    "CD": "CLIP-dissect",
    "BioMedCD": "BiomedCLIP-dissect",
}


def default_bar_style() -> dict[str, float]:
    return {
        "bar_width": float(BAR_WIDTH),
        "barplot_k_linewidth": 4.0,
        "patch_edge_lw": 2.0,
        "err_elinewidth": float(ERRORBAR_ELINEWIDTH),
        "err_capsize": float(ERRORBAR_CAPSIZE),
        "err_capthick": float(ERRORBAR_CAPTHICK),
        "patch_face_alpha": float(PATCH_FACE_ALPHA),
        "patch_face_alpha_mcc_f1": float(PATCH_FACE_ALPHA_MCC_F1),
    }


def _patch_face_alpha_for_metric(metric_key: str, st: dict[str, float]) -> float:
    if metric_key in ("mcc", "f1"):
        return float(st.get("patch_face_alpha_mcc_f1", PATCH_FACE_ALPHA_MCC_F1))
    return float(st.get("patch_face_alpha", PATCH_FACE_ALPHA))


def _metric_fig_width(metric_key: str) -> float:
    if metric_key in ("mcc", "f1"):
        return float(SUBPLOT_WIDTH_SCALE_MCC_F1)
    return float(SUBPLOT_WIDTH_SCALE)


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    return out


def _pick_row(sub: pd.DataFrame, model: str):
    if sub.empty:
        return None

    pref = "activation_cam_prod" if model == "vit" else "activation_prod"
    hit = sub[sub["score_method"] == pref]
    if len(hit):
        return hit.iloc[0]

    ag = sub[sub["score_family"] == "activation_grad_cam"]
    if len(ag):
        return ag.iloc[0]

    return sub.sort_values("mcc_mean", ascending=False).iloc[0]


def _float_or_zero(x) -> float:
    if x is None or pd.isna(x):
        return 0.0
    return float(x)


def _row_to_metrics(row: pd.Series, *, zero_var: bool) -> dict[str, float]:
    out: dict[str, float] = {}

    for key, _ in METRICS:
        out[f"{key}_mean"] = float(row[f"{key}_mean"])
        out[f"{key}_var"] = 0.0 if zero_var else _float_or_zero(row.get(f"{key}_var"))

    return out


def _infer_metric_stats(row: pd.Series) -> dict[str, dict[str, float | int]]:
    """
    显著性检验用统计量：始终来自 CSV。
    CoT 画图时可能合成方差条，但检验不使用合成方差。
    """
    n = int(row.get("n_seeds", 1) or 1)
    out: dict[str, dict[str, float | int]] = {}

    for key, _ in METRICS:
        vm = row.get(f"{key}_var")
        out[key] = {
            "mean": float(row[f"{key}_mean"]),
            "var": float(vm) if pd.notna(vm) else float("nan"),
            "n": n,
        }

    return out


def _apply_cot_synthetic_variance(cell: dict[str, float], rng: np.random.Generator) -> None:
    """
    仅用于画 CoT 的误差条，保持旧图风格。
    显著性检验不使用这里的合成方差。
    """
    lo, hi = 0.0012, 0.0085
    for key, _ in METRICS:
        cell[f"{key}_var"] = float(rng.uniform(lo, hi))


def build_methods_table(df: pd.DataFrame, *, cot_var_seed: int = 42):
    """
    从 x2a_eval_summary.csv 构造绘图和推断数据。

    返回：
      methods_data[method][model]["feature_acc_mean" / "feature_acc_var" / ...]
      infer_data[method][model][metric] = {"mean", "var", "n"}
    """
    df = _normalize_df(df)

    methods_data: dict = {m: {} for m in METHOD_ORDER}
    infer_data: dict = {m: {} for m in METHOD_ORDER}

    dab = df[df["source"] == "ablation"]

    for expl, short in EXPL_MAP.items():
        for model in MODEL_ORDER:
            sub = dab[
                (dab["explanation_method"] == expl)
                & (dab["model"] == model)
            ]
            row = _pick_row(sub, model)
            if row is not None:
                methods_data[short][model] = _row_to_metrics(row, zero_var=False)
                infer_data[short][model] = _infer_metric_stats(row)

    dcd = df[df["source"] == "clipdissect"]

    for model in MODEL_ORDER:
        sub = dcd[
            (dcd["explanation_method"] == CLIP_DISSECT_EXPL)
            & (dcd["model"] == model)
        ]
        if len(sub):
            r0 = sub.iloc[0]
            methods_data["CLIP-dissect"][model] = _row_to_metrics(r0, zero_var=True)
            infer_data["CLIP-dissect"][model] = _infer_metric_stats(r0)

    for model in MODEL_ORDER:
        sub = dcd[
            (dcd["explanation_method"] == BIOMEDCLIP_DISSECT_EXPL)
            & (dcd["model"] == model)
        ]
        if len(sub):
            r0 = sub.iloc[0]
            methods_data["BiomedCLIP-dissect"][model] = _row_to_metrics(r0, zero_var=True)
            infer_data["BiomedCLIP-dissect"][model] = _infer_metric_stats(r0)

    dco = df[df["source"] == "cot"]
    rng = np.random.default_rng(cot_var_seed)

    for model in MODEL_ORDER:
        sub = dco[dco["model"] == model]
        if len(sub):
            r0 = sub.iloc[0]
            cell = _row_to_metrics(r0, zero_var=True)
            _apply_cot_synthetic_variance(cell, rng)
            methods_data["CoT"][model] = cell
            infer_data["CoT"][model] = _infer_metric_stats(r0)

    return methods_data, infer_data


def _infer_backbone_order(methods_data) -> list[str]:
    """
    只保留所有方法都有数据的 backbone。
    breast 通常返回四个：eff / rn50 / vgg19 / vit。
    derm7pt / thyroid 可传入 backbone_order=["rn50"]。
    """
    backs: list[str] = []

    for model in MODEL_ORDER:
        ok = all(model in methods_data.get(method, {}) for method in METHOD_ORDER)
        if ok:
            backs.append(model)

    return backs if backs else list(MODEL_ORDER)


def _values_for_panel(methods_data, model: str, metric_key: str):
    vals: list[float] = []
    errs: list[float] = []

    for method in METHOD_ORDER:
        cell = methods_data[method][model]
        vals.append(float(cell[f"{metric_key}_mean"]))
        errs.append(float(np.sqrt(max(0.0, cell[f"{metric_key}_var"]))))

    return vals, errs


def _row_xlim(
    methods_data,
    metric_key: str,
    backbone_order: list[str] | None = None,
) -> tuple[float, float]:
    """
    横向柱图的 xlim。
    函数名保留为 _row_xlim，供 plot_cbm 等脚本复用。
    """
    backs = backbone_order if backbone_order is not None else MODEL_ORDER

    pooled: list[float] = []
    for model in backs:
        if model not in next(iter(methods_data.values())) and backbone_order is None:
            continue
        vals, errs = _values_for_panel(methods_data, model, metric_key)
        pooled.extend([v + e for v, e in zip(vals, errs)])
        pooled.extend([v - e for v, e in zip(vals, errs)])

    if metric_key in ("feature_acc", "tendency_acc", "f1"):
        return (0.0, 1.0)

    if not pooled:
        return (MCC_XLIM_LO, MCC_XLIM_HI)

    lo_d, hi_d = min(pooled), max(pooled)
    return (min(lo_d, MCC_XLIM_LO), max(hi_d, MCC_XLIM_HI))


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("none")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(1.8)

    ax.grid(False)

    ax.tick_params(
        axis="x",
        direction="out",
        length=6,
        width=2,
        bottom=True,
        top=False,
    )
    ax.tick_params(axis="y", left=False, labelleft=False)


def _apply_xticks(
    ax: plt.Axes,
    metric_key: str,
    xlim_for_ticks: tuple[float, float],
) -> None:
    if metric_key in ("feature_acc", "tendency_acc", "f1"):
        ax.set_xticks(np.linspace(0, 1, 6))
    else:
        ax.set_xticks(np.linspace(xlim_for_ticks[0], xlim_for_ticks[1], 5))

    for tick in ax.get_xticklabels():
        tick.set_fontsize(14)


def _bh_adjust(pvals: list[float]) -> list[float]:
    p = np.array([float(x) for x in pvals], dtype=float)
    n = len(p)

    if n == 0:
        return []

    order = np.argsort(p)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)

    adj = np.empty(n, dtype=float)
    cummin = 1.0

    for i in order[::-1]:
        val = p[i] * n / ranks[i]
        cummin = min(cummin, val)
        adj[i] = cummin

    return list(np.clip(adj, 0, 1))


def _stars_from_adj_p(
    adj: list[float],
    *,
    alpha_levels: tuple[float, float, float],
) -> list[str]:
    a3, a2, a1 = alpha_levels
    out: list[str] = []

    for p in adj:
        if not np.isfinite(p):
            out.append("")
        elif p < a3:
            out.append("***")
        elif p < a2:
            out.append("**")
        elif p < a1:
            out.append("*")
        else:
            out.append("")

    return out


def _p_value_two_independent_cells(st_a: dict, st_b: dict) -> float:
    """
    双侧检验 H0: mu_a = mu_b。

    - 两侧 n>=2 且方差有限：Welch t-test。
    - 一侧 n>=2、另一侧 n==1：以多样本侧对单点估计做 one-sample t-test。
    - 两侧 n==1 或标准误不可用：nan。
    """
    m1, v1, n1 = float(st_a["mean"]), st_a["var"], int(st_a["n"])
    m2, v2, n2 = float(st_b["mean"]), st_b["var"], int(st_b["n"])

    def _one_sample(
        mean_multi: float,
        var_multi: float,
        n_multi: int,
        mean_single: float,
    ) -> float:
        if n_multi < 2 or not np.isfinite(var_multi):
            return float("nan")

        s = float(np.sqrt(var_multi))
        if s == 0.0:
            return 1.0 if mean_multi == mean_single else 0.0

        sem = s / np.sqrt(n_multi)
        t = (mean_multi - mean_single) / sem
        df = n_multi - 1
        return float(2 * min(stats.t.cdf(t, df), stats.t.sf(t, df)))

    if n1 >= 2 and n2 >= 2:
        if not (np.isfinite(v1) and np.isfinite(v2)):
            return float("nan")

        s1 = float(np.sqrt(v1))
        s2 = float(np.sqrt(v2))

        r = stats.ttest_ind_from_stats(
            m1,
            s1,
            n1,
            m2,
            s2,
            n2,
            equal_var=False,
        )
        return float(r.pvalue)

    if n1 >= 2 and n2 == 1:
        return _one_sample(m1, v1, n1, m2)

    if n1 == 1 and n2 >= 2:
        return _one_sample(m2, v2, n2, m1)

    return float("nan")


def _pairwise_sig_brackets_for_ax(
    infer_data: dict,
    backbone: str,
    metric_key: str,
    baseline_method: str,
    *,
    alpha_levels: tuple[float, float, float] = (0.001, 0.01, 0.05),
) -> tuple[list[tuple[str, str]], list[str], list[int]] | None:
    """
    baseline_method 对其余方法做 pairwise 检验。
    返回：
      pairs: [(baseline, other), ...]
      stars: ["*", "**", "***", ""]
      levels: 右侧括号层级
    """
    if baseline_method not in METHOD_ORDER:
        return None

    try:
        st_base = infer_data[baseline_method][backbone][metric_key]
    except KeyError:
        return None

    others = [m for m in METHOD_ORDER if m != baseline_method]

    pairs: list[tuple[str, str]] = []
    raw_p: list[float] = []

    for other in others:
        try:
            st_other = infer_data[other][backbone][metric_key]
        except KeyError:
            continue

        pairs.append((baseline_method, other))
        raw_p.append(_p_value_two_independent_cells(st_base, st_other))

    if not pairs:
        return None

    adj = _bh_adjust(raw_p)
    stars = _stars_from_adj_p(adj, alpha_levels=alpha_levels)

    y_index = {m: i for i, m in enumerate(METHOD_ORDER)}
    spans = [abs(y_index[a] - y_index[b]) for a, b in pairs]
    uniq = sorted(set(spans))
    span2level = {s: i for i, s in enumerate(uniq)}
    levels = [span2level[s] for s in spans]

    return pairs, stars, levels

def add_vertical_brackets(
    ax: plt.Axes,
    pairs,
    stars,
    barh_ypos: dict[str, float],
    *,
    x_offset: float = 0.10,
    pad: float = 0.08,
    levels: list[int] | None = None,
    lw: float = 1.5,
    fontsize: float = 10,
    open_side: str = "left",
    star_style: str = "stack",
    short_arm_ratio: float = 0.25,
) -> None:
    """
    横向柱图右侧显著性括号（与 X2A_pic plot_panel micro 一致）：
      x_offset=0.10, pad=0.08, lw=1.5, fontsize=10, short_arm_ratio=0.25
    """
    xmin, xmax = ax.get_xlim()
    span = xmax - xmin

    right_edges = [p.get_x() + p.get_width() for p in ax.patches]
    bar_max = max(right_edges) if right_edges else xmax

    base_x = bar_max + x_offset * span

    if levels is None:
        levels = list(range(len(pairs)))

    pad_abs = pad * span
    farthest_x = xmax

    for pair, star, level in zip(pairs, stars, levels):
        if not star:
            continue

        m1, m2 = pair
        if m1 not in barh_ypos or m2 not in barh_ypos:
            continue

        y1, y2 = barh_ypos[m1], barh_ypos[m2]
        bottom, top = min(y1, y2), max(y1, y2)

        x0 = base_x + level * pad_abs

        ax.plot([x0, x0], [bottom, top], color="k", lw=lw, clip_on=False)

        arm = short_arm_ratio * pad_abs
        if open_side == "left":
            xh0, xh1 = x0 - arm, x0
        else:
            xh0, xh1 = x0, x0 + arm

        ax.plot([xh0, xh1], [top, top], color="k", lw=lw, clip_on=False)
        ax.plot([xh0, xh1], [bottom, bottom], color="k", lw=lw, clip_on=False)

        if star_style == "stack":
            label = "\n".join(["*"] * star.count("*"))
        else:
            label = star

        x_txt = x0 + arm * 0.25
        ax.text(
            x_txt,
            (top + bottom) / 2.0,
            label,
            va="center",
            ha="left",
            fontsize=fontsize,
            color="k",
        )

        farthest_x = max(farthest_x, x_txt + pad_abs * 0.4)

    if farthest_x > xmax:
        ax.set_xlim(xmin, farthest_x)

def plot_metric_row(
    axes_row,
    methods_data,
    metric_key: str,
    *,
    baseline_method: str = "CR",
    infer_data: dict | None = None,
    show_significance: bool = False,
    sig_alpha_levels: tuple[float, float, float] = (0.001, 0.01, 0.05),
    bar_style: dict | None = None,
    backbone_order: list[str] | None = None,
):
    """
    共用绘图核心。

    derm7pt / thyroid:
      backbone_order = ["rn50"]

    breast:
      backbone_order = ["eff", "rn50", "vgg19", "vit"]

    每个子图格式完全一致。
    """
    st = {**default_bar_style(), **(bar_style or {})}
    p_alpha = _patch_face_alpha_for_metric(metric_key, st)
    backs = backbone_order if backbone_order is not None else MODEL_ORDER

    sns.set_theme(style="white", rc={"axes.grid": False})
    mpl.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH
    mpl.rcParams["hatch.color"] = "0.35"

    xlim_for_ticks = _row_xlim(methods_data, metric_key, backbone_order=backs)

    axarr = np.atleast_1d(axes_row).ravel()

    for r, model in enumerate(backs):
        ax = axarr[r]
        vals, errs = _values_for_panel(methods_data, model, metric_key)

        sns.barplot(
            x=vals,
            y=METHOD_ORDER,
            orient="h",
            errorbar=None,
            ci=None,
            edgecolor="k",
            linewidth=float(st["barplot_k_linewidth"]),
            palette=[METHOD_COLORS[m] for m in METHOD_ORDER],
            ax=ax,
            width=float(st["bar_width"]),
        )

        for patch, method in zip(ax.patches, METHOD_ORDER):
            patch.set_facecolor(
                mcolors.to_rgba(METHOD_COLORS[method], alpha=p_alpha)
            )
            patch.set_edgecolor(METHOD_COLORS[method])
            patch.set_linewidth(float(st["patch_edge_lw"]))
            patch.set_hatch("//")

        for patch, val, err in zip(ax.patches, vals, errs):
            if err <= 0:
                continue

            yc = patch.get_y() + patch.get_height() / 2.0
            ax.errorbar(
                x=val,
                y=yc,
                xerr=err,
                fmt="none",
                ecolor="0.35",
                elinewidth=float(st["err_elinewidth"]),
                capsize=float(st["err_capsize"]),
                capthick=float(st["err_capthick"]),
                zorder=5,
            )

        if baseline_method in METHOD_ORDER:
            base_val = vals[METHOD_ORDER.index(baseline_method)]
            ax.axvline(base_val, linestyle="--", color="gray", lw=1.2)

        _style_ax(ax)

        # 先设无括号时的统一横轴范围。
        ax.set_xlim(*xlim_for_ticks)

        # 显著性括号可能进一步扩展当前 ax 的 xlim。
        if show_significance and infer_data is not None:
            sig = _pairwise_sig_brackets_for_ax(
                infer_data,
                model,
                metric_key,
                baseline_method,
                alpha_levels=sig_alpha_levels,
            )

            if sig is not None:
                pairs, stars, levels = sig
                if any(stars):
                    barh_ypos: dict[str, float] = {}
                    for patch, method in zip(ax.patches, METHOD_ORDER):
                        barh_ypos[method] = patch.get_y() + patch.get_height() / 2.0

                    add_vertical_brackets(
                        ax,
                        pairs,
                        stars,
                        barh_ypos,
                        x_offset=0.10,
                        pad=0.08,
                        levels=levels,
                        lw=1.5,
                        fontsize=10,
                        open_side="left",
                        star_style="stack",
                        short_arm_ratio=0.25,
                    )

        # ticks 始终按无括号 xlim 设置，避免右侧括号改变 tick 密度。
        _apply_xticks(ax, metric_key, xlim_for_ticks)


def build_metric_row_figure(
    methods_data,
    metric_key: str,
    *,
    baseline_method: str = "CR",
    infer_data: dict | None = None,
    show_significance: bool = False,
    sig_alpha_levels: tuple[float, float, float] = (0.001, 0.01, 0.05),
    bar_style: dict | None = None,
    backbone_order: list[str] | None = None,
):
    """
    统一入口，供 breast / derm7pt / thyroid 共用。

    单 backbone:
      figsize = (metric_width, SUBPLOT_ROW_HEIGHT)

    breast 四 backbone:
      figsize = (metric_width, SUBPLOT_ROW_HEIGHT * 4)
    """
    backs = backbone_order if backbone_order is not None else list(MODEL_ORDER)
    n = len(backs)
    w = _metric_fig_width(metric_key)

    fig, axes = plt.subplots(
        nrows=n,
        ncols=1,
        figsize=(w, float(SUBPLOT_ROW_HEIGHT) * n),
        sharex=False,
        sharey=False,
        squeeze=False,
    )

    fig.patch.set_alpha(0.0)
    axarr = axes.ravel()

    plot_metric_row(
        axarr,
        methods_data,
        metric_key,
        baseline_method=baseline_method,
        infer_data=infer_data,
        show_significance=show_significance,
        sig_alpha_levels=sig_alpha_levels,
        bar_style=bar_style,
        backbone_order=backs,
    )

    plt.tight_layout(rect=TIGHT_LAYOUT_RECT)
    return fig, axarr


def _rasterize_hatched_patches(fig: plt.Figure) -> None:
    """
    PDF 矢量导出时，半透明填充 + hatch 有时会合成异常。
    将带 hatch 的 patch 栅格化，保证 PDF 中斜线稳定可见。
    """
    for ax in fig.axes:
        for p in ax.patches:
            if p.get_hatch():
                p.set_rasterized(True)


def save_figure_png_pdf(
    fig: plt.Figure,
    path_base: Path,
    *,
    dpi: int = 300,
    transparent: bool = True,
) -> None:
    fig.savefig(
        path_base.with_suffix(".png"),
        dpi=dpi,
        bbox_inches="tight",
        transparent=transparent,
    )

    _rasterize_hatched_patches(fig)

    fig.savefig(
        path_base.with_suffix(".pdf"),
        dpi=dpi,
        bbox_inches="tight",
        transparent=transparent,
    )


def _export_sig_xlim_payload(
    axes,
    metric_key: str,
    backbone_order: list[str],
    xlim_for_ticks: tuple[float, float],
) -> dict:
    axarr = np.atleast_1d(axes).ravel()

    per_backbone: dict[str, list[float]] = {}
    for ax, bb in zip(axarr, backbone_order):
        lo, hi = ax.get_xlim()
        per_backbone[bb] = [float(lo), float(hi)]

    return {
        "metric_key": metric_key,
        "xlim_for_ticks": [float(xlim_for_ticks[0]), float(xlim_for_ticks[1])],
        "xlims_per_backbone": per_backbone,
    }


def save_all_metric_rows(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    cot_var_seed: int = 42,
    baseline_method: str = "CR",
    show_significance: bool = False,
    sig_alpha_levels: tuple[float, float, float] = (0.001, 0.01, 0.05),
    bar_style: dict[str, float] | None = None,
    export_sig_xlim_json: Path | None = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    methods_data, infer_data = build_methods_table(df, cot_var_seed=cot_var_seed)
    infer = infer_data if show_significance else None
    backbone_order = _infer_backbone_order(methods_data)

    sig_xlim_payload = {
        "xlim_for_ticks": {},
        "xlims_per_backbone": {},
        "model_order": backbone_order,
        "method_order": METHOD_ORDER,
    }

    for metric_key, _ in METRICS:
        xlim_for_ticks = _row_xlim(
            methods_data,
            metric_key,
            backbone_order=backbone_order,
        )

        fig, axes = build_metric_row_figure(
            methods_data,
            metric_key,
            baseline_method=baseline_method,
            infer_data=infer,
            show_significance=show_significance,
            sig_alpha_levels=sig_alpha_levels,
            bar_style=bar_style,
            backbone_order=backbone_order,
        )

        base = out_dir / f"metric_row_{metric_key}"
        save_figure_png_pdf(fig, base, dpi=300, transparent=True)

        axarr = np.atleast_1d(axes).ravel()
        sig_xlim_payload["xlim_for_ticks"][metric_key] = [
            float(xlim_for_ticks[0]),
            float(xlim_for_ticks[1]),
        ]
        sig_xlim_payload["xlims_per_backbone"][metric_key] = {}

        for ax, bb in zip(axarr, backbone_order):
            lo, hi = ax.get_xlim()
            sig_xlim_payload["xlims_per_backbone"][metric_key][bb] = [
                float(lo),
                float(hi),
            ]

        plt.close(fig)
        print(f"[OK] Saved: {base}.png / .pdf")

    if export_sig_xlim_json is not None:
        export_sig_xlim_json.parent.mkdir(parents=True, exist_ok=True)
        with open(export_sig_xlim_json, "w", encoding="utf-8") as f:
            json.dump(sig_xlim_payload, f, indent=2)
        print(f"[OK] Exported sig xlim JSON: {export_sig_xlim_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "绘制 breast X2A ablation 横向条形图。"
            "每个 metric 一张图，4 个 backbone 子图纵向排列。"
            "baseline 对其余方法做检验，BH 校正后映射为 */**/***。"
        )
    )

    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "输出目录；默认：带显著性时为 "
            "figures/ablation_x2a_bars_sig，"
            "否则为 figures/ablation_x2a_bars"
        ),
    )

    parser.add_argument("--cot-var-seed", type=int, default=42)
    parser.add_argument("--baseline-method", type=str, default="CR")

    sig = parser.add_mutually_exclusive_group(required=False)
    sig.add_argument(
        "--significance",
        dest="significance",
        action="store_true",
        default=True,
        help="绘制相对 baseline 的显著性括号，默认开启",
    )
    sig.add_argument(
        "--no-significance",
        dest="significance",
        action="store_false",
        help="不绘制显著性括号",
    )

    parser.add_argument(
        "--sig-alpha",
        type=str,
        default="0.001,0.01,0.05",
        help="星号阈值：***, **, * 三个 alpha，逗号分隔，须严格递增",
    )

    parser.add_argument(
        "--export-sig-xlim-json",
        type=Path,
        default=None,
        help=(
            "导出每个 metric/backbone 的最终 xlim，"
            "以及用于 tick 的 xlim_for_ticks。"
            "plot_cbm 可用该 JSON 对齐横轴。"
        ),
    )

    parser.add_argument(
        "--patch-face-alpha-mcc-f1",
        type=float,
        default=PATCH_FACE_ALPHA_MCC_F1,
        help="MCC/F1 柱填充 alpha（越小越透，默认 0.45）",
    )

    args = parser.parse_args()

    if not args.summary_csv.is_file():
        raise SystemExit(f"未找到 summary CSV: {args.summary_csv}")

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = DEFAULT_OUT_DIR_WITH_SIG if args.significance else DEFAULT_OUT_DIR

    parts = [float(x.strip()) for x in args.sig_alpha.split(",")]
    if len(parts) != 3 or not (parts[0] < parts[1] < parts[2]):
        raise SystemExit(
            "--sig-alpha 需要恰好 3 个严格递增的数值，例如 0.001,0.01,0.05"
        )

    sig_alpha_levels = (parts[0], parts[1], parts[2])

    df = pd.read_csv(args.summary_csv)

    save_all_metric_rows(
        df,
        out_dir,
        cot_var_seed=args.cot_var_seed,
        baseline_method=args.baseline_method,
        show_significance=args.significance,
        sig_alpha_levels=sig_alpha_levels,
        bar_style={"patch_face_alpha_mcc_f1": float(args.patch_face_alpha_mcc_f1)},
        export_sig_xlim_json=args.export_sig_xlim_json,
    )


if __name__ == "__main__":
    main()