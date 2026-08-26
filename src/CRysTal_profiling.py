# -*- coding: utf-8 -*-
"""
profile.py
- 读取 LE 的 descriptions.csv 或 CRysTal 的分级 JSON
- 不做 Top-N 截断；不做归一化
- posterior = weight（CSV）或 group_alpha[g] * w_in_group（JSON），可选取绝对值
- 将 posterior 作为权重，对样本的神经元响应做加权求和，生成每张图片的概念得分
"""

import os
import re
import json
import argparse
import datetime
import hashlib
import subprocess
from pathlib import Path
from typing import Optional, List, Tuple
from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients
import numpy as np
import pandas as pd
import torch

from zennit.canonizers import SequentialMergeBatchNorm
from zennit.composites import EpsilonPlusFlat
from crp.concepts import ChannelConcept
from crp.attribution import CondAttribution

# 你环境中的工具模块（保持与原工程一致）
import data_utils
from stat_collect_util import CustomFeatureVisualization


# =========================
# 1) 参数
# =========================
def parse_args():
    parser = argparse.ArgumentParser(description="Neuron profiling from LE CSV or CRysTal JSON (no normalization)")
    # 设备/模型/数据
    parser.add_argument('--device', type=str, default="cuda")
    parser.add_argument('--device-id', type=int, default=1)
    parser.add_argument('--dataset-name', type=str, default="imagenet_val")
    parser.add_argument('--target-model', type=str, default='resnet50')
    parser.add_argument('--target-layer', type=str, default='fc',
                        help="单层名（例如 'resnet.layer4' 或 'fc'）")
    # parser.add_argument('--mode', type=str, default="activation", choices=["activation", "relevance"])
    parser.add_argument(
        '--mode',
        type=str,
        default="activation",
        choices=["activation", "relevance", "activation_cam", "gradient", "gradact"]
    )
    parser.add_argument('--sample-size', type=int, default=None)

    # 标注路径与选项
    parser.add_argument('--label-path', type=str, required=True,
                        help="LE: descriptions.csv 或其目录；CRysTal: group_reports_all.json")
    parser.add_argument('--csv-use-abs', action='store_true',
                        help="LE CSV：对 weight 取绝对值再作为 posterior")
    parser.add_argument('--json-rule', type=str, default='prod', choices=['prod', 'absprod'],
                        help="CRysTal JSON：posterior = alpha*w (prod) 或 |alpha*w| (absprod)")
    parser.add_argument('--method', type=str, default=None,
                    help="标注来源方法：'LE' 或 'CR'。若不填则尽量从路径推断（仅 JSON 时较可靠）")
    parser.add_argument('--train-mode', type=str, default=None,
                    help="训练模式：'allowneg' 或 'nonneg'。若不填则尽量从路径推断（仅 JSON 时较可靠）")


    # 输出
    parser.add_argument('--label-save-dir', type=str, default='profile_results')
    parser.add_argument('--out_dir', type=str, default=None,
                    help="If set, save outputs directly into this directory (no auto nesting).")
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--abs-grad', action='store_true', help="gradient 取绝对值")
    parser.add_argument('--abs-gradact', action='store_true', help="grad×act 取绝对值")
    parser.add_argument('--vit-h', type=int, default=14)
    parser.add_argument('--vit-w', type=int, default=14)
    parser.add_argument('--pool_mode', type=str, default="avg",
                    choices=["avg", "max", "none"],
                    help="How to pool spatial activations/gradients for conv layers.")
    return parser.parse_args()

def resolve_module(model: torch.nn.Module, layer_str: str) -> torch.nn.Module:
    """
    支持:
      - 'fc'
      - 'layer4'
      - 'resnet.layer4'
      - 带整数索引的路径，例如 'model.resnet.layer4[-1]'
    """
    s = layer_str.strip()

    # 1) 直接属性
    if hasattr(model, s):
        return getattr(model, s)

    # 2) resnet 子结构
    if hasattr(model, "resnet") and s.startswith("resnet."):
        obj = model
        for part in s.split("."):
            obj = getattr(obj, part)
        return obj

    # 3) 通用点号访问及整数索引，不执行用户输入。
    obj = model
    path = s[6:] if s.startswith("model.") else s
    token_re = re.compile(r"^([A-Za-z_]\w*)((?:\[-?\d+\])*)$")
    for part in path.split("."):
        match = token_re.fullmatch(part)
        if match is None:
            raise ValueError(f"Invalid layer path component: {part!r}")
        obj = getattr(obj, match.group(1))
        for index in re.findall(r"\[(-?\d+)\]", match.group(2)):
            obj = obj[int(index)]
    if not isinstance(obj, torch.nn.Module):
        raise TypeError(f"Resolved object is not a torch module: {layer_str}")
    return obj


def get_git_revision() -> Optional[str]:
    """Return the repository revision for result provenance when available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def pool_feature(x: torch.Tensor, pool: str = "avg") -> torch.Tensor:
    """
    x: [B,C,H,W] or [B,C]  -> [B,C]
    """
    if x.dim() == 2:
        return x
    if x.dim() == 4:
        if pool == "avg":
            return x.mean(dim=(2, 3))
        elif pool == "max":
            return x.amax(dim=(2, 3))
        else:
            raise ValueError(f"Unknown pool={pool}")
    raise ValueError(f"Unexpected tensor shape: {tuple(x.shape)}")


def make_vit_reshape_transform(h: int, w: int):
    def _rt(tensor: torch.Tensor):
        # tensor: [B, 1+HW, C]  (cls token + patch tokens)
        x = tensor[:, 1:, :].reshape(tensor.size(0), h, w, tensor.size(2))
        x = x.transpose(2, 3).transpose(1, 2)  # -> [B,C,H,W]
        return x
    return _rt


def compute_signal_matrix_aag(
    model: torch.nn.Module,
    dataset,
    target_layer_module: torch.nn.Module,
    preprocess_fn=None,
    device="cuda",
    batch_size=128,
    pool_mode="avg",
    mode="gradact",               # activation_cam | gradient | gradact
    abs_grad=False,
    abs_gradact=False,
    reshape_transform=None,
):
    """
    返回: torch.FloatTensor [N, C] (CPU)
    """
    from torch.utils.data import DataLoader

    model = model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    aag = ActivationsAndGradients(model, [target_layer_module], reshape_transform)

    outs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        if callable(preprocess_fn):
            x = preprocess_fn(x)

        # 强制开启梯度（防止外部某处用了 no_grad/inference_mode）
        with torch.enable_grad():
            # 确保参数可导（有些工程里会把 requires_grad 关掉）
            for p in model.parameters():
                p.requires_grad_(True)

            model.zero_grad(set_to_none=True)

            logits = aag(x)                      # <- 必须在 enable_grad 里面
            pred = logits.argmax(dim=1)

            y = logits[torch.arange(logits.size(0), device=device), pred].sum()

            if mode in ("gradient", "gradact"):
                y.backward()

            A = aag.activations[0]
            A2 = pool_feature(A, pool=pool_mode)

            if mode == "activation_cam":
                S = A2
            else:
                G = aag.gradients[0]
                G2 = pool_feature(G, pool=pool_mode)
                if abs_grad:
                    G2 = G2.abs()
                if mode == "gradient":
                    S = G2
                else:
                    S = A2 * G2
                    if abs_gradact:
                        S = S.abs()

        outs.append(S.detach().cpu())

        # 清空缓存，防止累积
        aag.activations = []
        aag.gradients = []

    aag.release()
    return torch.cat(outs, dim=0)  # [N,C]

# ===== 新增：从 label_path 推断上下文（number / nonneg or allowneg 等）=====
import re
from pathlib import Path

def parse_ctx_from_label_path(label_path: str) -> dict:
    """
    约定路径形如：
    .../onehot_hier/20250929_141504/breast_rn50_9_<NUM>/<GROUP>/group_reports_all.json
    或 LE 的 csv 目录/文件。

    额外：自动推断 method（'CR' 或 'LE'）
      - 路径片段中出现 'hier'  => CR
      - 路径片段中出现 'LE'    => LE
      - 兜底：文件后缀 .json => CR；文件名含 descriptions.csv => LE
    """
    p = Path(label_path).resolve()

    # ====== 原有提取 ======
    group = p.parent.name                         # nonneg 或 allowneg
    model_dir = p.parent.parent.name              # breast_rn50_9_<NUM>
    m = re.search(r".*_(\d+)$", model_dir)
    num = int(m.group(1)) if m else -1
    batch_root = p.parents[2].name if len(p.parents) >= 3 else ""  # 20250929_141504（批次目录名）

    # ====== 新增：method 判定 ======
    parts_lower = [seg.lower() for seg in p.parts]
    name_lower = p.name.lower()

    method = None
    # 优先规则：只要任一片段包含 'hier'，视为 CR（CRysTal 的 onehot_hier/…）
    if any('hier' in seg for seg in parts_lower):
        method = 'CR'
    # 其次检查 'LE'：片段等于 'le' 或以 'le_' 开头、或父级目录明显是 LE 路径
    elif any(seg == 'le' or seg.startswith('le_') for seg in parts_lower):
        method = 'LE'
    # 兜底：文件名/后缀判断
    elif p.suffix.lower() == '.json':
        method = 'CR'
    elif name_lower == 'descriptions.csv' or name_lower.endswith('descriptions.csv'):
        method = 'LE'

    return {
        "group": group,            # 'nonneg' / 'allowneg'（若能从 CR 路径解析到）
        "model_dir": model_dir,    # 例如 'breast_rn50_9_7'
        "num": num,                # 末尾数字，解析失败为 -1
        "batch_root": batch_root,  # 例如 '20250929_141504'
        "method": method,          # 'CR' / 'LE' / None（无法判断时）
    }


# =========================
# 2) 统一读取标注（LE CSV / CRysTal JSON）——不截断、不归一化
# =========================
def extract_posterior_description(
    description_file: str,
    top_n: int = 4,
    source: str = "auto",              # "auto" | "csv" | "json"
    csv_use_abs: bool = False,         # CSV 的 posterior 是否取 abs(weight/similarity)
    json_rule: str = "prod",           # "prod" (alpha*w) | "absprod" (|alpha*w|)
    renorm: str = "per_neuron_l1",     # "none" | "per_neuron_l1"
    renorm_abs: bool = True,           # L1 归一化用 |posterior|
    csv_layer: str = None,             # ★ 新增：长表 CSV 时可按 layer 过滤
) -> pd.DataFrame:
    p = Path(description_file)
    ext = p.suffix.lower()

    if source == "auto":
        if ext == ".csv":
            source = "csv"
        elif ext == ".json":
            source = "json"
        else:
            if p.is_dir():
                csv_path = _find_descriptions_csv(p)
                return _extract_from_csv(csv_path, top_n=top_n, use_abs=csv_use_abs,
                                         renorm=renorm, renorm_abs=renorm_abs,
                                         csv_layer=csv_layer)
            raise ValueError(f"无法自动识别格式: {description_file}")

    if source == "csv":
        if p.is_dir():
            p = _find_descriptions_csv(p)
        return _extract_from_csv(p, top_n=top_n, use_abs=csv_use_abs,
                                 renorm=renorm, renorm_abs=renorm_abs,
                                 csv_layer=csv_layer)

    if source == "json":
        if not p.is_file() or p.suffix.lower() != ".json":
            raise ValueError(f"JSON 路径无效: {description_file}")
        return _extract_from_crystal_json(p, top_n=top_n, rule=json_rule,
                                          renorm=renorm, renorm_abs=renorm_abs)

    raise ValueError(f"未知 source={source}")

def _find_descriptions_csv(base_path: Path) -> Path:
    matched = list(base_path.glob("**/descriptions.csv"))
    if not matched:
        raise FileNotFoundError(f"未在目录 {base_path} 及其子目录中找到 descriptions.csv")
    return matched[0]


def _csv_layer_name_aliases(csv_layer: str):
    """
    CLIP-dissect 等工具写出的长表 layer 常为 features[51]、efficientnet.features[8]，
    而 CRysTal 侧 --target-layer 常用 features.51、efficientnet.features.8（与缓存一致）。
    在按 layer 过滤时同时接受两种写法，避免过滤结果为空。
    """
    s = str(csv_layer).strip()
    alts = {s}
    m = re.search(r"\.(\d+)$", s)
    if m:
        alts.add(s[: m.start()] + "[" + m.group(1) + "]")
    return alts


def _extract_from_csv(
    csv_path: Path,
    top_n: int = 4,
    use_abs: bool = False,
    renorm: str = "per_neuron_l1",
    renorm_abs: bool = True,
    csv_layer: str = None,                 # ★ 新增
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # ---------- 自动识别“长表”格式（layer, unit, description, similarity） ----------
    long_cols = {"unit", "description", "similarity"}
    if long_cols.issubset(set(df.columns)):
        df_long = df.copy()

        # 可选：按 layer 过滤（兼容 features.51 与 features[51] 等写法）
        if csv_layer is not None and "layer" in df_long.columns:
            layer_vals = df_long["layer"].astype(str)
            allowed = _csv_layer_name_aliases(csv_layer)
            df_long = df_long[layer_vals.isin(allowed)]

        # 选列、改名、清洗类型
        out = (
            df_long[["unit", "description", "similarity"]]
            .rename(columns={"similarity": "posterior"})
            .dropna(subset=["unit", "description", "posterior"])
        )
        out["unit"] = out["unit"].astype(int)
        out["description"] = out["description"].astype(str)
        out["posterior"] = out["posterior"].astype(float)

        if use_abs:
            out["posterior"] = out["posterior"].abs()

        # 合并 (unit, description)
        out = out.groupby(["unit", "description"], as_index=False)["posterior"].sum()

        # 每 neuron Top-N（按 |posterior|）
        if top_n is not None:
            out["_abs"] = out["posterior"].abs()
            out = (out.sort_values(["unit", "_abs"], ascending=[True, False])
                      .groupby("unit", as_index=False).head(top_n)
                      .drop(columns=["_abs"]))

        # 归一化
        if renorm == "per_neuron_l1":
            if renorm_abs:
                sign = np.sign(out["posterior"].values)
                pos = out["posterior"].abs().values
                sums = out.groupby("unit")["posterior"].transform(lambda x: x.abs().sum()).values
                sums = np.where(sums == 0.0, 1.0, sums)
                out["posterior"] = (pos / sums) * sign
            else:
                pos = np.clip(out["posterior"].values, a_min=0.0, a_max=None)
                sums = out.groupby("unit")["posterior"].transform(lambda x: np.clip(x, 0, None).sum()).values
                sums = np.where(sums == 0.0, 1.0, sums)
                out["posterior"] = pos / sums

        return out

    # ---------- 回退：原“宽表”格式（concept{i}/weight{i}） ----------
    k = 0
    while f"weight{k}" in df.columns and f"concept{k}" in df.columns:
        k += 1
    use_k = k if (top_n is None) else min(k, top_n)

    rows = []
    for _, r in df.iterrows():
        u = int(r["unit"])
        for i in range(use_k):
            w = r.get(f"weight{i}", 0.0)
            c = r.get(f"concept{i}", "")
            if pd.isna(c) or str(c).strip() == "" or pd.isna(w):
                continue
            w = float(w)
            s = abs(w) if use_abs else w
            rows.append((u, str(c), s))

    out = pd.DataFrame(rows, columns=["unit", "description", "posterior"])
    if out.empty:
        return out

    out = out.groupby(["unit", "description"], as_index=False)["posterior"].sum()

    if top_n is not None:
        out["_abs"] = out["posterior"].abs()
        out = (out.sort_values(["unit", "_abs"], ascending=[True, False])
                  .groupby("unit", as_index=False).head(top_n)
                  .drop(columns=["_abs"]))

    if renorm == "per_neuron_l1":
        if renorm_abs:
            sign = np.sign(out["posterior"].values)
            pos = out["posterior"].abs().values
            sums = out.groupby("unit")["posterior"].transform(lambda x: x.abs().sum()).values
            sums = np.where(sums == 0.0, 1.0, sums)
            out["posterior"] = (pos / sums) * sign
        else:
            pos = np.clip(out["posterior"].values, a_min=0.0, a_max=None)
            sums = out.groupby("unit")["posterior"].transform(lambda x: np.clip(x, 0, None).sum()).values
            sums = np.where(sums == 0.0, 1.0, sums)
            out["posterior"] = pos / sums

    return out


# def _extract_from_crystal_json(json_path: Path, rule: str) -> pd.DataFrame:
#     """
#     CRysTal 的分级 JSON：
#     - posterior = alpha[group] * w_in_group（或绝对值）
#     - 全部保留；(unit, description) 汇总相加
#     """
#     data = json.loads(Path(json_path).read_text(encoding="utf-8"))
#     rows: List[Tuple[int, str, float]] = []
#     for item in data:
#         u = int(item["neuron"])
#         alpha = item.get("group_alpha", {}) or {}
#         per_group_top = item.get("per_group_top", {}) or {}
#         for g, items in per_group_top.items():
#             a = float(alpha.get(g, 0.0))
#             for it in items:
#                 desc = str(it["concept"])
#                 w = float(it["w_in_group"])
#                 s = a * w if rule == "prod" else abs(a * w)
#                 rows.append((u, desc, s))

#     out = pd.DataFrame(rows, columns=["unit", "description", "posterior"])
#     if out.empty:
#         return out
#     out = out.groupby(["unit", "description"], as_index=False)["posterior"].sum()
#     return out
def _extract_from_crystal_json(
    json_path: Path,
    top_n: int = None,          # 允许与 CSV 分支同参：Top-N 截断；None 表示不截断
    rule: str = "prod",                # "prod" (alpha*w) | "absprod" (|alpha*w|)
    renorm: str = "none",              # "none" | "per_neuron_l1"
    renorm_abs: bool = True            # L1 归一化是否用绝对值
) -> pd.DataFrame:
    """
    CRysTal 的分级 JSON：
    - posterior = alpha[group] * w_in_group（或绝对值）
    - (unit, description) 汇总相加
    - 可选 per-neuron Top-N 与 L1 归一化，接口与 CSV 分支保持一致
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))

    rows: List[Tuple[int, str, float]] = []
    for item in data:
        u = int(item["neuron"])
        alpha = item.get("group_alpha", {}) or {}
        per_group_top = item.get("per_group_top", {}) or {}
        for g, items in per_group_top.items():
            a = float(alpha.get(g, 0.0))
            for it in items:
                desc = str(it["concept"])
                w = float(it["w_in_group"])
                s = a * w if rule == "prod" else abs(a * w)
                rows.append((u, desc, s))

    out = pd.DataFrame(rows, columns=["unit", "description", "posterior"])
    if out.empty:
        return out

    # 合并相同 (unit, description)
    out = out.groupby(["unit", "description"], as_index=False)["posterior"].sum()

    # 可选：每个 neuron 取 |posterior| Top-N
    if top_n is not None:
        out["_abs"] = out["posterior"].abs()
        out = (
            out.sort_values(["unit", "_abs"], ascending=[True, False])
               .groupby("unit", as_index=False)
               .head(top_n)
               .drop(columns=["_abs"])
        )

    # 可选：每个 neuron 上 L1 归一化
    if renorm == "per_neuron_l1":
        if renorm_abs:
            sign = np.sign(out["posterior"].values)
            pos = out["posterior"].abs().values
            sums = out.groupby("unit")["posterior"].transform(lambda x: x.abs().sum()).values
            sums = np.where(sums == 0.0, 1.0, sums)
            out["posterior"] = (pos / sums) * sign
        else:
            pos = np.clip(out["posterior"].values, a_min=0.0, a_max=None)
            sums = out.groupby("unit")["posterior"].transform(lambda x: np.clip(x, 0, None).sum()).values
            sums = np.where(sums == 0.0, 1.0, sums)
            out["posterior"] = pos / sums

    return out

import torch
from torch.utils.data import DataLoader
import numpy as np

@torch.no_grad()
def get_predicted_targets(dataset, model, preprocess_fn=None, device="cuda", batch_size=128,
                          multilabel=False, threshold=0.5, topk=None):
    """
    返回一个长度等于 len(dataset) 的数组：
    - 单标签：dtype=int，每个元素是 argmax 类别
    - 多标签：dtype=object，每个元素是一个类别列表（阈值或 topk 选出）
    """
    model = model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    preds = []

    for x, _ in loader:
        x = x.to(device)
        if callable(preprocess_fn):
            x = preprocess_fn(x)

        logits = model(x)

        if multilabel:
            probs = logits.sigmoid().cpu().numpy()
            if topk is not None and topk > 0:
                top_idx = torch.topk(logits, k=topk, dim=1).indices.cpu().numpy()
                batch_list = [row.tolist() for row in top_idx]
            else:
                batch_list = [np.where(p >= threshold)[0].tolist() or [int(p.argmax())] for p in probs]
            preds.extend(batch_list)
        else:
            arg = logits.argmax(dim=1).cpu().numpy().tolist()
            preds.extend(arg)
    if multilabel:
        return np.array(preds, dtype=object)
    return np.array(preds, dtype=int)

from torch.utils.data import Dataset

class ReplaceTargetsDataset(Dataset):
    def __init__(self, base_dataset, new_targets):
        assert len(base_dataset) == len(new_targets)
        self.base = base_dataset
        self.new_targets = new_targets

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, _ = self.base[idx]          # 原图 & 原标签（丢弃原标签）
        t = self.new_targets[idx]
        # 单标签：int；多标签：list[int]；你的 FeatureVisualization 会用 multitarget_to_single 展开
        return x, t

# =========================
# 3) 主流程：载入模型/数据 -> 计算激活 -> 概念加权聚合 -> 保存
# =========================
def main(args):
    # 设备
    # if args.device == 'cuda':
    #     torch.cuda.set_device(args.device_id)
    device = args.device

    # 模型与归因
    model, transform, norm = data_utils.get_target_model(args.target_model, args.device)
    model.to(device)
    print("[Model]")
    print(args.target_model)

    if "chexnet" in args.target_model:
        composite = EpsilonPlusFlat()
    else:
        canonizers = [SequentialMergeBatchNorm()]
        composite = EpsilonPlusFlat(canonizers)

    layer_names = [args.target_layer]
    layer_map = {name: ChannelConcept() for name in layer_names}
    attribution = CondAttribution(model)

    # 数据
    dataset = data_utils.get_data(args.dataset_name, preprocess=transform)
    sample_size = args.sample_size or len(dataset)

    pred_targets = get_predicted_targets(
        dataset, attribution.model, preprocess_fn=norm,  # 或你的 transform+norm 组合函数
        device=device,batch_size=128, multilabel=False  # 多标签就设 multilabel=True + threshold/topk
        )

    # 2) 构造替换标签的数据集
    pred_dataset = ReplaceTargetsDataset(dataset, pred_targets)

    # fv = CustomFeatureVisualization(
    #     attribution, pred_dataset, layer_map,preprocess_fn=norm,
    #       path=f"relevance_infos/{args.target_model}_{args.dataset_name}", cache=None,
    #     sample_size=sample_size, use_predicted_targets=False  # 这里关掉内部开关，因为我们已经在外面换了targets
    # )
    # 生成/加载激活（或相关性）数据
    # 按你的工程，这里会生成缓存；需要的话可调整 batch_size / topk
    # _ = fv.run(composite, 0, len(dataset), 32, 100)

    # if args.mode == "activation":
    #     act = fv.ActMax.load_processed_data(args.target_layer)
    # else:
    #     act = fv.RelMax.load_processed_data(args.target_layer)

    # # 放到 device
    # act['relevance'] = act['relevance'].to(device)
    # act['receptive_field'] = act['receptive_field'].to(device)
    # act['data'] = act['data'].to(device)

    # # 按你原逻辑排序并还原索引
    # sorted_indices = torch.argsort(act['data'], dim=0)
    # restored = {
    #     'relevance': torch.gather(act['relevance'], 0, sorted_indices),       # [samples, n_units]
    #     'receptive_field': torch.gather(act['receptive_field'], 0, sorted_indices),
    #     'data': torch.arange(act['data'].shape[0], device=device).unsqueeze(1).expand(-1, act['data'].shape[1])
    # }
    # activations = restored['relevance']  # 命名为 activations，便于理解
    # ===== NEW: activation_cam / gradient / gradact 用 AAG 提取 =====
    if args.mode in ("activation_cam", "gradient", "gradact"):
        target_layer_module = resolve_module(model, args.target_layer)

        # 是否需要 ViT reshape：如果你是 ViT/Transformer，args.target_layer 对应输出通常是 [B,1+HW,C]
        # CNN/ResNet 不需要
        reshape_transform = None
        if "vit" in args.target_model.lower():
            reshape_transform = make_vit_reshape_transform(args.vit_h, args.vit_w)

        signal_mat = compute_signal_matrix_aag(
            model=model,
            dataset=pred_dataset,          # 你已经用 pred_dataset 替换了 targets，这里保持一致
            target_layer_module=target_layer_module,
            preprocess_fn=norm,
            device=device,
            batch_size=args.batch_size,
            pool_mode=args.pool_mode,
            mode=args.mode,
            abs_grad=args.abs_grad,
            abs_gradact=args.abs_gradact,
            reshape_transform=reshape_transform,
        )

        activations = signal_mat.to(device)   # [N,C]
    else:
        # ===== 原逻辑保持不动 =====
        # 每个 label-save-dir 独占 relevance 缓存，避免多 seed/GPU 并行写同一目录导致 npy 缺失
        _ri_tag = hashlib.md5(
            os.path.abspath(os.path.expanduser(args.label_save_dir)).encode()
        ).hexdigest()[:12]
        _ri_path = f"relevance_infos/{args.target_model}_{args.dataset_name}_{_ri_tag}"
        fv = CustomFeatureVisualization(
            attribution, pred_dataset, layer_map, preprocess_fn=norm,
            path=_ri_path, cache=None,
            sample_size=sample_size, use_predicted_targets=False
        )
        _ = fv.run(composite, 0, len(dataset), 32, 100)

        if args.mode == "activation":
            act = fv.ActMax.load_processed_data(args.target_layer)
        else:
            act = fv.RelMax.load_processed_data(args.target_layer)

        act['relevance'] = act['relevance'].to(device)
        act['receptive_field'] = act['receptive_field'].to(device)
        act['data'] = act['data'].to(device)
        print(act['relevance'].shape)
        print(act['receptive_field'].shape)
        print(act['data'].shape)
        sorted_indices = torch.argsort(act['data'], dim=0)
        restored = {
            'relevance': torch.gather(act['relevance'], 0, sorted_indices),
            'receptive_field': torch.gather(act['receptive_field'], 0, sorted_indices),
            'data': torch.arange(act['data'].shape[0], device=device).unsqueeze(1).expand(-1, act['data'].shape[1])
        }
        activations = restored['relevance']
    # 读取标注（不截断、不归一化）
    posterior_df = extract_posterior_description(
        args.label_path,
        source="auto",
        csv_use_abs=args.csv_use_abs,
        json_rule=args.json_rule,
        top_n=None,                 # 你的这个脚本是“不截断”风格；保持不截断
        renorm="none",              # 你的这个脚本是“不归一化”；保持不归一化
        csv_layer=args.target_layer # ★ 若 CSV 是长表，就只取该层
    )
    if posterior_df.empty:
        raise RuntimeError("标注读取为空，请检查 --label-path 与文件内容。")

    # === 概念聚合：每个概念对所有神经元权重（posterior）加权求和样本响应 ===
    unique_desc = posterior_df["description"].unique()
    num_samples = activations.shape[0]
    result_df = pd.DataFrame(0.0, index=range(num_samples), columns=unique_desc)

    # 构建概念->[(unit, posterior)] 映射
    concept_to_u_w = {
        desc: posterior_df.loc[posterior_df["description"] == desc, ["unit", "posterior"]].values.tolist()
        for desc in unique_desc
    }

    # 逐概念求加权和
    for desc, uw_list in concept_to_u_w.items():
        if len(uw_list) == 0:
            continue
        unit_indices = [int(u) for u, _ in uw_list]
        weights = torch.tensor([float(w) for _, w in uw_list], dtype=torch.float32, device=device)  # [n_units_for_desc]
        # gather activations: [samples, len(unit_indices)]
        act_sub = activations[:, unit_indices]
        # weighted sum -> [samples]
        score = torch.matmul(act_sub, weights)
        result_df[desc] = score.detach().cpu().numpy()

    # 附加图像名列（若 dataset 有 imgs）
    try:
        image_names = [os.path.basename(p) for p, _ in dataset.imgs]
    except Exception:
        image_names = [f"img_{i:06d}.png" for i in range(num_samples)]
    result_df.insert(0, "image", image_names)

    # 保存
        # ---------- 保存 ----------
    ctx = parse_ctx_from_label_path(args.label_path)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # 目录结构：profile_results/<batch>/<target_model>/<dataset>/<group>/<mode>_<json_rule>/idx_<num>/
    # save_dir = os.path.join(
    #     args.label_save_dir,
    #     args.target_model+"_"+args.dataset_name,
    #     ctx["method"],
    #     ctx["group"],
    #     f"{args.mode}_{args.json_rule}",
    #     f"idx_{ctx['num']:02d}",
    #     timestamp
    # )
    # ---------- 保存目录 ----------
    ctx = parse_ctx_from_label_path(args.label_path)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.out_dir is not None:
        # 用户指定输出目录：不再自动嵌套 timestamp
        save_dir = args.out_dir
    else:
        # 保持你原来的自动目录结构
        save_dir = os.path.join(
            args.label_save_dir,
            args.target_model + "_" + args.dataset_name,
            ctx["method"],
            ctx["group"],
            f"{args.mode}_{args.json_rule}",
            f"idx_{ctx['num']:02d}",
            timestamp
        )

    os.makedirs(save_dir, exist_ok=True)

    # 文件名包含关键信息，便于单独检索
    # out_csv = os.path.join(
    #     save_dir,
    #     f"profile_{args.target_model}_{args.dataset_name}_"
    #     f"{ctx['group']}_idx{ctx['num']:02d}_{args.mode}_{args.json_rule}.csv"
    # )
    if args.out_dir is not None:
        out_csv = os.path.join(save_dir, "profile.csv")
    else:
        out_csv = os.path.join(
            save_dir,
            f"profile_{args.target_model}_{args.dataset_name}_"
            f"{ctx['group']}_idx{ctx['num']:02d}_{args.mode}_{args.json_rule}.csv"
        )
    result_df.to_csv(out_csv, index=False)

    # 额外保存：概念统计，方便快速检查
    concept_counts = (
        posterior_df.groupby("description")["unit"]
        .nunique()
        .rename("n_units")
        .reset_index()
        .sort_values("n_units", ascending=False)
    )
    concept_counts.to_csv(os.path.join(save_dir, "concept_unit_counts.csv"), index=False)

    # 保存参数与上下文
    args_payload = vars(args).copy()
    args_payload.update({
        "_context": ctx,
        "_meta": {
            "n_samples": int(num_samples),
            "n_concepts": int(len(result_df.columns) - 1),
            "save_time": timestamp,
            "git_info": get_git_revision(),
        }
    })
    with open(os.path.join(save_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(args_payload, f, indent=2, ensure_ascii=False)

    # 人类可读的 README（运行摘要）
    with open(os.path.join(save_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(
            f"Batch:        {ctx['batch_root']}\n"
            f"TargetModel:  {args.target_model}\n"
            f"Dataset:      {args.dataset_name}\n"
            f"Layer:        {args.target_layer}\n"
            f"Group:        {ctx['group']}\n"
            f"Index(NUM):   {ctx['num']}\n"
            f"Mode/Rule:    {args.mode} / {args.json_rule}\n"
            f"Label Path:   {args.label_path}\n"
            f"Samples:      {num_samples}\n"
            f"Concepts:     {len(result_df.columns) - 1}\n"
            f"Saved CSV:    {os.path.basename(out_csv)}\n"
            f"Time:         {timestamp}\n"
        )

    print("✅ Saved concept profiles to:", out_csv)
    print("   Context ->", ctx)

    # timestamp = datetime.datetime.now().strftime("%y_%m_%d_%H_%M")
    # save_dir = os.path.join(args.label_save_dir, f"{args.target_model}_{args.dataset_name}_{args.mode}_{timestamp}")
    # os.makedirs(save_dir, exist_ok=True)
    # out_csv = os.path.join(save_dir, "profile.csv")
    # result_df.to_csv(out_csv, index=False)

    # with open(os.path.join(save_dir, "args.json"), "w", encoding="utf-8") as f:
    #     json.dump(vars(args), f, indent=2, ensure_ascii=False)

    # print(f"✅ Saved concept profiles to: {out_csv}")
    # print(f"   #samples={num_samples}, #concepts={len(unique_desc)}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
