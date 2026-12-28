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
import warnings
import datetime
import importlib
from lrp import layer_signals
import subprocess
from pathlib import Path
from typing import Optional, List, Tuple
import numpy as np
import pandas as pd
import torch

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
    parser.add_argument(
        '--mode',
        type=str,
        default="relevance",
        help="Case-level neuron signal (default: relevance for the predicted class).",
        choices=["activation", "relevance", "activation_cam", "gradient", "gradact"]
    )
    parser.add_argument('--sample-size', type=int, default=None)
    parser.add_argument('--provider', help="Python module:factory returning model, dataset, preprocess")
    parser.add_argument('--save-signals', action='store_true', help="Save extracted layer signals in input order.")

    # 标注路径与选项
    parser.add_argument('--label-path', type=str,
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
    args = parser.parse_args()
    if not args.label_path and not (args.save_signals and args.out_dir):
        parser.error("Supply --label-path or use --save-signals with --out_dir for extraction alone.")
    return args

def resolve_module(model: torch.nn.Module, layer_str: str) -> torch.nn.Module:
    """
    支持:
      - 'fc'
      - 'layer4'
      - 'resnet.layer4'
      - 带整数索引的路径，例如 'model.resnet.layer4[-1]'
    """
    s = layer_str.strip()

    # 3) 通用点号访问及整数索引，不执行用户输入。
    obj = model
    path = s[6:] if s.startswith("model.") and not hasattr(model, "model") else s
    token_re = re.compile(r"^([A-Za-z_]\w*)((?:\[-?\d+\])*)$")
    for part in path.split("."):
        if part.isdecimal():
            obj = obj[int(part)]
            continue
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
    from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients
    from torch.utils.data import DataLoader

    model = model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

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
            if logits.ndim == 1 or logits.shape[1] == 1:
                y = logits.abs().sum()
            else:
                y = logits.max(dim=1).values.sum()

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
    top_n: Optional[int] = None,
    source: str = "auto",              # "auto" | "csv" | "json"
    csv_use_abs: bool = False,         # CSV 的 posterior 是否取 abs(weight/similarity)
    json_rule: str = "prod",           # "prod" (alpha*w) | "absprod" (|alpha*w|)
    renorm: str = "none",     # "none" | "per_neuron_l1"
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
    top_n: Optional[int] = None,
    use_abs: bool = False,
    renorm: str = "none",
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
    legacy = False
    seen_units = set()
    for item in data:
        u = int(item["neuron"])
        if u < 0 or u in seen_units or isinstance(item["neuron"], float) and u != item["neuron"]:
            raise ValueError(f"Invalid or repeated neuron ID {item['neuron']}")
        seen_units.add(u)
        if "concept_vector" in item or "concept_names" in item:
            names, weights = item.get("concept_names"), item.get("concept_vector")
            if not isinstance(names, list) or not isinstance(weights, list) or len(names) != len(weights):
                raise ValueError(f"Invalid full concept vector for neuron {u}")
            if (not names or not all(isinstance(name, str) and name.strip() for name in names)
                    or len(names) != len(set(names)) or not np.isfinite(np.asarray(weights, float)).all()):
                raise ValueError(f"Invalid full concept vector for neuron {u}")
            # Already fused. Do not apply alpha again or add the display summary.
            for name, weight in zip(names, weights):
                w = float(weight)
                rows.append((u, str(name), abs(w) if rule == "absprod" else w))
            continue

        legacy = True
        alpha = item.get("group_alpha", {}) or {}
        for g, items in (item.get("per_group_top") or {}).items():
            a = float(alpha.get(g, 0.0))
            for it in items:
                w = a * float(it["w_in_group"])
                rows.append((u, str(it["concept"]), abs(w) if rule == "absprod" else w))

    if legacy:
        warnings.warn(
            "Legacy CRysTal JSON contains only per_group_top for some neurons. "
            "Omitted weights cannot be recovered. Regenerate the mapping for full profiles.",
            UserWarning, stacklevel=2,
        )

    out = pd.DataFrame(rows, columns=["unit", "description", "posterior"])
    if out.empty:
        return out

    # 合并相同 (unit, description)
    out = out.groupby(["unit", "description"], as_index=False, sort=False)["posterior"].sum()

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

def collect_layer_signals(model, dataset, layer, *, device="cpu", batch_size=32,
                          preprocess=None, mode="relevance", composite=None):
    """Preserve loader order. Dataset targets never select the explained output."""
    from torch.utils.data import DataLoader
    model = model.to(device).eval()
    values, predictions = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
        inputs = inputs.to(device)
        if preprocess is not None:
            inputs = preprocess(inputs)
        pred, signal = layer_signals(model, layer, inputs, mode=mode, composite=composite)
        predictions.append(pred.cpu())
        values.append(signal.cpu())
    if not values:
        raise ValueError("The dataset is empty.")
    return torch.cat(predictions), torch.cat(values)


def aggregate_concept_scores(signals, posterior_df):
    """Sum signed neuron signals times their concept weights, in mapping order."""
    if (signals.ndim != 2 or not signals.is_floating_point() or not torch.isfinite(signals).all()
            or posterior_df.empty or not np.isfinite(posterior_df.posterior).all()):
        raise ValueError("Expected finite floating point signals and concept weights.")
    units = posterior_df.unit.to_numpy()
    if not np.all((units >= 0) & (units < signals.shape[1]) & (units == np.floor(units))):
        raise ValueError("Mapping contains invalid neuron indices for this layer.")
    scores = {}
    for concept, block in posterior_df.groupby("description", sort=False):
        units = block["unit"].astype(int).tolist()
        weights = torch.as_tensor(block["posterior"].to_numpy(), device=signals.device,
                                  dtype=signals.dtype)
        scores[concept] = (signals[:, units] @ weights).detach().cpu().numpy()
    return pd.DataFrame(scores, index=range(signals.shape[0]))


def main(args):
    from torch.utils.data import Subset
    if args.provider:
        module, sep, name = args.provider.partition(":")
        if not sep:
            raise ValueError("Expected --provider module:factory")
        model, dataset, norm = getattr(importlib.import_module(module), name)()
    else:
        import data_utils
        model, transform, norm = data_utils.get_target_model(args.target_model, args.device)
        dataset = data_utils.get_data(args.dataset_name, preprocess=transform)
    layer = resolve_module(model, args.target_layer)
    count = len(dataset) if args.sample_size is None else args.sample_size
    if not 0 < count <= len(dataset):
        raise ValueError("--sample-size must be positive and within the dataset.")
    if hasattr(dataset, "case_ids"):
        image_names = list(dataset.case_ids)[:count]
    elif hasattr(dataset, "imgs"):
        image_names = [os.path.basename(p) for p, _ in dataset.imgs[:count]]
    else:
        image_names = [f"img_{i:06d}" for i in range(count)]
    if len(image_names) != count or not pd.Index(image_names).is_unique or pd.Index(image_names).hasnans:
        raise ValueError("Provide one unique dataset.case_ids entry per image.")
    dataset = Subset(dataset, range(count))
    pred = None
    if args.mode in ("activation", "relevance"):
        pred, activations = collect_layer_signals(
            model, dataset, layer, device=args.device, batch_size=args.batch_size,
            preprocess=norm, mode=args.mode)
    else:
        transform = (make_vit_reshape_transform(args.vit_h, args.vit_w)
                     if "vit" in args.target_model.lower() else None)
        activations = compute_signal_matrix_aag(
            model, dataset, layer, norm, args.device, args.batch_size, args.pool_mode,
            args.mode, args.abs_grad, args.abs_gradact, transform)

    if not args.label_path:
        folder = Path(args.out_dir)
        folder.mkdir(exist_ok=True, parents=True)
        np.save(folder / f"{args.mode}.npy", activations.cpu().numpy(), allow_pickle=False)
        manifest = pd.DataFrame({"case_id": image_names})
        if pred is not None:
            manifest["y_pred"] = pred.numpy()
        manifest.to_csv(folder / "cases.csv", index=False)
        (folder / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")
        return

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

    num_samples = activations.shape[0]
    result_df = aggregate_concept_scores(activations, posterior_df)

    result_df.insert(0, "image", image_names)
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

    if pred is not None:
        pd.DataFrame({"case_id": image_names, "y_pred": pred.numpy()}).to_csv(
            Path(save_dir) / "predictions.csv", index=False)
    if args.save_signals:
        np.save(Path(save_dir) / f"{args.mode}.npy", activations.cpu().numpy(), allow_pickle=False)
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


if __name__ == "__main__":
    main(parse_args())
