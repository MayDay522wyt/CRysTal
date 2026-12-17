import argparse, os, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

import data_utils
import linear_explanation as LE   # 只用 get_onehot_labels / get_target_acts / greedy_search
import hier_utils as HU
import utils
import time

try:
    import data_utils_brecahad  # noqa: F401
    import linear_explanation_brecahad  # noqa: F401
except Exception as _brecahad_hook_error:
    print(f"[warn] BreCaHAD hooks not loaded: {_brecahad_hook_error}")


# ======================
# W&B (optional)
# ======================
try:
    import wandb
    _WANDB_AVAILABLE = True
except Exception:
    wandb = None
    _WANDB_AVAILABLE = False

# ======================
# 1) Args（极简）
# ======================
def parse_arguments():
    repo_root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser("Group-only + Group→Greedy explanations (minimal)")
    p.add_argument('--mode', type=str, default='label', choices=['label','siglip'])
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dataset_name', '--dataset-name', dest='dataset_name', type=str, default='breast_9_all')
    p.add_argument('--batch_size', '--batch-size', dest='batch_size', type=int, default=128)
    p.add_argument('--device_id', '--device-id', dest='device_id', type=int, default=None,
                   help='Accepted for CLI compatibility; CUDA_VISIBLE_DEVICES/device controls execution.')
    p.add_argument('--activations_dir', type=str, default='saved_activations')
    p.add_argument('--result_dir', '--save-dir', dest='result_dir', type=str, default='results/onehot/')
    p.add_argument('--clip_name', type=str, default='ViT-L-16-SigLIP-384')
    p.add_argument('--concept_set', type=str, default=None)

    p.add_argument('--target_name', '--target-model', dest='target_name', type=str, default='breast_vit_base_9')
    p.add_argument('--target_layer', '--target-layer', dest='target_layer', type=str, default='blocks[11].mlp.act')
    p.add_argument('--pool_mode', type=str, default='avg')
    p.add_argument('--start_neuron', type=int, default=0)
    p.add_argument('--end_neuron', type=int, default=None)

    p.add_argument('--group_mapping', type=str,
                   default=str(repo_root / "configs" / "concept2group" / "breast.json"))
    p.add_argument('--exclusive_pairs', type=str,
                   default=str(repo_root / "configs" / "exclusive_pairs" / "breast.json"))

    p.add_argument('--group_whiten', action='store_true',
                   help='仅在 Group→Greedy 的贪婪阶段可选白化（one-hot 会自动忽略）')

    # 组内拟合（L1）的超参
    p.add_argument('--l1', type=float, default=1e-3,
                   help='仅用于第一阶段组内权重的 L1 系数（默认 0.001）；第二阶段不加正则项')
    p.add_argument('--steps', type=int, default=400)

    # Group→Greedy 的预筛选
    p.add_argument('--run_both', action='store_true',
                   help='同时输出 GroupOnly 与 Group→Greedy 两套结果')
    p.add_argument('--preselect_topk', type=int, default=2,
                   help='每组保留的候选概念个数')
    p.add_argument('--preselect_threshold', type=float, default=0.0,
                   help='每组候选概念的最小权重阈值（nonneg：按 w；allow_negative：按 |w|）')
    p.add_argument('--save_every', type=int, default=100, help='每处理多少个 neuron 批量保存一次')

    # 贪婪的基本超参
    p.add_argument('--max_length', type=int, default=10)
    p.add_argument('--tolerance', type=float, default=0.02)

    # <<< 新增：是否允许负权重 >>>
    p.add_argument('--allow_negative', action='store_true',
                   help='允许第一阶段组内权重带符号，候选筛选按 |w| 排序；第二阶段融合系数始终非负')
    p.add_argument('--split_seed', '--seed', dest='split_seed', type=int, default=0, help='构造 train/val 划分的随机种子')
    p.add_argument('--split_name', type=str, default=None, help='自定义划分名（若为空则使用 seed）')
    p.add_argument('--global_seed', type=int, default=2025, help='torch/np/python 随机种子')
    # ======================
    # W&B args
    # ======================
    p.add_argument('--wandb', action='store_true', help='Enable Weights & Biases logging')
    p.add_argument('--wandb_project', type=str, default='CRysTal-hparam-sweep')
    p.add_argument('--wandb_entity', type=str, default=None)
    p.add_argument('--wandb_group', type=str, default=None, help='Group name for runs (e.g., sweep id)')
    p.add_argument('--wandb_name', type=str, default=None, help='Run name. If None, auto-generated.')
    p.add_argument('--wandb_tags', type=str, default='', help='Comma-separated tags')
    p.add_argument('--wandb_notes', type=str, default='')
    p.add_argument('--wandb_dir', type=str, default=None, help='Local dir for wandb files. Default: result_dir')
    p.add_argument('--wandb_offline', action='store_true', help='Run wandb in offline mode (no internet)')
    p.add_argument('--wandb_log_every', type=int, default=50, help='Log per-neuron stats every N neurons')
        # <<< 新增：1-stage ablation（关闭 meta stage） >>>
    p.add_argument('--disable_meta', action='store_true',
                   help='Ablation: turn off the meta (group-level) stage. Only group-wise fitting is used (1-stage w/ grouping).')
    return p.parse_args()

import random
def set_global_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ======================
# 2) 数据加载与分组
# ======================
def load_concepts_and_targets(args):
    if args.mode == "siglip":
        concept_set = args.concept_set or f'data/concept_sets/combined_concepts_{args.dataset_name.split("_")[0]}.txt'
        Z = LE.get_clip_feats(clip_name=args.clip_name, dataset_name=args.dataset_name,
                              concept_set=concept_set, save_dir=args.activations_dir,
                              batch_size=args.batch_size, device=args.device)
        with open(concept_set, 'r', encoding='utf-8') as f:
            concept_text = f.read().split('\n')
    else:
        Z, concept_text = LE.get_onehot_labels(args.dataset_name, args.device)

    A = LE.get_target_acts(target_name=args.target_name, dataset_name=args.dataset_name,
                           target_layer=args.target_layer, save_dir=args.activations_dir,
                           batch_size=args.batch_size, device=args.device,
                           start_neuron=args.start_neuron, end_neuron=args.end_neuron,
                           pool_mode=args.pool_mode)

    # concept_top5 = torch.mean(torch.topk(Z, dim=0, k=5)[0], dim=0)
    # active_mask = (concept_top5 >= 0.5) * (torch.std(Z, dim=0) >= 1e-5)
    if args.mode == "label":
        # 至少 10 个正样本 + 最小方差
        pos = (Z > 0.5).sum(dim=0)                                  # 每个概念的正样本数
        active_mask = (pos >= 10) & (torch.std(Z, dim=0) >= 1e-5)
    else:
        # SigLIP：保持原先的 top-5 均值 + 方差阈值
        concept_top5 = torch.mean(torch.topk(Z, dim=0, k=5)[0], dim=0)
        active_mask = (concept_top5 >= 0.5) & (torch.std(Z, dim=0) >= 1e-5)

    Z = Z[:, active_mask]
    concept_text = [c for i, c in enumerate(concept_text) if active_mask[i]]
    return Z, concept_text, A

def maybe_apply_exclusive_pairs(Z, concept_text, args):
    if not args.exclusive_pairs:
        return Z, concept_text
    with open(args.exclusive_pairs, 'r', encoding='utf-8') as f:
        pairs_by_group = json.load(f)
    Z_new, names_new, _ = HU.apply_pair_sum_diff_transform(
        Z, concept_text, pairs_by_group, name_to_idx=None,
        suffix_sum=".sum", suffix_diff=".diff"
    )
    return Z_new, names_new

def build_groups_after_transform(concept_text, group_mapping_path):
    if group_mapping_path:
        groups0, _ = HU.load_group_mapping_from_json(concept_text, group_mapping_path)
    else:
        groups0 = {"other": list(range(len(concept_text)))}
    groups = {g: set(cols) for g, cols in groups0.items()}
    for idx, name in enumerate(concept_text):
        if ":" in name:
            g = name.split(":", 1)[0]
            for gg in groups: groups[gg].discard(idx)
            groups.setdefault(g, set()).add(idx)
    return {g: sorted(list(cols)) for g, cols in groups.items()}

# ======================
# 3) 线性层（支持 nonneg / signed）
# ======================
class _Linear1D(torch.nn.Module):
    def __init__(self, in_features, nonneg=True):
        super().__init__()
        self.nonneg = nonneg
        self.raw_w = torch.nn.Parameter(torch.zeros(1, in_features))
        self.b = torch.nn.Parameter(torch.zeros(1))

    @property
    def w(self):
        # 非负：softplus；允许负权：原始参数
        return F.softplus(self.raw_w) if self.nonneg else self.raw_w

    def forward(self, x):
        return F.linear(x, self.w, self.b)

@torch.no_grad()
def _corr(a, b):
    a = a.squeeze().cpu().numpy(); b = b.squeeze().cpu().numpy()
    if np.std(a) < 1e-8 or np.std(b) < 1e-8: return 0.0
    return float(np.corrcoef(a, b)[0,1])

def _fit_linear_l1(Xtr, ytr, Xva, yva, device, lr=5e-2, l1=1e-3, steps=400, nonneg=True):
    model = _Linear1D(in_features=Xtr.shape[1], nonneg=nonneg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ytr = ytr.view(-1,1).to(device); yva = yva.view(-1,1).to(device)
    Xtr = Xtr.to(device); Xva = Xva.to(device)
    for _ in range(steps):
        pred = model(Xtr)
        # 正则：nonneg 用 w.sum() 与原逻辑一致；signed 用 |w|.sum()
        reg = model.w.sum() if nonneg else model.w.abs().sum()
        loss = F.mse_loss(pred, ytr) + l1 * reg
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pv = model(Xva)
        vc = _corr(pv, yva)
    return model, vc, pv.squeeze().cpu().numpy()

# ======================
# 4) 组内拟合 + 组级组合（复用给两条路线）
# ======================
def fit_groups_and_meta(n_id, Z, A, train_ids, val_ids, groups_full, device, l1=1e-3, steps=400, allow_negative=False, disable_meta=False):
    nonneg = not allow_negative
    y_tr = A[train_ids, n_id]
    y_va = A[val_ids,   n_id]
    group_names = list(groups_full.keys())

    pred_val_cols, Wg, Bg, val_corr_g = [], {}, {}, {}
    for g in group_names:
        cols = groups_full[g]
        if len(cols) == 0:
            pred_val_cols.append(np.zeros(len(val_ids), dtype=np.float32))
            Wg[g] = torch.zeros(0); Bg[g] = 0.0; val_corr_g[g] = 0.0
            continue
        Xtr_g = Z[train_ids][:, cols].float()
        Xva_g = Z[val_ids][:,  cols].float()
        model_g, vc_g, pv_g = _fit_linear_l1(
            Xtr_g, y_tr, Xva_g, y_va, device=device, l1=l1, steps=steps, nonneg=nonneg
        )
        pred_val_cols.append(pv_g)
        Wg[g] = model_g.w.squeeze(0).detach().cpu()
        Bg[g] = float(model_g.b.detach().cpu())
        val_corr_g[g] = vc_g

    if len(group_names) == 0:
        return group_names, Wg, Bg, pred_val_cols, np.zeros(0), 0.0, 0.0, val_corr_g

        # ===== 1-stage ablation: do NOT train meta stage =====
    if disable_meta:
        group_names = list(groups_full.keys())
        # alpha all ones: score(c) = w_g,c (preserve sign if allow_negative)
        alpha = np.ones(len(group_names), dtype=np.float32)
        b0 = 0.0

        # compute a meaningful val-corr for 1-stage:
        # yhat = sum_g (group predictor) on val split
        if len(pred_val_cols) > 0:
            yhat = np.sum(np.stack(pred_val_cols, axis=1), axis=1)  # [Nval]
            val_corr_meta = _corr(torch.tensor(yhat).view(-1,1), y_va.view(-1,1))
        else:
            val_corr_meta = 0.0

        return group_names, Wg, Bg, pred_val_cols, alpha, b0, float(val_corr_meta), val_corr_g

    P_val = torch.tensor(np.stack(pred_val_cols, axis=1), dtype=torch.float32, device=device)  # [Nva, G]
    yv    = y_va.view(-1,1).to(device)
    # Stage 2 fits the group predictions by MSE alone. Softplus constrains
    # the fusion coefficients, while the intercept remains unconstrained.
    meta = _Linear1D(in_features=P_val.shape[1], nonneg=True).to(device)
    opt = torch.optim.Adam(meta.parameters(), lr=5e-2)
    for _ in range(200):
        loss = F.mse_loss(meta(P_val), yv)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        val_corr_meta = _corr(meta(P_val), yv)
    alpha = meta.w.squeeze(0).detach().cpu().numpy()
    b0    = float(meta.b.detach().cpu())
    return group_names, Wg, Bg, pred_val_cols, alpha, b0, val_corr_meta, val_corr_g

# ======================
# 5) 两条解释路线
# ======================
def explain_group_only(n_id, neuron_global, Z, A, train_ids, val_ids, concept_text, groups_full, args):

    (group_names, Wg, Bg, pred_val_cols,
     alpha, b0, val_corr_meta, val_corr_g) = fit_groups_and_meta(
        n_id, Z, A, train_ids, val_ids, groups_full, args.device, args.l1, args.steps, allow_negative=args.allow_negative, disable_meta=args.disable_meta
    )
    # Keep every fitted column in design-matrix order before ranking for display.
    concept_vector = [0.0] * len(concept_text)
    concept_scores = []
    for gi, g in enumerate(group_names):
        wg = Wg[g].numpy()
        for j, col in enumerate(groups_full[g]):
            concept_vector[col] = float(alpha[gi]) * float(wg[j])
            # Preserve the original float32 ordering and values in the display CSV.
            concept_scores.append((col, float(alpha[gi] * wg[j])))

    # 选择前 K：按 |score| 排序，但保留符号
    K = args.max_length
    concept_scores.sort(key=lambda t: abs(t[1]), reverse=True)
    top_cols = [t[0] for t in concept_scores[:K]]
    top_ws   = [t[1] for t in concept_scores[:K]]
    while len(top_ws) < K:
        top_cols.append(None); top_ws.append(0.0)

    # Display summary only. Case profiles use the full signed vector above.
    TOPK_EACH = 5
    per_group_top = {}
    for gi, g in enumerate(group_names):
        cols = groups_full[g]
        if len(cols) == 0:
            continue
        w = Wg[g].numpy()
        order = np.argsort(-np.abs(w))
        items = []
        for j in order[:min(len(order), TOPK_EACH)]:
            items.append({
                "concept": concept_text[cols[j]],
                "w_in_group": float(w[j])  # 保留符号
            })
        per_group_top[g] = items

    report = {
        "neuron": int(neuron_global),
        "group_alpha": {g: float(alpha[i]) for i, g in enumerate(group_names)},
        "group_val_corr": {g: float(val_corr_g[g]) for g in group_names},
        "concept_names": list(concept_text),
        "concept_vector": concept_vector,
        "per_group_top": per_group_top
    }

    return {
        "concepts": top_cols,
        "weights":  np.array(top_ws, dtype=float),
        "bias":     b0,
        "val_corr": val_corr_meta,
        "report":   report,
        "internals": {"group_names": group_names, "Wg": Wg, "alpha": alpha, "Bg": Bg, "pred_val_cols": pred_val_cols}
    }

def explain_group_then_greedy(n_id, neuron_global, Z, A, train_ids, val_ids,
                              concept_text, groups_full, args, internals):
    # 1) 候选集合：每组 top-k + 阈值（allow_negative 时按 |w| 选择/阈值）
    group_names = internals["group_names"]; Wg = internals["Wg"]
    K = max(1, int(args.preselect_topk)); thr = float(args.preselect_threshold)

    cand_cols, cand_scores = [], []
    for g in group_names:
        cols = groups_full[g]
        if len(cols) == 0: continue
        w = Wg[g].numpy()
        if w.size == 0: continue
        metric = np.abs(w) if args.allow_negative else w
        # metric = w
        order = np.argsort(-metric)
        pick = []
        for idx in order:
            if len(pick) >= K: break
            if metric[idx] >= thr: pick.append(idx)
        for j in pick:
            cand_cols.append(cols[j]); cand_scores.append(metric[j])

    if len(cand_cols) == 0: return None

    # 按候选 metric（|w| 或 w）全局排序
    order_global = np.argsort(-np.array(cand_scores))
    top_concepts_row = torch.tensor([cand_cols[i] for i in order_global],
                                    dtype=torch.long, device=args.device)

    Z_tr = Z[train_ids].clone(); Z_va = Z[val_ids].clone()
    if args.mode != 'label' and args.group_whiten:
        Z_tr = HU.whiten_within_groups(Z_tr, groups_full)
        Z_va = HU.whiten_within_groups(Z_va, groups_full)

    y_tr = A[train_ids, n_id:n_id+1]; y_va = A[val_ids, n_id:n_id+1]

    # 说明：LE.greedy_search 内部是否支持负权，取决于你的实现；
    # 一般线性最小二乘/相关性提升可得到带符号的权重，这里不强加非负约束。
    concepts, best_weight, best_bias, best_corr = LE.greedy_search(
        Z_tr, Z_va, y_tr, y_va, top_concepts_row,
        device=args.device, max_length=args.max_length, tolerance=args.tolerance,
        # fit_mode='linear'
    )
    if best_weight is None or len(concepts) == 0: return None
    w_np = best_weight.detach().cpu().numpy().astype(float)
    return {"concepts": concepts, "weights": w_np,
            "bias": float(best_bias), "val_corr": float(best_corr),
            "report": {"neuron": int(neuron_global), "mode": "groups_then_greedy",
                       "preselect_topk": K, "threshold": thr, "num_candidates": len(cand_cols)}}

# ======================
# 6) 写行 + 打印公式 + 统计
# ======================
def _build_row(info, neuron_global, concept_text, args, layer):
    """
    返回：(row_dict, 非零长度, 公式字符串)
    不落盘，只构造一行，方便批量写入。
    """
    row = {"layer": layer, "unit": neuron_global,
           "val correlation": float(info.get("val_corr", 0.0)),
           "bias": float(info.get("bias", 0.0))}
    weights = list(info["weights"])
    concepts = info["concepts"]

    # 公式展示：按 |w| 从大到小排列（便于观察重要性），但保留符号写入
    order = np.argsort(np.abs(np.array(weights)))[::-1].tolist()

    terms = []
    nonzero_len = 0
    for i in range(args.max_length):
        if i < len(order) and order[i] < len(concepts) and concepts[order[i]] is not None:
            col = concepts[order[i]]
            w = float(weights[order[i]])
            if w != 0.0:
                nonzero_len += 1
            name = utils.render_feature_name(col, concept_text)
            row[f"weight{i}"] = w
            row[f"concept{i}"] = str(name)
            if w != 0.0:
                terms.append(f"{w:.2f}*{name}")
        else:
            row[f"weight{i}"] = 0.0
            row[f"concept{i}"] = ""
    formula_str = " + ".join(terms) + f" + {row['bias']:.2f}"
    return row, nonzero_len, formula_str

def _csv_columns(max_length):
    cols = ["layer", "unit", "val correlation", "bias"]
    for i in range(max_length):
        cols += [f"weight{i}", f"concept{i}"]
    return cols

def _ensure_row_columns(row, cols):
    # 补齐缺失列，保持列齐全
    for c in cols:
        if c not in row:
            if c.startswith("weight"):
                row[c] = 0.0
            elif c.startswith("concept"):
                row[c] = ""
            elif c == "val correlation":
                row[c] = 0.0
            elif c == "bias":
                row[c] = 0.0
            else:
                row[c] = row.get(c, "")
    return row

def _append_dataframe(csv_path, rows, cols):
    if len(rows) == 0:
        return
    rows = [_ensure_row_columns(r, cols) for r in rows]
    df = pd.DataFrame(rows)[cols]
    header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode='a', index=False, header=header)

def _flush_buffers(rows_groups, rows_greedy, reports_all, csv_groups, csv_greedy, json_path, args):
    cols = _csv_columns(args.max_length)
    _append_dataframe(csv_groups, rows_groups, cols)
    if args.run_both:
        _append_dataframe(csv_greedy, rows_greedy, cols)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(reports_all, f, ensure_ascii=False, indent=2)
# ======================
# W&B helpers
# ======================
def _make_wandb_run_name(args):
    if args.wandb_name:
        return args.wandb_name
    signed = "signed" if args.allow_negative else "nonneg"
    return (f"{args.dataset_name}|{args.target_name}|{args.target_layer}|"
            f"{signed}|l1={args.l1}|st={args.steps}|k={args.preselect_topk}|thr={args.preselect_threshold}|"
            f"L={args.max_length}|tol={args.tolerance}|seed={args.split_seed}")


def _wandb_init_if_needed(args):
    if not args.wandb:
        return None
    if not _WANDB_AVAILABLE:
        print("⚠️ --wandb is set but wandb is not installed. Run: pip install wandb")
        return None

    if args.wandb_offline:
        os.environ["WANDB_MODE"] = "offline"

    wandb_dir = args.wandb_dir or args.result_dir
    os.makedirs(wandb_dir, exist_ok=True)

    tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        name=_make_wandb_run_name(args),
        dir=wandb_dir,
        tags=tags,
        notes=args.wandb_notes,
        config={
            # core
            "mode": args.mode,
            "dataset_name": args.dataset_name,
            "target_name": args.target_name,
            "target_layer": args.target_layer,
            "pool_mode": args.pool_mode,
            "start_neuron": args.start_neuron,
            "end_neuron": args.end_neuron,
            "batch_size": args.batch_size,
            # method hparams
            "l1": args.l1,
            "fusion_objective": "disabled" if args.disable_meta else "nonnegative_mse",
            "steps": args.steps,
            "run_both": args.run_both,
            "preselect_topk": args.preselect_topk,
            "preselect_threshold": args.preselect_threshold,
            "max_length": args.max_length,
            "tolerance": args.tolerance,
            "allow_negative": args.allow_negative,
            "group_whiten": args.group_whiten,
            # splits
            "split_seed": args.split_seed,
            "split_name": args.split_name,
            "global_seed": args.global_seed,
            # files
            "result_dir": args.result_dir,
            "group_mapping": args.group_mapping,
            "exclusive_pairs": args.exclusive_pairs,
        }
    )
    # Define summary metrics for nice sorting
    wandb.define_metric("step")
    wandb.define_metric("neuron/*", step_metric="step")
    wandb.define_metric("summary/*")

    return run


# ======================
# 7) 主流程
# ======================
def main():
    args = parse_arguments()
    os.makedirs(args.result_dir, exist_ok=True)
    if args.mode == 'label' and args.group_whiten:
        print("⚠️ one-hot 下无需组内白化：已自动忽略 --group_whiten")
        args.group_whiten = False

    run = _wandb_init_if_needed(args)
    print(args)
    Z, concept_text, A = load_concepts_and_targets(args)
    Z, concept_text     = maybe_apply_exclusive_pairs(Z, concept_text, args)
    groups_full         = build_groups_after_transform(concept_text, args.group_mapping)

    # data_utils.save_train_test_split(args.dataset_name)
    # train_ids = torch.load(f"data/data_splits/{args.dataset_name}/train_ids.pt")
    # val_ids   = torch.load(f"data/data_splits/{args.dataset_name}/val_ids.pt")
    # 设全局随机种子（保证除划分外，其它随机性可控）
    split_tag = args.split_name if args.split_name else f"seed{args.split_seed}"
    split_dir = f"data/data_splits/{args.dataset_name}/{split_tag}"
    os.makedirs(split_dir, exist_ok=True)

    data_utils.save_train_test_split(args.dataset_name, seed=args.split_seed, out_dir="data/data_splits")

    train_ids = torch.load(f"{split_dir}/train_ids.pt")
    val_ids   = torch.load(f"{split_dir}/val_ids.pt")


    end_neuron_global = args.end_neuron if args.end_neuron is not None else (args.start_neuron + A.shape[1])

    csv_groups = f"{args.result_dir}/le_{args.mode}_{args.target_name}_{args.target_layer}_groups.csv"
    csv_greedy = f"{args.result_dir}/le_{args.mode}_{args.target_name}_{args.target_layer}_greedy.csv"
    json_path  = os.path.join(args.result_dir, "group_reports_all.json")

    # 统计容器
    valcorr_groups, lens_groups = [], []
    valcorr_greedy, lens_greedy = [], []

    # 缓冲区：每 save_every 个 neuron 批量写入
    rows_groups_buf = []
    rows_greedy_buf = []
    all_reports = []

    SAVE_EVERY = max(1, int(args.save_every))
    processed = 0

    print(f"==> Within-group allow_negative = {args.allow_negative} "
          f"({'signed' if args.allow_negative else 'nonneg'})")

    if not args.disable_meta:
        print("==> Fusion uses non-negative weights and MSE without regularization")

    for n_id, neuron_global in enumerate(range(args.start_neuron, end_neuron_global)):
        print(f"Neuron: {neuron_global}")

        # (A) GroupOnly
        info_groups = explain_group_only(
            n_id, neuron_global, Z, A, train_ids, val_ids, concept_text, groups_full, args
        )
        row_g, Lg, formula_g = _build_row(info_groups, neuron_global, concept_text, args, args.target_layer)
        rows_groups_buf.append(row_g)
        valcorr_groups.append(float(info_groups.get("val_corr", 0.0)))
        lens_groups.append(int(Lg))
        print(f"[GroupOnly] {formula_g}  |  Val Corr: {info_groups['val_corr']:.3f}")

        # (B) Group→Greedy（仅在 --run_both 时跑）
        if args.run_both:
            info_greedy = explain_group_then_greedy(
                n_id, neuron_global, Z, A, train_ids, val_ids, concept_text, groups_full, args,
                internals=info_groups["internals"]
            )
            if info_greedy is None:
                print("  (Greedy) No candidates after preselect; skip.")
            else:
                row_r, Lr, formula_r = _build_row(info_greedy, neuron_global, concept_text, args, args.target_layer)
                rows_greedy_buf.append(row_r)
                valcorr_greedy.append(float(info_greedy.get("val_corr", 0.0)))
                lens_greedy.append(int(Lr))
                print(f"[Greedy]    {formula_r}  |  Val Corr: {info_greedy['val_corr']:.3f}")

        all_reports.append(info_groups["report"])
        processed += 1

#         # === 批量保存点 ===
#         if processed % SAVE_EVERY == 0:
#             print(f"📝 Flush at neuron {neuron_global}  (processed={processed})")
#             _flush_buffers(rows_groups_buf, rows_greedy_buf, all_reports, csv_groups, csv_greedy, json_path, args)
#             rows_groups_buf.clear()
#             rows_greedy_buf.clear()

#     # ====== 最终收尾：把剩余未写入的缓冲写盘 ======
#     if len(rows_groups_buf) or len(rows_greedy_buf):
#         print("📝 Final flush")
#         _flush_buffers(rows_groups_buf, rows_greedy_buf, all_reports, csv_groups, csv_greedy, json_path, args)
#         rows_groups_buf.clear()
#         rows_greedy_buf.clear()

#     # ====== 汇总打印 ======
#     def _safe_avg(x):
#         return float(np.mean(x)) if len(x) > 0 else 0.0

#     print("\n===== Summary =====")
#     print(f"GroupOnly:  Average val correlation = {_safe_avg(valcorr_groups):.4f} | Average length = {_safe_avg(lens_groups):.2f}")
#     if args.run_both:
#         print(f"Greedy:     Average val correlation = {_safe_avg(valcorr_greedy):.4f} | Average length = {_safe_avg(lens_greedy):.2f}")

# if __name__ == "__main__":
#     main()
# ====== W&B per-neuron logging (lightweight) ======
        if run is not None and (processed % max(1, int(args.wandb_log_every)) == 0):
            payload = {
                "step": processed,
                "neuron/valcorr_group": float(valcorr_groups[-1]) if len(valcorr_groups) else 0.0,
                "neuron/len_group": float(lens_groups[-1]) if len(lens_groups) else 0.0,
            }
            if args.run_both and len(valcorr_greedy):
                payload.update({
                    "neuron/valcorr_greedy": float(valcorr_greedy[-1]),
                    "neuron/len_greedy": float(lens_greedy[-1]),
                })
            wandb.log(payload)

        # === 批量保存点 ===
        if processed % SAVE_EVERY == 0:
            print(f"📝 Flush at neuron {neuron_global}  (processed={processed})")
            _flush_buffers(rows_groups_buf, rows_greedy_buf, all_reports, csv_groups, csv_greedy, json_path, args)
            rows_groups_buf.clear()
            rows_greedy_buf.clear()

    # final flush
    if len(rows_groups_buf) or len(rows_greedy_buf):
        print("📝 Final flush")
        _flush_buffers(rows_groups_buf, rows_greedy_buf, all_reports, csv_groups, csv_greedy, json_path, args)
        rows_groups_buf.clear()
        rows_greedy_buf.clear()

    # summary
    def _safe_avg(x):
        return float(np.mean(x)) if len(x) > 0 else 0.0

    # dt = time.time() - t0

    avg_vc_g = _safe_avg(valcorr_groups)
    avg_len_g = _safe_avg(lens_groups)
    print("\n===== Summary =====")
    print(f"GroupOnly:  Average val correlation = {avg_vc_g:.4f} | Average length = {avg_len_g:.2f}")

    avg_vc_r = None
    avg_len_r = None
    if args.run_both:
        avg_vc_r = _safe_avg(valcorr_greedy)
        avg_len_r = _safe_avg(lens_greedy)
        print(f"Greedy:     Average val correlation = {avg_vc_r:.4f} | Average length = {avg_len_r:.2f}")

    # ====== W&B final logging + artifacts ======
    if run is not None:
        summary_payload = {
            "summary/avg_valcorr_group": avg_vc_g,
            "summary/avg_len_group": avg_len_g,
            # "summary/seconds_total": float(dt),
            "summary/num_neurons": int(end_neuron_global - args.start_neuron),
            "summary/num_concepts_after_mask": int(len(concept_text)),
            "summary/num_groups": int(len(groups_full)),
        }
        if args.run_both:
            summary_payload.update({
                "summary/avg_valcorr_greedy": float(avg_vc_r),
                "summary/avg_len_greedy": float(avg_len_r),
            })
        wandb.log(summary_payload)

        # attach key files (csv/json/logs)
        # Note: In offline mode, artifacts still saved locally under wandb_dir.
        try:
            art = wandb.Artifact(
                name=f"outputs_{safe_filename(args.target_layer)}",
                type="results",
                metadata={"result_dir": args.result_dir}
            )
            if os.path.exists(csv_groups): art.add_file(csv_groups)
            if os.path.exists(csv_greedy): art.add_file(csv_greedy)
            if os.path.exists(json_path):  art.add_file(json_path)
            wandb.log_artifact(art)
        except Exception as e:
            print(f"⚠️ wandb artifact failed: {e}")

        wandb.finish()


def safe_filename(s: str) -> str:
    # keep it simple for artifact name
    bad = ['/', '\\', ' ', ':', '[', ']', '(', ')', '{', '}', '|']
    for b in bad:
        s = s.replace(b, '_')
    s = s.replace('.', 'p')
    return s[:200]


if __name__ == "__main__":
    main()