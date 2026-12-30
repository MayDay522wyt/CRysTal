import argparse, os, json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import hier_utils as HU
from clinical import BREAST_GROUPS, breast_vocabulary, canonical_names
from greedy import forward_selection
from neuron_metrics import within_group_diversity

# ======================
# 1) Args（极简）
# ======================

def parse_arguments(argv=None):
    p = argparse.ArgumentParser("Group-only + Group→Greedy explanations (minimal)")
    p.add_argument('--mode', type=str, default='label', choices=['label','siglip'])
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dataset_name', '--dataset-name', dest='dataset_name', type=str, default='breast_9_all')
    p.add_argument('--batch_size', '--batch-size', dest='batch_size', type=int, default=128)
    p.add_argument('--device_id', '--device-id', dest='device_id', type=int, default=None,
                   help='Accepted for CLI compatibility; CUDA_VISIBLE_DEVICES/device controls execution.')
    p.add_argument('--concepts-csv', help="Binary labels with case_id and split columns.")
    p.add_argument('--activations-npy', help="Aligned frozen responses, rows in CSV order.")
    p.add_argument('--activations_dir', type=str, default='saved_activations')
    p.add_argument('--result_dir', '--save-dir', dest='result_dir', type=str, default='results/onehot/')
    p.add_argument('--clip_name', type=str, default='ViT-L-16-SigLIP-384')
    p.add_argument('--concept_set', type=str, default=None)

    p.add_argument('--target_name', '--target-model', dest='target_name', type=str, default='breast_vit_base_9')
    p.add_argument('--target_layer', '--target-layer', dest='target_layer', type=str, default='blocks[11].mlp.act')
    p.add_argument('--pool_mode', type=str, default='avg')
    p.add_argument('--start_neuron', type=int, default=0)
    p.add_argument('--end_neuron', type=int, default=None)

    p.add_argument('--group_mapping', type=str, default=str(BREAST_GROUPS))
    p.add_argument('--exclusive_pairs', type=str, default=None, metavar='JSON',
                   help='Opt in to sum and absolute difference features for configured pairs.')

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
    args = p.parse_args(argv)
    if bool(args.concepts_csv) != bool(args.activations_npy):
        p.error("Supply --concepts-csv and --activations-npy together.")
    if args.max_length < 1 or args.steps < 1 or not np.isfinite(args.l1) or args.l1 < 0 or args.start_neuron < 0:
        p.error("Check max_length, steps, l1 and start_neuron.")
    return args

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
def _supported_labels(train):
    """Screen original binary descriptors before constructing any pair features."""
    return ((train > 0.5).sum(dim=0) >= 10) & (train.float().std(dim=0) >= 1e-5)


def load_concepts_and_targets(args, train_ids):
    import linear_explanation as LE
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

    train = Z[train_ids]
    if args.mode == "label":
        active_mask = _supported_labels(train)
    else:
        # SigLIP：保持原先的 top-5 均值 + 方差阈值
        concept_top5 = torch.mean(torch.topk(train, dim=0, k=min(5, len(train)))[0], dim=0)
        active_mask = (concept_top5 >= 0.5) & (torch.std(train, dim=0) >= 1e-5)

    Z = Z[:, active_mask]
    concept_text = [c for i, c in enumerate(concept_text) if active_mask[i]]
    return Z, concept_text, A

def maybe_apply_exclusive_pairs(Z, concept_text, args, train_ids):
    if not args.exclusive_pairs:
        return Z, concept_text
    with open(args.exclusive_pairs, 'r', encoding='utf-8') as f:
        pairs_by_group = json.load(f)
    Z_new, names_new, _ = HU.apply_pair_sum_diff_transform(
        Z, concept_text, pairs_by_group, name_to_idx=None,
        suffix_sum=".sum", suffix_diff=".diff", train_ids=train_ids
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
    return {g: sorted(cols) for g, cols in groups.items() if cols}


def prepare_concept_design(Z, concept_text, args, train_ids=None):
    """Choose columns on training rows, then apply the design to all splits.

    Omit train_ids only when Z consists entirely of training rows.
    """
    if (args.mode == "label" and args.group_mapping
            and Path(args.group_mapping).resolve() == BREAST_GROUPS):
        concept_text = canonical_names(concept_text)
        breast_vocabulary(concept_text)
    train = Z if train_ids is None else Z[train_ids]
    if len(train) < 2:
        raise ValueError("Provide at least two training rows for concept selection.")
    if args.mode == "label":
        keep = _supported_labels(train)
    else:
        keep = (train != train[0]).any(dim=0)
    if not keep.any():
        if args.mode == "label" and (train != train[0]).any():
            raise ValueError("No training label has at least 10 positives and a standard deviation >= 1e-5.")
        raise ValueError("No concepts vary on the training split. Check the labels and split.")
    if not keep.all():
        mask = keep.tolist()
        excluded = [name for name, active in zip(concept_text, mask) if not active]
        reason = ("fewer than 10 positives or standard deviation < 1e-5"
                  if args.mode == "label" else "constant values")
        warnings.warn(f"Excluding concepts on the training split ({reason}): " +
                      ", ".join(excluded), stacklevel=2)
        Z = Z[:, keep]
        concept_text = [name for name, active in zip(concept_text, mask) if active]
    Z, names = maybe_apply_exclusive_pairs(Z, concept_text, args, train_ids)
    groups = build_groups_after_transform(names, args.group_mapping)
    return Z, names, groups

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
    within_group_vector = [0.0] * len(concept_text)
    concept_scores = []
    for gi, g in enumerate(group_names):
        wg = Wg[g].numpy()
        for j, col in enumerate(groups_full[g]):
            within_group_vector[col] = float(wg[j])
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

    intercept = float(b0) + sum(float(a) * float(Bg.get(g, 0.)) for a, g in zip(alpha, group_names))
    report = {
        "neuron": int(neuron_global),
        "group_bias": {g: float(Bg.get(g, 0.)) for g in group_names},
        "fusion_bias": float(b0),
        "response_intercept": intercept,
        "validation_correlation": float(val_corr_meta),
        "group_alpha": {g: float(alpha[i]) for i, g in enumerate(group_names)},
        "group_val_corr": {g: float(val_corr_g[g]) for g in group_names},
        "concept_names": list(concept_text),
        "concept_vector": concept_vector,
        "within_group_vector": within_group_vector,
        "diversity": within_group_diversity(within_group_vector, list(groups_full.values())),
        "per_group_top": per_group_top
    }

    return {
        "concepts": top_cols,
        "weights":  np.array(top_ws, dtype=float),
        "bias":     intercept,
        "val_corr": val_corr_meta,
        "report":   report,
        "internals": {"group_names": group_names, "Wg": Wg, "alpha": alpha, "Bg": Bg, "pred_val_cols": pred_val_cols}
    }

def explain_group_then_greedy(n_id, neuron_global, Z, A, train_ids, val_ids,
                              concept_text, groups_full, args, internals):
    # Restrict only the optional readout. Full profiles remain unchanged.
    candidates = []
    for group in internals["group_names"]:
        strength = np.abs(internals["Wg"][group].detach().cpu().numpy())
        for i in np.argsort(-strength, kind="stable")[:max(1, args.preselect_topk)]:
            if strength[i] >= args.preselect_threshold:
                candidates.append((float(strength[i]), groups_full[group][i]))
    ordered = [c for _, c in sorted(candidates, key=lambda item: (-item[0], item[1]))]
    train = Z[train_ids].detach().cpu().numpy().astype(float)
    valid = Z[val_ids].detach().cpu().numpy().astype(float)
    if args.mode != "label" and args.group_whiten:
        mean, scale = train.mean(0), train.std(0).clip(min=1e-6)
        train, valid = (train - mean) / scale, (valid - mean) / scale
    result = forward_selection(
        train, A[train_ids, n_id].detach().cpu().numpy(),
        valid, A[val_ids, n_id].detach().cpu().numpy(),
        ordered, max_length=args.max_length, tolerance=args.tolerance)
    if not result["concepts"]:
        return None
    result["report"] = dict(neuron=int(neuron_global), mode="forward_selection",
                            concepts=[concept_text[i] for i in result["concepts"]],
                            weights=result["weights"].tolist(), bias=result["bias"],
                            validation_correlations=result["path"])
    return result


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
    order = (list(range(len(weights))) if "path" in info else
             np.argsort(-np.abs(weights), kind="stable").tolist())

    terms = []
    nonzero_len = 0
    for i in range(args.max_length):
        if i < len(order) and order[i] < len(concepts) and concepts[order[i]] is not None:
            col = concepts[order[i]]
            w = float(weights[order[i]])
            if w != 0.0:
                nonzero_len += 1
            name = concept_text[col]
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
    global wandb
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError:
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
def load_alignment_arrays(args):
    """Load pre-aligned arrays. Exclude test data before any feature processing."""
    if args.mode != "label":
        raise ValueError("The portable array interface requires label mode.")
    table = pd.read_csv(args.concepts_csv, dtype={"case_id": str})
    acts = np.load(args.activations_npy, allow_pickle=False)
    if (not {"split", "case_id"} <= set(table) or table.case_id.isna().any()
            or not table.case_id.is_unique or not table.split.isin(["train", "fusion", "test"]).all()
            or acts.ndim != 2 or len(acts) != len(table)):
        raise ValueError("Check case IDs, train/fusion/test split names and aligned activation rows.")
    keep = table.split != "test"
    table = table.loc[keep].reset_index(drop=True)
    acts = acts[keep.to_numpy(), args.start_neuron:args.end_neuron]
    labels = table.drop(columns=["case_id", "split"])
    if (not labels.shape[1] or not labels.isin([0, 1]).all().all() or not np.isfinite(acts).all()
            or not acts.shape[1] or (args.end_neuron is not None
                                    and args.end_neuron != args.start_neuron + acts.shape[1])):
        raise ValueError("Expected binary labels and a valid finite neuron slice.")
    splits = [torch.from_numpy(np.flatnonzero(table.split == name)) for name in ("train", "fusion")]
    if any(len(ids) < 2 for ids in splits):
        raise ValueError("Provide at least two rows per alignment split.")
    return (torch.tensor(labels.to_numpy(dtype=float), dtype=torch.float32), labels.columns.tolist(),
            torch.tensor(acts, dtype=torch.float32), *splits)


def main():
    args = parse_arguments()
    set_global_seed(args.global_seed)
    os.makedirs(args.result_dir, exist_ok=True)
    if args.mode == 'label' and args.group_whiten:
        print("⚠️ one-hot 下无需组内白化：已自动忽略 --group_whiten")
        args.group_whiten = False

    run = _wandb_init_if_needed(args)
    print(args)
    if args.concepts_csv:
        Z, concept_text, A, train_ids, val_ids = load_alignment_arrays(args)
    else:
        import data_utils
        split_tag = args.split_name or f"seed{args.split_seed}"
        split_dir = Path("data/data_splits") / args.dataset_name / split_tag
        data_utils.save_train_test_split(args.dataset_name, seed=args.split_seed, out_dir="data/data_splits")
        train_ids = torch.load(split_dir / "train_ids.pt")
        val_ids = torch.load(split_dir / "val_ids.pt")
        Z, concept_text, A = load_concepts_and_targets(args, train_ids)
    Z, concept_text, groups_full = prepare_concept_design(Z, concept_text, args, train_ids)

    end_neuron_global = args.end_neuron if args.end_neuron is not None else (args.start_neuron + A.shape[1])

    csv_groups = f"{args.result_dir}/le_{args.mode}_{args.target_name}_{args.target_layer}_groups.csv"
    csv_greedy = f"{args.result_dir}/le_{args.mode}_{args.target_name}_{args.target_layer}_greedy.csv"
    json_path  = os.path.join(args.result_dir, "group_reports_all.json")

    for output in [csv_groups, json_path] + ([csv_greedy] if args.run_both else []):
        if Path(output).exists():
            raise FileExistsError(f"Output exists: {output}. Choose a fresh --result_dir.")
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
                info_groups["report"]["forward_selection"] = info_greedy["report"]
                valcorr_greedy.append(float(info_greedy.get("val_corr", 0.0)))
                lens_greedy.append(int(Lr))
                print(f"[Greedy]    {formula_r}  |  Val Corr: {info_greedy['val_corr']:.3f}")

        all_reports.append(info_groups["report"])
        processed += 1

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
