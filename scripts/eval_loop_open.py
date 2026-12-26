"""Official Gate 1 & Gate 2 open-set, Known mAP, Val-Hard, and uncertainty evaluator for YOLO-Master-Loop.

Evaluates a saved ``LoopDetectionModel`` checkpoint on VOC-COCO OWOD Task-1 ``val2017_open``
(5,000 images: 20 Known VOC classes + 60 Unknown COCO classes) with:
1. Proper LetterBox-aligned GT box reconstruction.
2. Class-Agnostic NMS (eliminating TAL-negative edge duplicates around Known objects).
3. Known mAP@50 & mAP@50:95 (all Known GTs) + Val-Hard mAP (small ``area < 32^2`` or high-overlap ``IoU > 0.3``).
4. OWOD metrics: ``U-Recall``, ``A-OSE``, ``WI``, and post-NMS ``Obj(K/U/BG)``.
5. Gate 2 Uncertainty AUROC & FPR@95TPR comparing ``U_unk`` / ``U_fn`` against static confidence
   ``1 - max p^(K)`` and static energy ``E^(K)``, plus ``delta_E`` breakdown across
   Clear Known, Hard/Occluded Known, and True Unknown.
6. Test-Time Compute Scaling via ``--num-steps {1, 2, 3}``.

Example:
    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python scripts/eval_loop_open.py \\
        --cfg ultralytics/cfg/models/loop/yolo_master_loop_s.yaml \\
        --ckpt runs/loop_probe_r2/ours_k2_loop_geo/epoch_050.pt \\
        --data /vepfs_comp_robot/comp_robot/home/xu.lin/datasets/voc_coco_t1/voc_coco_t1.yaml \\
        --num-steps 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchvision

from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.metrics_open import compute_auroc_fpr95, compute_obj_health_stats, compute_owod_metrics
from ultralytics.utils.ops import xywh2xyxy


def _box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between ``[N, 4]`` and ``[M, 4]`` xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-7)


def _load_gt_letterboxed(
    lbl_path: Path,
    ori_shape: tuple[int, int],
    ratio_pad: tuple[tuple[float, float], tuple[float, float]],
    nc_known: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Known boxes, Known class IDs, Known hard flags, and Unknown boxes in letterboxed pixels."""
    h0, w0 = ori_shape
    (rw, rh), (pw, ph) = ratio_pad
    known_boxes, known_cls, unk_boxes = [], [], []
    if lbl_path.exists():
        for raw in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy = float(parts[1]) * w0, float(parts[2]) * h0
            bw, bh = float(parts[3]) * w0, float(parts[4]) * h0
            x1 = (cx - 0.5 * bw) * rw + pw
            y1 = (cy - 0.5 * bh) * rh + ph
            x2 = (cx + 0.5 * bw) * rw + pw
            y2 = (cy + 0.5 * bh) * rh + ph
            if cid < nc_known:
                known_boxes.append([x1, y1, x2, y2])
                known_cls.append(cid)
            else:
                unk_boxes.append([x1, y1, x2, y2])

    gk = np.asarray(known_boxes, dtype=np.float32).reshape(-1, 4)
    gc = np.asarray(known_cls, dtype=np.int32).reshape(-1)
    gu = np.asarray(unk_boxes, dtype=np.float32).reshape(-1, 4)

    # Identify Val-Hard Known objects: small (area < 32^2) OR high overlap (IoU > 0.3 with any other GT)
    hard_mask = np.zeros(len(gk), dtype=bool)
    if len(gk) > 0:
        areas = np.maximum(0.0, gk[:, 2] - gk[:, 0]) * np.maximum(0.0, gk[:, 3] - gk[:, 1])
        hard_mask |= areas < (32.0 * 32.0)
        all_gt = np.concatenate([gk, gu], axis=0) if len(gu) > 0 else gk
        iou_all = _box_iou_np(gk, all_gt)
        for idx in range(len(gk)):
            iou_all[idx, idx] = 0.0
        hard_mask |= iou_all.max(axis=1) > 0.3
    return gk, gc, hard_mask, gu


def _compute_ap_per_class(
    tp_mat: np.ndarray,
    conf: np.ndarray,
    pred_cls: np.ndarray,
    target_cls: np.ndarray,
    nc: int = 20,
) -> tuple[float, float]:
    """Compute COCO-style mAP@50 and mAP@50:95 across ``nc`` classes."""
    if len(conf) == 0 or len(target_cls) == 0:
        return 0.0, 0.0
    order = np.argsort(-conf)
    tp_mat = tp_mat[order]
    pred_cls = pred_cls[order]

    ap50_list, ap5095_list = [], []
    for c in range(nc):
        n_gt = int((target_cls == c).sum())
        if n_gt == 0:
            continue
        c_mask = pred_cls == c
        if not c_mask.any():
            ap50_list.append(0.0)
            ap5095_list.append(0.0)
            continue
        tpc = tp_mat[c_mask].cumsum(axis=0)  # [N_c, 10]
        fpc = (1.0 - tp_mat[c_mask]).cumsum(axis=0)
        recall = tpc / max(n_gt, 1)
        precision = tpc / np.maximum(tpc + fpc, 1e-12)

        aps = []
        for j in range(tp_mat.shape[1]):
            mrec = np.concatenate(([0.0], recall[:, j], [1.0]))
            mpre = np.concatenate(([1.0], precision[:, j], [0.0]))
            mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
            x = np.linspace(0, 1, 101)
            aps.append(float(np.trapz(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapz") else float(np.trapezoid(np.interp(x, mrec, mpre), x)))
        ap50_list.append(aps[0])
        ap5095_list.append(float(np.mean(aps)))

    return (
        float(np.mean(ap50_list)) if ap50_list else 0.0,
        float(np.mean(ap5095_list)) if ap5095_list else 0.0,
    )


@torch.no_grad()
def evaluate_checkpoint(
    cfg: str,
    ckpt: str,
    data_yaml: str,
    num_steps: int = 2,
    batch_size: int = 32,
    imgsz: int = 640,
    nms_iou: float = 0.60,
    max_det: int = 100,
    known_conf_thresh: float = 0.25,
    unk_score_thresh: float = 0.25,
    max_batches: int | None = None,
    device_str: str = "cuda:0",
    shared_bn: bool = False,
    disable_f0: bool = False,
    text_prototypes: str = "",
    use_norm_energy: bool = False,
) -> dict[str, float]:
    """Run full Gate 1 + Gate 2 evaluation on ``val2017_open``."""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    data_dict = check_det_dataset(data_yaml)
    nc = int(data_dict["nc"])
    hyp = get_cfg()
    hyp.imgsz = imgsz

    val_ds = build_yolo_dataset(
        cfg=hyp, img_path=data_dict["val"], batch=batch_size, data=data_dict, mode="val", rect=False, stride=32
    )
    val_loader = build_dataloader(val_ds, batch=batch_size, workers=4, shuffle=False, rank=-1)
    open_dir = Path(data_dict.get("path", Path(data_yaml).parent)) / data_dict.get(
        "val_open_labels", "labels/val2017_open"
    )

    model = LoopDetectionModel(cfg, nc=nc, verbose=False).to(device)
    model.set_loop_steps(num_steps)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    if isinstance(state, dict) and "ema" in state and state["ema"] is not None:
        sd = state["ema"]
    elif isinstance(state, dict) and "model" in state:
        sd = state["model"]
    else:
        sd = state
    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}
    if any(".experts." in k or ".router." in k for k in sd if ".backbone." in k):
        from ultralytics.nn.peft.molora import MoLoRAConfig, get_peft_molora_model

        bb = model.model[0].backbone
        target_names = [
            n
            for n, m in bb.named_modules()
            if (
                ("stages_2" in n or "stages_3" in n)
                and any(tok in n for tok in (".mlp.fc1", ".mlp.fc2"))
                and isinstance(m, torch.nn.Conv2d)
                and m.groups == 1
            )
        ]
        lora_a_keys = [k for k in sd if ".backbone." in k and ".experts.0.lora_A.weight" in k]
        r = int(sd[lora_a_keys[0]].shape[0]) if lora_a_keys else 8
        e = max(int(k.split(".experts.")[1].split(".")[0]) for k in sd if ".backbone." in k and ".experts." in k) + 1
        get_peft_molora_model(
            bb,
            MoLoRAConfig(
                r=r,
                alpha=float(r * 2),
                num_experts=e,
                top_k=min(2, e),
                router_type="linear",
                target_modules=target_names,
                balance_loss_coef=0.01,
            ),
        )
        model.to(device)
    cur_sd = model.state_dict()
    sd = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
    model.load_state_dict(sd, strict=False)
    if text_prototypes:
        blob = torch.load(text_prototypes, map_location="cpu", weights_only=False)
        emb = blob["embeddings"] if isinstance(blob, dict) else blob
        model.model[-1].set_text_prototypes(emb.to(device))
        model.model[-1].fuse_text_adapter()
    if shared_bn or disable_f0:
        from ultralytics.nn.modules.loop import SharedLoopBlock, StepPrivateBN

        for mod in model.modules():
            if shared_bn and isinstance(mod, StepPrivateBN):
                mod.force_shared_bn = True
            if disable_f0 and isinstance(mod, SharedLoopBlock):
                mod.disable_input_injection = True
    model.eval()

    iou_thresholds = np.linspace(0.50, 0.95, 10, dtype=np.float32)

    all_tp, all_conf, all_pcls, all_tcls = [], [], [], []
    hard_tp, hard_conf, hard_pcls, hard_tcls = [], [], [], []
    owod_preds, owod_gts = [], []

    obj_l, km_l, um_l, bm_l = [], [], [], []
    sunk_l, sunk_norm_l, sfn_l, uunk_l, uunk_norm_l, ufn_l, ek_l, conf_l, ood_lbl_l = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    de_clear_k, de_hard_k, de_unk = [], [], []
    drift_clear_k, drift_hard_k, drift_unk = [], [], []

    n_images = 0
    for bi, batch in enumerate(val_loader):
        if max_batches is not None and bi >= max_batches:
            break
        imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
        out = model(imgs)

        dbox_xyxy = xywh2xyxy(out["dbox"].transpose(1, 2))  # [B, N, 4]
        cls_probs = torch.sigmoid(out["sim_last"])  # [B, N, Nc]
        max_p, max_cls = cls_probs.max(dim=-1)  # [B, N]
        obj_k = out["obj_last"]  # [B, N]
        s_unk = out.get("S_unk", out["U_unk"])  # [B, N]
        s_unk_norm = out.get("S_unk_norm", s_unk)  # [B, N]
        s_fn = out.get("S_fn", out["U_fn"])  # [B, N]
        u_unk = out["U_unk"]  # [B, N]
        u_unk_norm = out.get("U_unk_norm", u_unk)  # [B, N]
        u_fn = out["U_fn"]  # [B, N]
        e_k = out["E_K"]  # [B, N]
        delta_e = out["delta_E"]  # [B, N]
        drift = out["drift"]  # [B, N]

        for i in range(imgs.shape[0]):
            n_images += 1
            stem = Path(batch["im_file"][i]).stem
            gk, gc, g_hard, gu = _load_gt_letterboxed(
                open_dir / f"{stem}.txt", batch["ori_shape"][i], batch["ratio_pad"][i], nc_known=nc
            )
            all_tcls.append(gc)
            hard_tcls.append(gc[g_hard])

            # 1. Class-Agnostic NMS ranked by combined foreground score max(obj, obj*max_p)
            scores_rank = obj_k[i]
            pre_keep = torch.topk(scores_rank, k=min(1000, scores_rank.shape[0])).indices
            keep_rel = torchvision.ops.nms(dbox_xyxy[i, pre_keep], scores_rank[pre_keep], iou_threshold=nms_iou)
            keep = pre_keep[keep_rel[:max_det]]

            cb = dbox_xyxy[i, keep].cpu().numpy()
            c_obj = obj_k[i, keep].cpu().numpy()
            c_maxp = max_p[i, keep].cpu().numpy()
            c_cls = max_cls[i, keep].cpu().numpy()
            c_conf = c_obj * c_maxp
            c_sunk = s_unk[i, keep].cpu().numpy()
            c_sunk_norm = s_unk_norm[i, keep].cpu().numpy()
            c_sfn = s_fn[i, keep].cpu().numpy()
            c_uunk = u_unk[i, keep].cpu().numpy()
            c_uunk_norm = u_unk_norm[i, keep].cpu().numpy()
            c_ufn = u_fn[i, keep].cpu().numpy()
            c_ek = e_k[i, keep].cpu().numpy()
            c_de = delta_e[i, keep].cpu().numpy()
            c_dr = drift[i, keep].cpu().numpy()

            # 2. Compute TP matrix for Known mAP (all Known) and Val-Hard mAP
            tp = np.zeros((len(cb), len(iou_thresholds)), dtype=np.float32)
            tp_hard = np.zeros((len(cb), len(iou_thresholds)), dtype=np.float32)
            if len(cb) > 0 and len(gk) > 0:
                iou_k = _box_iou_np(cb, gk)  # [M, Gk]
                order_det = np.argsort(-c_conf)
                for j_idx, thr in enumerate(iou_thresholds):
                    matched = np.zeros(len(gk), dtype=bool)
                    for d_i in order_det:
                        cls_match = gc == c_cls[d_i]
                        if not cls_match.any():
                            continue
                        cand_ious = np.where(cls_match & (~matched), iou_k[d_i], -1.0)
                        best_g = int(np.argmax(cand_ious))
                        if cand_ious[best_g] >= thr:
                            matched[best_g] = True
                            tp[d_i, j_idx] = 1.0
                            if g_hard[best_g]:
                                tp_hard[d_i, j_idx] = 1.0

            all_tp.append(tp)
            all_conf.append(c_conf)
            all_pcls.append(c_cls)
            hard_tp.append(tp_hard)
            hard_conf.append(c_conf)
            hard_pcls.append(c_cls)

            # 3. Post-NMS Known / Unknown / BG labeling for Obj health & Gate 2 AUROC
            iou_k_max = _box_iou_np(cb, gk).max(axis=1) if (len(cb) > 0 and len(gk) > 0) else np.zeros(len(cb))
            iou_u_max = _box_iou_np(cb, gu).max(axis=1) if (len(cb) > 0 and len(gu) > 0) else np.zeros(len(cb))
            km = iou_k_max >= 0.5
            um = (~km) & (iou_u_max >= 0.5)
            bm = (iou_k_max < 0.1) & (iou_u_max < 0.1)

            obj_l.append(c_obj)
            km_l.append(km)
            um_l.append(um)
            bm_l.append(bm)

            fg = km | um
            if fg.any():
                sunk_l.append(c_sunk[fg])
                sunk_norm_l.append(c_sunk_norm[fg])
                sfn_l.append(c_sfn[fg])
                uunk_l.append(c_uunk[fg])
                uunk_norm_l.append(c_uunk_norm[fg])
                ufn_l.append(c_ufn[fg])
                ek_l.append(c_ek[fg])
                conf_l.append(1.0 - c_maxp[fg])
                ood_lbl_l.append(um[fg].astype(np.int32))

            # Track delta_E & drift on Clear Known vs Hard Known vs True Unknown
            if km.any() and len(gk) > 0:
                best_gk = _box_iou_np(cb[km], gk).argmax(axis=1)
                is_hard_k = g_hard[best_gk]
                if (~is_hard_k).any():
                    de_clear_k.append(c_de[km][~is_hard_k])
                    drift_clear_k.append(c_dr[km][~is_hard_k])
                if is_hard_k.any():
                    de_hard_k.append(c_de[km][is_hard_k])
                    drift_hard_k.append(c_dr[km][is_hard_k])
            if um.any():
                de_unk.append(c_de[um])
                drift_unk.append(c_dr[um])

            # 4. OWOD predictions (mutually exclusive: Known if c_conf >= thresh, else Unknown if u_unk >= thresh)
            is_known_pred = c_conf >= known_conf_thresh
            active_uunk = c_uunk_norm if use_norm_energy else c_uunk
            is_unk_pred = (~is_known_pred) & (active_uunk >= unk_score_thresh)
            owod_preds.append({"known_boxes": cb[is_known_pred], "unknown_boxes": cb[is_unk_pred]})
            owod_gts.append({"known_boxes": gk, "unknown_boxes": gu})

    map50, map5095 = _compute_ap_per_class(
        np.concatenate(all_tp, axis=0),
        np.concatenate(all_conf, axis=0),
        np.concatenate(all_pcls, axis=0),
        np.concatenate(all_tcls, axis=0),
        nc=nc,
    )
    hard_map50, hard_map5095 = _compute_ap_per_class(
        np.concatenate(hard_tp, axis=0),
        np.concatenate(hard_conf, axis=0),
        np.concatenate(hard_pcls, axis=0),
        np.concatenate(hard_tcls, axis=0),
        nc=nc,
    )
    owod = compute_owod_metrics(owod_preds, owod_gts, iou_thresh=0.5)
    health = compute_obj_health_stats(
        np.concatenate(obj_l), np.concatenate(km_l), np.concatenate(um_l), np.concatenate(bm_l)
    )

    y_ood = np.concatenate(ood_lbl_l)
    m_sunk = compute_auroc_fpr95(np.concatenate(sunk_l), y_ood)
    m_sunk_norm = compute_auroc_fpr95(np.concatenate(sunk_norm_l), y_ood)
    m_sfn = compute_auroc_fpr95(np.concatenate(sfn_l), y_ood)
    m_uunk = compute_auroc_fpr95(np.concatenate(uunk_l), y_ood)
    m_uunk_norm = compute_auroc_fpr95(np.concatenate(uunk_norm_l), y_ood)
    m_ufn = compute_auroc_fpr95(np.concatenate(ufn_l), y_ood)
    m_ek = compute_auroc_fpr95(np.concatenate(ek_l), y_ood)
    m_conf = compute_auroc_fpr95(np.concatenate(conf_l), y_ood)

    res = {
        "n_images": float(n_images),
        "num_steps": float(num_steps),
        "known_map50": map50,
        "known_map5095": map5095,
        "val_hard_map50": hard_map50,
        "val_hard_map5095": hard_map5095,
        **owod,
        **health,
        "auroc_1_minus_p": m_conf["auroc"],
        "fpr95_1_minus_p": m_conf["fpr95"],
        "auroc_E_K": m_ek["auroc"],
        "fpr95_E_K": m_ek["fpr95"],
        "auroc_S_unk": m_sunk["auroc"],
        "fpr95_S_unk": m_sunk["fpr95"],
        "auroc_S_unk_norm": m_sunk_norm["auroc"],
        "fpr95_S_unk_norm": m_sunk_norm["fpr95"],
        "auroc_S_fn": m_sfn["auroc"],
        "fpr95_S_fn": m_sfn["fpr95"],
        "auroc_U_unk": m_uunk["auroc"],
        "fpr95_U_unk": m_uunk["fpr95"],
        "auroc_U_unk_norm": m_uunk_norm["auroc"],
        "fpr95_U_unk_norm": m_uunk_norm["fpr95"],
        "auroc_U_fn": m_ufn["auroc"],
        "fpr95_U_fn": m_ufn["fpr95"],
        "dE_clear_known": float(np.concatenate(de_clear_k).mean()) if de_clear_k else 0.0,
        "dE_hard_known": float(np.concatenate(de_hard_k).mean()) if de_hard_k else 0.0,
        "dE_unknown": float(np.concatenate(de_unk).mean()) if de_unk else 0.0,
        "drift_clear_known": float(np.concatenate(drift_clear_k).mean()) if drift_clear_k else 0.0,
        "drift_hard_known": float(np.concatenate(drift_hard_k).mean()) if drift_hard_k else 0.0,
        "drift_unknown": float(np.concatenate(drift_unk).mean()) if drift_unk else 0.0,
    }
    return res


def main() -> None:
    """CLI entrypoint for official Gate 1 & Gate 2 evaluation."""
    parser = argparse.ArgumentParser(description="Official Gate 1 & Gate 2 evaluator for YOLO-Master-Loop.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--nms-iou", type=float, default=0.60)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--shared-bn", action="store_true")
    parser.add_argument("--disable-f0", action="store_true")
    parser.add_argument("--text-prototypes", type=str, default="")
    parser.add_argument("--use-norm-energy", action="store_true", help="Use Nc/tau-invariant U_unk_norm for OWOD unknown gating.")
    parser.add_argument("--known-conf-thresh", type=float, default=0.25)
    parser.add_argument("--unk-score-thresh", type=float, default=0.25)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_checkpoint(
        cfg=args.cfg,
        ckpt=args.ckpt,
        data_yaml=args.data,
        num_steps=args.num_steps,
        batch_size=args.batch,
        imgsz=args.imgsz,
        nms_iou=args.nms_iou,
        known_conf_thresh=args.known_conf_thresh,
        unk_score_thresh=args.unk_score_thresh,
        max_batches=args.max_batches,
        shared_bn=args.shared_bn,
        disable_f0=args.disable_f0,
        text_prototypes=args.text_prototypes,
        use_norm_energy=args.use_norm_energy,
    )
    print(json.dumps(res, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
