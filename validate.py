# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import cv2
import numpy as np
import torch
from utils import *   # to_var()
from metrics import calc_psnr, calc_rmse, calc_ergas, calc_sam


SAVE_VIS = False          # <<< 需要出图就改 True
SAVE_VIS_ONLY_LAST = True # <<< True: 只在最后一轮保存；False: 每轮都保存


ERROR_CMAP = "jet"   # <<< 想换就改这里

RES_NORM_MODE = "hybrid_max"   # <<< 推荐这个
PERCENTILE = 99.5             # per_image 用
FIX_RATIO = 0.05              # fixed_by_gt_range 用：0.02~0.06 之间调（越大越“蓝”）


def _pick_rgb_indices(n_bands: int):
    """
    返回 0-based band index.
    Urban 论文常用 (R:67,G:29,B:1) => 0-based (66,28,0)
    """
    table = {
        145: (47, 14, 3),   # Botswana
        103: (66, 28, 0),   # PaviaU
        102: (66, 28, 0),   # Pavia
        176: (28, 14, 3),   # KSC
        162: (66, 28, 0),   # Urban
        191: (54, 34, 10),  # Washington
        200: (28, 14, 3),   # IndianP
         64: (28, 14, 3),   # MUUFL_HSI
        144: (28, 14, 3),   # Houston_HSI
        204: (28, 14, 3),   # Salinas_corrected
    }
    return table.get(n_bands, (28, 14, 3))


def _compute_shared_stretch_params(ref_chw: np.ndarray, r: int, g: int, b: int, p_low=1.0, p_high=99.0):
    """用 GT(ref) 的伪RGB三通道统计计算统一拉伸参数"""
    rgb = np.stack([ref_chw[r], ref_chw[g], ref_chw[b]], axis=-1).astype(np.float32)
    vmin = float(np.percentile(rgb, p_low))
    vmax = float(np.percentile(rgb, p_high))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


def _cube_to_rgb_uint8_shared(cube_chw: np.ndarray, r: int, g: int, b: int, vmin: float, vmax: float) -> np.ndarray:
    """[C,H,W] -> HxWx3(BGR)，共享 vmin/vmax 拉伸"""
    bch = cube_chw[b][:, :, np.newaxis]
    gch = cube_chw[g][:, :, np.newaxis]
    rch = cube_chw[r][:, :, np.newaxis]
    img = np.concatenate((bch, gch, rch), axis=2).astype(np.float32)
    img = (img - vmin) / (vmax - vmin + 1e-12)
    img = np.clip(img, 0.0, 1.0)
    return (img * 255.0).round().astype(np.uint8)


def _pick_out_like_ref(outputs, ref: torch.Tensor) -> torch.Tensor:
    """自动从输出里挑选一个 shape 与 ref 完全一致的张量作为 SR-HSI"""
    if torch.is_tensor(outputs):
        return outputs
    if isinstance(outputs, (tuple, list)):
        for t in outputs:
            if torch.is_tensor(t) and t.ndim == 4 and tuple(t.shape) == tuple(ref.shape):
                return t
        cand = [tuple(t.shape) for t in outputs if torch.is_tensor(t)]
        raise ValueError(f"[validate] No output matches ref shape {tuple(ref.shape)}. Candidate shapes: {cand}")
    raise TypeError(f"[validate] Unsupported model outputs type: {type(outputs)}")


def _mean_residual_map(ref_chw: np.ndarray, out_chw: np.ndarray) -> np.ndarray:
    """residual: 沿光谱维平均 MAE, [C,H,W] -> [H,W]"""
    return np.mean(np.abs(out_chw - ref_chw), axis=0).astype(np.float32)


def _apply_colormap_to_01(err01: np.ndarray, cmap_name: str) -> np.ndarray:
    """[0,1] -> 彩色(BGR uint8)，用 OpenCV colormap（避免 RGB/BGR 写错）"""
    x = np.clip(err01, 0.0, 1.0)
    u8 = (x * 255.0).round().astype(np.uint8)

    name = (cmap_name or "jet").lower()
    if name in ("gray", "grayscale", "greyscale"):
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    if name == "jet":
        return cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    if name == "turbo":
        if hasattr(cv2, "COLORMAP_TURBO"):
            return cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        return cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    return cv2.applyColorMap(u8, cv2.COLORMAP_JET)


def _normalize_residual(err: np.ndarray, ref_chw: np.ndarray) -> tuple[np.ndarray, float]:
    """
    关键：决定 residual 图是否“全红/偏蓝”
    """
    mode = RES_NORM_MODE.lower()

    per_vmax = float(np.percentile(err, PERCENTILE))
    if per_vmax < 1e-12:
        per_vmax = 1.0

    gt_range = float(ref_chw.max() - ref_chw.min()) + 1e-12
    fixed_vmax = float(FIX_RATIO * gt_range)
    if fixed_vmax < 1e-12:
        fixed_vmax = 1.0

    if mode == "per_image":
        vmax_e = per_vmax
    elif mode == "fixed_by_gt_range":
        vmax_e = fixed_vmax
    elif mode == "hybrid_max":
        vmax_e = max(per_vmax, fixed_vmax)
    else:
        raise ValueError(f"Unknown RES_NORM_MODE={RES_NORM_MODE}")

    err01 = np.clip(err / (vmax_e + 1e-12), 0.0, 1.0).astype(np.float32)
    return err01, float(vmax_e)


def validate(test_list, arch, model, epoch, n_epochs):
    test_ref, test_lr, test_hr = test_list
    model.eval()

    with torch.no_grad():
        ref = to_var(test_ref).detach()
        lr  = to_var(test_lr).detach()
        hr  = to_var(test_hr).detach()

        # forward
        outputs = model(lr, hr)
        out = _pick_out_like_ref(outputs, ref)

        # metrics
        ref_np = ref.detach().cpu().numpy()
        out_np = out.detach().cpu().numpy()

        rmse  = calc_rmse(ref_np, out_np)
        psnr  = calc_psnr(ref_np, out_np)
        ergas = calc_ergas(ref_np, out_np)
        sam   = calc_sam(ref_np, out_np)

        with open('AWD-NET.txt', 'a', encoding='utf-8') as f:
            f.write(f"{epoch},{rmse},{psnr},{ergas},{sam},\n")

    # ===============================
    # ✅ 可视化保存（开关控制）
    # ===============================
    do_save = bool(SAVE_VIS) and (not SAVE_VIS_ONLY_LAST or (epoch >= n_epochs - 1))
    if do_save:
        try:
            os.makedirs('./figs', exist_ok=True)

            n_bands = int(ref_np.shape[1])
            r_idx, g_idx, b_idx = _pick_rgb_indices(n_bands)

            ref_chw = ref_np[0].astype(np.float32)  # [C,H,W]
            out_chw = out_np[0].astype(np.float32)

            # pseudoRGB with shared stretch
            vmin, vmax = _compute_shared_stretch_params(ref_chw, r_idx, g_idx, b_idx, p_low=1.0, p_high=99.0)
            ref_rgb = _cube_to_rgb_uint8_shared(ref_chw, r_idx, g_idx, b_idx, vmin, vmax)
            out_rgb = _cube_to_rgb_uint8_shared(out_chw, r_idx, g_idx, b_idx, vmin, vmax)

            cv2.imwrite(f'./figs/epoch{epoch:04d}_GT_pseudoRGB.png', ref_rgb)
            cv2.imwrite(f'./figs/epoch{epoch:04d}_SR_pseudoRGB_{arch}.png', out_rgb)

            # residual
            err = _mean_residual_map(ref_chw, out_chw)  # [H,W]
            err01, vmax_e = _normalize_residual(err, ref_chw)

            if epoch in (0, 1) or (epoch % 50 == 0):
                gt_range = float(ref_chw.max() - ref_chw.min())
                print(f"[debug] mode={RES_NORM_MODE}  gt_range={gt_range:.6f}  "
                      f"err_p{PERCENTILE}={np.percentile(err,PERCENTILE):.6f}  "
                      f"fixed_vmax={FIX_RATIO*gt_range:.6f}  vmax_e={vmax_e:.6f}")

            # gray residual
            err_u8 = (err01 * 255.0).round().astype(np.uint8)
            cv2.imwrite(f'./figs/epoch{epoch:04d}_ResidualMeanAbsGray_{arch}.png', err_u8)

            # color residual
            err_color = _apply_colormap_to_01(err01, ERROR_CMAP)
            cv2.imwrite(f'./figs/epoch{epoch:04d}_ResidualMeanAbsColor_{arch}_{ERROR_CMAP}.png', err_color)

            # GT vs GT check
            DEBUG_GT_SELF = True
            if DEBUG_GT_SELF:
                err_gt = _mean_residual_map(ref_chw, ref_chw)
                print("err_gt min/max/mean:", float(err_gt.min()), float(err_gt.max()), float(err_gt.mean()))
                err_gt_01 = np.zeros_like(err_gt, dtype=np.float32)
                err_gt_color = _apply_colormap_to_01(err_gt_01, ERROR_CMAP)
                cv2.imwrite(f'./figs/epoch{epoch:04d}_Residual_GT_vs_GT.png', err_gt_color)

            # save mat
            try:
                from scipy.io import savemat
                savemat(f'./figs/epoch{epoch:04d}_SR_vs_GT_{arch}.mat', {
                    'GT_HSI': ref_chw,
                    'SR_HSI': out_chw,
                    'RGB_idx_0based': np.array([r_idx, g_idx, b_idx], dtype=np.int32),
                    'stretch_vmin_vmax': np.array([vmin, vmax], dtype=np.float32),

                    'ResidualMeanAbs': err.astype(np.float32),
                    'ResidualNorm01': err01.astype(np.float32),
                    'ResidualNormVmax': np.array([vmax_e], np.float32),
                    'ResidualCmap': np.array([ERROR_CMAP], dtype=object),

                    'ResidualNormMode': np.array([RES_NORM_MODE], dtype=object),
                    'ResidualFixedRatio': np.array([FIX_RATIO], np.float32),
                    'ResidualPercentile': np.array([PERCENTILE], np.float32),
                })
            except Exception as e:
                print(f"[warn] 保存.mat失败：{e}")

        except Exception as e:
            print(f"[warn] 保存可视化失败：{e}")

    return psnr