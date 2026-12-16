"""Two-stage document augmentation pipeline: Stage 1 Augraphy (physics) + Stage 2 Albumentations (camera/geometry)."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
import augraphy as ag
import cv2
import numpy as np

from .config import ARROW_CLASS_ID
from .tikz_renderer import DetectedObject, RenderedPage


@dataclass
class AugmentationResult:
    image_bgr: np.ndarray
    width: int
    height: int
    objects: List[DetectedObject]
    node_bboxes: Dict[str, List[float]]
    edge_segments: Dict[str, Dict[str, Any]]
    tier: str
    applied_effects: List[str]


def _ensure_bgr_same_shape(img: np.ndarray, ref_shape: Tuple[int, int, int]) -> np.ndarray:
    """Guarantees 3-channel uint8 BGR output matching ref_shape (H, W, 3)."""
    if img is None:
        return np.full(ref_shape, 255, dtype=np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.shape[:2] != ref_shape[:2]:
        img = cv2.resize(img, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(img, 0, 255).astype(np.uint8)


def _apply_photometric_ink_fade(img_bgr: np.ndarray, rng: random.Random, tone: str = "sepia") -> np.ndarray:
    """Fades black ink realistically toward archival brown/sepia or faded gray without warping pixels."""
    img_f = img_bgr.astype(np.float32) / 255.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Darkness mask: 1 on black ink, 0 on white paper
    ink_mask = np.clip((0.88 - gray) / 0.88, 0.0, 1.0)[..., None]

    if tone == "sepia":
        # BGR warm archival dark brown (stays crisp and readable for OCR)
        target_bgr = np.array([rng.uniform(36, 62), rng.uniform(52, 82), rng.uniform(78, 118)], dtype=np.float32) / 255.0
    else:
        # Faded charcoal/slate gray
        val = rng.uniform(55, 108) / 255.0
        target_bgr = np.array([val, val, val], dtype=np.float32)

    strength = rng.uniform(0.38, 0.65)
    faded = img_f * (1.0 - ink_mask * strength) + target_bgr * (ink_mask * strength)
    return np.clip(faded * 255.0, 0, 255).astype(np.uint8)


def _apply_nonwarping_fold_crease(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Synthesizes realistic horizontal/vertical paper fold crease shadows WITHOUT geometric pixel warping,
    keeping YOLO-Pose keypoints 100% aligned prior to Stage 2 tracked geometric transforms.
    """
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)
    is_horizontal = rng.random() < 0.72
    if is_horizontal:
        pos = int(rng.uniform(0.28, 0.72) * h)
        band = max(14, int(rng.uniform(0.018, 0.042) * h))
        ys = np.arange(h, dtype=np.float32)
        dist = ys - pos
        shadow = 1.0 - rng.uniform(0.10, 0.22) * np.exp(-0.5 * (dist / (band * 0.45)) ** 2)
        highlight = 1.0 + rng.uniform(0.02, 0.05) * np.exp(-0.5 * ((dist - band * 0.55) / (band * 0.35)) ** 2)
        factor = (shadow * highlight)[:, None, None]
    else:
        pos = int(rng.uniform(0.28, 0.72) * w)
        band = max(14, int(rng.uniform(0.018, 0.042) * w))
        xs = np.arange(w, dtype=np.float32)
        dist = xs - pos
        shadow = 1.0 - rng.uniform(0.10, 0.22) * np.exp(-0.5 * (dist / (band * 0.45)) ** 2)
        highlight = 1.0 + rng.uniform(0.02, 0.05) * np.exp(-0.5 * ((dist - band * 0.55) / (band * 0.35)) ** 2)
        factor = (shadow * highlight)[None, :, None]
    out = np.clip(out * factor, 0, 255).astype(np.uint8)
    return out


def _run_stage1_augraphy(
    img_bgr: np.ndarray,
    tier: str,
    rng: random.Random,
    preset: Optional[str] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Stage 1 (Augraphy): Document physics — Ink, Paper, Post phases.
    Strictly preserves (H, W) with zero untracked spatial warping.
    """
    ref_shape = img_bgr.shape
    cur = img_bgr.copy()
    effects: List[str] = []

    if tier == "clean":
        return cur, effects

    # Seed numpy/random inside augraphy calls deterministically via rng
    np_seed = rng.randint(0, 2**31 - 1)
    np.random.seed(np_seed)

    def _safe_apply(name: str, aug_obj: Any) -> None:
        nonlocal cur
        try:
            res = aug_obj(cur.copy())
            cur = _ensure_bgr_same_shape(res, ref_shape)
            effects.append(f"augraphy:{name}")
        except Exception:
            pass

    if preset == "scan_yellow":
        _safe_apply("ColorPaper", ag.ColorPaper(hue_range=(24, 38), saturation_range=(18, 36), p=1.0))
        _safe_apply("NoiseTexturize", ag.NoiseTexturize(sigma_range=(3, 7), turbulence_range=(2, 4), p=1.0))
        _safe_apply("SubtleNoise", ag.SubtleNoise(subtle_range=8, p=1.0))
        return cur, effects

    if preset == "faded_gray":
        _safe_apply("InkColorSwap", ag.InkColorSwap(ink_swap_color=(70, 70, 70), ink_swap_sequence_number_range=(3, 6), p=1.0))
        cur = _apply_photometric_ink_fade(cur, rng, tone="gray")
        effects.append("ink:FadedGray")
        _safe_apply("Letterpress", ag.Letterpress(n_samples=(80, 180), n_clusters=(80, 180), std_range=(1500, 3000), value_range=(155, 205), blur=1, p=1.0))
        _safe_apply("ColorPaper", ag.ColorPaper(hue_range=(26, 42), saturation_range=(12, 26), p=1.0))
        return cur, effects

    if preset == "hard_sepia_shadow":
        _safe_apply("InkColorSwap", ag.InkColorSwap(ink_swap_color=(36, 52, 82), ink_swap_sequence_number_range=(3, 6), p=1.0))
        cur = _apply_photometric_ink_fade(cur, rng, tone="sepia")
        effects.append("ink:ArchivalSepia")
        _safe_apply("ColorPaper", ag.ColorPaper(hue_range=(22, 34), saturation_range=(22, 38), p=1.0))
        _safe_apply("BrightnessTexturize", ag.BrightnessTexturize(texturize_range=(0.88, 0.98), deviation=0.05, p=1.0))
        _safe_apply("BleedThrough", ag.BleedThrough(intensity_range=(0.08, 0.16), color_range=(50, 140), ksize=(15, 15), sigmaX=1, alpha=0.12, offsets=(18, 18), p=1.0))
        _safe_apply("ShadowCast", ag.ShadowCast(shadow_opacity_range=(0.16, 0.30), shadow_blur_kernel_range=(101, 201), p=1.0))
        cur = _apply_nonwarping_fold_crease(cur, rng)
        effects.append("post:FoldCreaseShadow")
        return cur, effects

    if preset == "hard_photocopy":
        _safe_apply("InkBleed", ag.InkBleed(intensity_range=(0.25, 0.45), kernel_size=(3, 3), severity=(0.2, 0.35), p=1.0))
        _safe_apply("ColorPaper", ag.ColorPaper(hue_range=(28, 44), saturation_range=(10, 24), p=1.0))
        _safe_apply("BadPhotoCopy", ag.BadPhotoCopy(noise_iteration=(1, 1), noise_size=(1, 2), noise_value=(45, 115), noise_sparsity=(0.2, 0.5), noise_concentration=(0.1, 0.35), blur_noise=1, p=1.0))
        cur = _apply_nonwarping_fold_crease(cur, rng)
        effects.append("post:FoldCreaseShadow")
        _safe_apply("SubtleNoise", ag.SubtleNoise(subtle_range=12, p=1.0))
        return cur, effects

    if preset == "lighting_only":
        _safe_apply("LightingGradient", ag.LightingGradient(max_brightness=255, min_brightness=175, mode="gaussian", p=1.0))
        _safe_apply("SubtleNoise", ag.SubtleNoise(subtle_range=7, p=1.0))
        return cur, effects

    # General randomized Stage 1 selection
    if tier == "moderate":
        # Pick 1-2 moderate document physics effects
        pool = ["color_paper", "ink_fade", "lighting", "letterpress", "subtle_noise", "bleed_light"]
        chosen = rng.sample(pool, k=rng.randint(1, 2))
        for item in chosen:
            if item == "color_paper":
                _safe_apply("ColorPaper", ag.ColorPaper(hue_range=(24, 42), saturation_range=(12, 30), p=1.0))
                if rng.random() < 0.5:
                    _safe_apply("NoiseTexturize", ag.NoiseTexturize(sigma_range=(3, 6), turbulence_range=(2, 4), p=1.0))
            elif item == "ink_fade":
                tone = "sepia" if rng.random() < 0.5 else "gray"
                cur = _apply_photometric_ink_fade(cur, rng, tone=tone)
                effects.append(f"ink:{tone}")
            elif item == "lighting":
                _safe_apply("LightingGradient", ag.LightingGradient(max_brightness=255, min_brightness=180, mode="gaussian", p=1.0))
            elif item == "letterpress":
                _safe_apply("Letterpress", ag.Letterpress(n_samples=(120, 280), n_clusters=(120, 280), std_range=(1500, 3500), value_range=(190, 240), blur=1, p=1.0))
            elif item == "subtle_noise":
                _safe_apply("SubtleNoise", ag.SubtleNoise(subtle_range=9, p=1.0))
            elif item == "bleed_light":
                _safe_apply("BleedThrough", ag.BleedThrough(intensity_range=(0.08, 0.18), color_range=(60, 160), ksize=(15, 15), sigmaX=1, alpha=0.14, offsets=(16, 16), p=1.0))
    else:  # tier == "hard"
        # Ink phase (high chance)
        if rng.random() < 0.70:
            tone = "sepia" if rng.random() < 0.55 else "gray"
            if rng.random() < 0.45:
                _safe_apply("InkColorSwap", ag.InkColorSwap(ink_swap_color=(38, 54, 84) if tone == "sepia" else (65, 65, 65), ink_swap_sequence_number_range=(3, 6), p=1.0))
            cur = _apply_photometric_ink_fade(cur, rng, tone=tone)
            effects.append(f"ink:{tone}")
        if rng.random() < 0.40:
            _safe_apply("InkBleed", ag.InkBleed(intensity_range=(0.20, 0.40), kernel_size=(3, 3), severity=(0.18, 0.30), p=1.0))
        elif rng.random() < 0.45:
            _safe_apply("Letterpress", ag.Letterpress(n_samples=(90, 220), n_clusters=(90, 220), std_range=(1500, 3200), value_range=(155, 210), blur=1, p=1.0))

        # Paper phase
        if rng.random() < 0.85:
            _safe_apply("ColorPaper", ag.ColorPaper(hue_range=(20, 40), saturation_range=(18, 44), p=1.0))
        if rng.random() < 0.60:
            _safe_apply("BrightnessTexturize", ag.BrightnessTexturize(texturize_range=(0.86, 0.98), deviation=0.06, p=1.0))
        elif rng.random() < 0.50:
            _safe_apply("NoiseTexturize", ag.NoiseTexturize(sigma_range=(3, 8), turbulence_range=(2, 5), p=1.0))

        # Post phase (pick 2-3 effects)
        post_pool = ["lighting", "shadow", "photocopy", "bleed", "fold_shadow", "subtle_noise"]
        for item in rng.sample(post_pool, k=rng.randint(2, 3)):
            if item == "lighting":
                _safe_apply("LightingGradient", ag.LightingGradient(max_brightness=255, min_brightness=155, mode="gaussian", p=1.0))
            elif item == "shadow":
                _safe_apply("ShadowCast", ag.ShadowCast(shadow_opacity_range=(0.20, 0.42), shadow_blur_kernel_range=(101, 221), p=1.0))
            elif item == "photocopy":
                _safe_apply("BadPhotoCopy", ag.BadPhotoCopy(noise_iteration=(1, 1), noise_size=(1, 2), noise_value=(45, 120), noise_sparsity=(0.2, 0.5), noise_concentration=(0.1, 0.35), blur_noise=1, p=1.0))
            elif item == "bleed":
                _safe_apply("BleedThrough", ag.BleedThrough(intensity_range=(0.12, 0.26), color_range=(40, 150), ksize=(15, 15), sigmaX=1, alpha=0.18, offsets=(18, 18), p=1.0))
            elif item == "fold_shadow":
                cur = _apply_nonwarping_fold_crease(cur, rng)
                effects.append("post:FoldCreaseShadow")
            elif item == "subtle_noise":
                _safe_apply("SubtleNoise", ag.SubtleNoise(subtle_range=12, p=1.0))

    return cur, effects


def _estimate_border_color_rgb(img_rgb: np.ndarray) -> Tuple[int, int, int]:
    """Samples the median paper color along the outer border so geometric fill matches the sheet."""
    top = img_rgb[0:6, :, :].reshape(-1, 3)
    bot = img_rgb[-6:, :, :].reshape(-1, 3)
    lft = img_rgb[:, 0:6, :].reshape(-1, 3)
    rgt = img_rgb[:, -6:, :].reshape(-1, 3)
    border = np.concatenate([top, bot, lft, rgt], axis=0)
    med = np.median(border, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _pack_objects_as_keypoints(
    objects: List[DetectedObject],
    w: int,
    h: int,
) -> Tuple[List[Tuple[float, float]], List[Dict[str, Any]]]:
    """
    Packs every object's exact geometry into pixel (x, y) keypoints for synchronous Albumentations transform:
      - Non-arrow objects: 4 bbox corners -> tight AABB after Perspective/Affine
      - Arrow objects: ALL orthogonal polyline vertices [p0 (=tail), p1, ..., pk (=head)] ->
        exact tight AABB around the warped arrow path + exact warped tail/head!
    """
    kpts: List[Tuple[float, float]] = []
    meta: List[Dict[str, Any]] = []

    for obj in objects:
        start_idx = len(kpts)
        if obj.class_id == ARROW_CLASS_ID and obj.polyline and len(obj.polyline) >= 2:
            for nx, ny in obj.polyline:
                kpts.append((float(nx * w), float(ny * h)))
            pad_px = max(4.5, 0.5 * (obj.pad_norm_x * w + obj.pad_norm_y * h))
            meta.append({
                "kind": "arrow",
                "obj": obj,
                "start": start_idx,
                "count": len(obj.polyline),
                "pad_px": pad_px,
            })
        else:
            x1 = (obj.xc - obj.w * 0.5) * w
            y1 = (obj.yc - obj.h * 0.5) * h
            x2 = (obj.xc + obj.w * 0.5) * w
            y2 = (obj.yc + obj.h * 0.5) * h
            kpts.extend([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
            meta.append({
                "kind": "box",
                "obj": obj,
                "start": start_idx,
                "count": 4,
            })

    return kpts, meta


def _unpack_keypoints_to_objects(
    transformed_kpts: List[Tuple[float, float]],
    meta: List[Dict[str, Any]],
    new_w: int,
    new_h: int,
) -> Tuple[bool, List[DetectedObject], Dict[str, List[float]], Dict[str, Dict[str, Any]]]:
    """
    Reconstructs normalized DetectedObject list from transformed pixel keypoints and checks
    strict in-frame containment (no clipped blocks or out-of-frame keypoints!).
    """
    new_objs: List[DetectedObject] = []
    node_bboxes: Dict[str, List[float]] = {}
    edge_segments: Dict[str, Dict[str, Any]] = {}

    for m in meta:
        orig: DetectedObject = m["obj"]
        pts = transformed_kpts[m["start"] : m["start"] + m["count"]]
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]

        # Strict containment check: reject if any keypoint escaped frame by > 1 px
        if min(xs) < -1.0 or max(xs) > new_w + 1.0 or min(ys) < -1.0 or max(ys) > new_h + 1.0:
            return False, [], {}, {}

        if m["kind"] == "arrow":
            pad = m["pad_px"]
            x1 = max(0.0, min(xs) - pad)
            y1 = max(0.0, min(ys) - pad)
            x2 = min(float(new_w), max(xs) + pad)
            y2 = min(float(new_h), max(ys) + pad)
            bw = (x2 - x1) / new_w
            bh = (y2 - y1) / new_h
            xc = (x1 + x2) * 0.5 / new_w
            yc = (y1 + y2) * 0.5 / new_h

            tail_nx = max(0.0, min(1.0, xs[0] / new_w))
            tail_ny = max(0.0, min(1.0, ys[0] / new_h))
            head_nx = max(0.0, min(1.0, xs[-1] / new_w))
            head_ny = max(0.0, min(1.0, ys[-1] / new_h))

            if bw <= 1e-4 or bh <= 1e-4:
                return False, [], {}, {}

            norm_poly = [(max(0.0, min(1.0, x / new_w)), max(0.0, min(1.0, y / new_h))) for x, y in zip(xs, ys)]
            obj_new = DetectedObject(
                class_id=orig.class_id,
                class_name=orig.class_name,
                xc=xc, yc=yc, w=bw, h=bh,
                tail=(tail_nx, tail_ny),
                head=(head_nx, head_ny),
                polyline=norm_poly,
                pad_norm_x=pad / new_w,
                pad_norm_y=pad / new_h,
                ref_id=orig.ref_id,
            )
            new_objs.append(obj_new)
            edge_segments[orig.ref_id] = {
                "tail": [tail_nx, tail_ny],
                "head": [head_nx, head_ny],
            }
        else:
            x1 = max(0.0, min(xs))
            y1 = max(0.0, min(ys))
            x2 = min(float(new_w), max(xs))
            y2 = min(float(new_h), max(ys))
            bw = (x2 - x1) / new_w
            bh = (y2 - y1) / new_h
            xc = (x1 + x2) * 0.5 / new_w
            yc = (y1 + y2) * 0.5 / new_h

            if bw <= 1e-4 or bh <= 1e-4:
                return False, [], {}, {}

            obj_new = DetectedObject(
                class_id=orig.class_id,
                class_name=orig.class_name,
                xc=xc, yc=yc, w=bw, h=bh,
                tail=None, head=None, polyline=None,
                ref_id=orig.ref_id,
            )
            new_objs.append(obj_new)
            if orig.class_id <= 6:
                node_bboxes[orig.ref_id] = [xc, yc, bw, bh]

    return True, new_objs, node_bboxes, edge_segments


def _build_stage2_pipeline(
    tier: str,
    border_rgb: Tuple[int, int, int],
    rng: random.Random,
    preset: Optional[str] = None,
) -> Tuple[A.Compose, List[str]]:
    """Builds Stage 2 Albumentations camera & geometric transform pipeline."""
    transforms: List[Any] = []
    names: List[str] = []

    if preset == "scan_yellow":
        transforms.append(A.Affine(rotate=(-2.5, 2.5), fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.ImageCompression(compression_type="jpeg", quality_range=(78, 92), p=1.0))
        names.extend(["albu:Affine(+-2.5deg)", "albu:JPEG"])
    elif preset == "light_rot":
        transforms.append(A.Affine(rotate=(-4.0, 4.0), shear=(-1.5, 1.5), fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.GaussNoise(std_range=(0.012, 0.028), p=1.0))
        names.extend(["albu:Affine(+-4deg)", "albu:GaussNoise"])
    elif preset == "photo_moderate":
        transforms.append(A.Perspective(scale=(0.025, 0.045), keep_size=False, fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.ISONoise(color_shift=(0.01, 0.03), intensity=(0.08, 0.22), p=1.0))
        transforms.append(A.ImageCompression(compression_type="jpeg", quality_range=(60, 80), p=1.0))
        names.extend(["albu:Perspective", "albu:ISONoise", "albu:JPEG"])
    elif preset == "faded_gray":
        transforms.append(A.Affine(rotate=(-2.0, 2.0), fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.3, 0.7), p=1.0))
        names.extend(["albu:Affine(+-2deg)", "albu:GaussianBlur"])
    elif preset == "hard_sepia_shadow":
        transforms.append(A.Perspective(scale=(0.03, 0.055), keep_size=False, fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.Affine(rotate=(-5.5, 5.5), shear=(-2.0, 2.0), fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.GaussNoise(std_range=(0.018, 0.038), p=1.0))
        transforms.append(A.ImageCompression(compression_type="jpeg", quality_range=(45, 70), p=1.0))
        names.extend(["albu:Perspective", "albu:Affine(+-5.5deg)", "albu:GaussNoise", "albu:JPEG"])
    elif preset == "hard_camera":
        transforms.append(A.Perspective(scale=(0.04, 0.065), keep_size=False, fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.Affine(rotate=(-7.0, 7.0), shear=(-2.5, 2.5), fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.MotionBlur(blur_limit=(3, 5), p=1.0))
        transforms.append(A.ISONoise(color_shift=(0.015, 0.04), intensity=(0.12, 0.28), p=1.0))
        transforms.append(A.ImageCompression(compression_type="jpeg", quality_range=(42, 68), p=1.0))
        names.extend(["albu:Perspective", "albu:Affine(+-7deg)", "albu:MotionBlur", "albu:ISONoise", "albu:JPEG"])
    elif preset == "hard_photocopy":
        transforms.append(A.Affine(rotate=(-5.0, 5.0), fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
        transforms.append(A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.4, 0.9), p=1.0))
        transforms.append(A.ImageCompression(compression_type="jpeg", quality_range=(48, 72), p=1.0))
        names.extend(["albu:Affine(+-5deg)", "albu:GaussianBlur", "albu:JPEG"])
    elif tier == "moderate":
        if rng.random() < 0.55:
            transforms.append(A.Affine(rotate=(-4.0, 4.0), shear=(-1.5, 1.5), fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
            names.append("albu:Affine")
        elif rng.random() < 0.70:
            transforms.append(A.Perspective(scale=(0.02, 0.04), keep_size=False, fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
            names.append("albu:Perspective")
        if rng.random() < 0.55:
            if rng.random() < 0.5:
                transforms.append(A.GaussNoise(std_range=(0.01, 0.028), p=1.0))
                names.append("albu:GaussNoise")
            else:
                transforms.append(A.ISONoise(color_shift=(0.01, 0.03), intensity=(0.06, 0.18), p=1.0))
                names.append("albu:ISONoise")
        if rng.random() < 0.35:
            transforms.append(A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.3, 0.7), p=1.0))
            names.append("albu:GaussianBlur")
        if rng.random() < 0.65:
            transforms.append(A.ImageCompression(compression_type="jpeg", quality_range=(65, 90), p=1.0))
            names.append("albu:JPEG")
    elif tier == "hard":
        if rng.random() < 0.80:
            transforms.append(A.Perspective(scale=(0.03, 0.065), keep_size=False, fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
            names.append("albu:Perspective")
        if rng.random() < 0.85:
            transforms.append(A.Affine(rotate=(-7.5, 7.5), shear=(-2.5, 2.5), fit_output=True, border_mode=cv2.BORDER_CONSTANT, fill=border_rgb, p=1.0))
            names.append("albu:Affine")
        if rng.random() < 0.75:
            if rng.random() < 0.5:
                transforms.append(A.GaussNoise(std_range=(0.015, 0.042), p=1.0))
                names.append("albu:GaussNoise")
            else:
                transforms.append(A.ISONoise(color_shift=(0.015, 0.045), intensity=(0.10, 0.28), p=1.0))
                names.append("albu:ISONoise")
        if rng.random() < 0.60:
            if rng.random() < 0.55:
                transforms.append(A.GaussianBlur(blur_limit=(3, 5), sigma_limit=(0.4, 1.1), p=1.0))
                names.append("albu:GaussianBlur")
            else:
                transforms.append(A.MotionBlur(blur_limit=(3, 5), p=1.0))
                names.append("albu:MotionBlur")
        if rng.random() < 0.85:
            transforms.append(A.ImageCompression(compression_type="jpeg", quality_range=(40, 72), p=1.0))
            names.append("albu:JPEG")

    compose = A.Compose(
        transforms,
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )
    return compose, names


def augment_rendered_page(
    rendered: RenderedPage,
    tier: str,
    rng: random.Random,
    *,
    preset: Optional[str] = None,
) -> AugmentationResult:
    """
    Applies the two-stage augmentation pipeline (Augraphy -> Albumentations) to a full page
    with synchronous exact recalculation of all 9-class bboxes and arrow tail/head keypoints.
    """
    if tier == "clean":
        return AugmentationResult(
            image_bgr=rendered.image_bgr.copy(),
            width=rendered.width,
            height=rendered.height,
            objects=copy.deepcopy(rendered.objects),
            node_bboxes=copy.deepcopy(rendered.node_bboxes),
            edge_segments=copy.deepcopy(rendered.edge_segments),
            tier="clean",
            applied_effects=[],
        )

    # Stage 1: Augraphy (document physics, same shape, zero spatial warp)
    img_s1_bgr, s1_effects = _run_stage1_augraphy(rendered.image_bgr, tier=tier, rng=rng, preset=preset)
    img_s1_rgb = cv2.cvtColor(img_s1_bgr, cv2.COLOR_BGR2RGB)
    border_rgb = _estimate_border_color_rgb(img_s1_rgb)

    h0, w0 = img_s1_rgb.shape[:2]
    kpts_in, meta = _pack_objects_as_keypoints(rendered.objects, w0, h0)

    # Stage 2: Albumentations (camera + geometric with retry safety guard)
    for attempt in range(5):
        pipe, s2_effects = _build_stage2_pipeline(tier, border_rgb, rng, preset=(preset if attempt == 0 else None))
        # Seed Albumentations deterministically via rng
        a_seed = rng.randint(0, 2**31 - 1)
        pipe.set_random_seed(a_seed)
        res = pipe(image=img_s1_rgb, keypoints=kpts_in)
        aug_rgb = res["image"]
        aug_kpts = res["keypoints"]
        new_h, new_w = aug_rgb.shape[:2]

        ok, new_objs, new_nb, new_es = _unpack_keypoints_to_objects(aug_kpts, meta, new_w, new_h)
        if ok:
            aug_bgr = cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2BGR)
            return AugmentationResult(
                image_bgr=aug_bgr,
                width=new_w,
                height=new_h,
                objects=new_objs,
                node_bboxes=new_nb,
                edge_segments=new_es,
                tier=tier,
                applied_effects=s1_effects + s2_effects,
            )

    # Safe fallback: Stage 1 photometric output only (guaranteed 100% valid geometry)
    return AugmentationResult(
        image_bgr=img_s1_bgr,
        width=rendered.width,
        height=rendered.height,
        objects=copy.deepcopy(rendered.objects),
        node_bboxes=copy.deepcopy(rendered.node_bboxes),
        edge_segments=copy.deepcopy(rendered.edge_segments),
        tier=tier,
        applied_effects=s1_effects,
    )
