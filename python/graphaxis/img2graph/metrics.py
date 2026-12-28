"""Vectorized perceptual metrics and color space transforms (sRGB, Lab, OKLCH)."""

from __future__ import annotations

import math

import numpy as np


def _to_rgb01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    out = arr.astype(np.float32)
    return np.nan_to_num(np.clip(out, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)


def srgb_to_linear_array(rgb01: np.ndarray) -> np.ndarray:
    return np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb_array(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def rgb_to_lab_array(img: np.ndarray) -> np.ndarray:
    """Convert sRGB image [..., 3] to CIE Lab (D65)."""
    lin = srgb_to_linear_array(_to_rgb01(img))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    l_ch = 116.0 * fy - 16.0
    a_ch = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([l_ch, a_ch, b_ch], axis=-1).astype(np.float32)


def rgb_to_oklch_array(img: np.ndarray) -> np.ndarray:
    """Convert sRGB [..., 3] -> OKLCH (L in [0,1], C in [0,~0.4], H in [0, 360))."""
    lin = srgb_to_linear_array(_to_rgb01(img))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l_ = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_ = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_ = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l3 = np.cbrt(np.maximum(l_, 0.0))
    m3 = np.cbrt(np.maximum(m_, 0.0))
    s3 = np.cbrt(np.maximum(s_, 0.0))

    L = 0.2104542553 * l3 + 0.7936177850 * m3 - 0.0040720468 * s3
    a = 1.9779984951 * l3 - 2.4285922050 * m3 + 0.4505937099 * s3
    bv = 0.0259040371 * l3 + 0.7827717662 * m3 - 0.8086757660 * s3

    C = np.hypot(a, bv)
    H = np.degrees(np.arctan2(bv, a)) % 360.0
    return np.stack([L, C, H], axis=-1).astype(np.float32)


def oklch_to_rgb_array(oklch: np.ndarray) -> np.ndarray:
    """Convert OKLCH (L, C, H_deg) -> sRGB [0, 1]."""
    L = oklch[..., 0]
    C = np.maximum(oklch[..., 1], 0.0)
    H = np.radians(oklch[..., 2])
    a = C * np.cos(H)
    bv = C * np.sin(H)

    l_ = L + 0.3963377774 * a + 0.2158037573 * bv
    m_ = L - 0.1055613458 * a - 0.0638541728 * bv
    s_ = L - 0.0894841775 * a - 1.2914855480 * bv

    l3, m3, s3 = l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_
    r = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
    g = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
    b = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3

    return linear_to_srgb_array(np.stack([r, g, b], axis=-1))


def compute_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    a = _to_rgb01(img_a)
    b = _to_rgb01(img_b)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-10:
        return 100.0
    return round(10.0 * math.log10(1.0 / mse), 3)


def compute_mean_delta_e(img_a: np.ndarray, img_b: np.ndarray) -> float:
    lab_a = rgb_to_lab_array(img_a)
    lab_b = rgb_to_lab_array(img_b)
    de = np.sqrt(np.sum((lab_a - lab_b) ** 2, axis=-1))
    return round(float(np.mean(de)), 3)


def _box_blur_gray(arr: np.ndarray, radius: int = 3) -> np.ndarray:
    """Fast separable integral-image box filter for windowed SSIM."""
    k = 2 * radius + 1
    p = np.pad(arr, ((radius, radius), (radius, radius)), mode="reflect")
    # Horizontal
    cs = np.cumsum(np.pad(p, ((0, 0), (1, 0)), mode="constant"), axis=1)
    hz = (cs[:, k:] - cs[:, :-k]) / k
    # Vertical
    cs2 = np.cumsum(np.pad(hz, ((1, 0), (0, 0)), mode="constant"), axis=0)
    return (cs2[k:, :] - cs2[:-k, :]) / k


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray, radius: int = 3) -> float:
    """Pure-NumPy luminance windowed SSIM in [-1, 1] (typically [0, 1])."""
    a = _to_rgb01(img_a)
    b = _to_rgb01(img_b)
    if a.shape != b.shape:
        raise ValueError(f"SSIM shape mismatch: {a.shape} vs {b.shape}")
    ga = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    gb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]

    h, w = ga.shape
    if min(h, w) < 2:
        mse = float(np.mean((ga - gb) ** 2))
        return 1.0 if mse <= 1e-10 else round(max(0.0, 1.0 - mse), 4)
    r = min(radius, max(1, min(h, w) // 8))
    c1 = 0.01**2
    c2 = 0.03**2

    mu_x = _box_blur_gray(ga, r)
    mu_y = _box_blur_gray(gb, r)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = np.maximum(_box_blur_gray(ga * ga, r) - mu_x2, 0.0)
    sig_y2 = np.maximum(_box_blur_gray(gb * gb, r) - mu_y2, 0.0)
    sig_xy = _box_blur_gray(ga * gb, r) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return round(float(np.mean(num / np.maximum(den, 1e-8))), 4)
