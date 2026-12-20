
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import tqdm


@dataclass
class Params:
    iter_num: int = 10
    lambda_grad: float = 4e-3
    lambda_tv: float = 1e-3
    lambda_l0: float = 2e-3
    weight_ring: float = 1.0
    motion: int = 1
    fast: int = 1
    kernel_size: int = 35
    auto_size: Optional[int] = None


def ensure_odd(n: int) -> int:
    n = int(math.ceil(n))
    return n if n % 2 == 1 else n + 1


def _next_fast_len(n: int) -> int:
    
    n = max(1, int(n))

    def is_fast(v: int) -> bool:
        for factor in (2, 3, 5):
            while v % factor == 0:
                v //= factor
        return v == 1

    while not is_fast(n):
        n += 1
    return n


def opt_fft_size(shape) -> Tuple[int, int]:
    return tuple(_next_fast_len(int(v)) for v in shape)








_TORCH_EPS = torch.finfo(torch.float64).eps
_DST_MATRIX_CACHE: Dict[Tuple[str, str, int], torch.Tensor] = {}


def _work_dtype(device: torch.device, requested: Optional[torch.dtype] = None) -> torch.dtype:
    if requested in (torch.float64, torch.float32):
        return requested
    
    
    return torch.float64


def _as_float(x: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if not torch.is_tensor(x):
        raise TypeError("expected torch.Tensor")
    return x.to(dtype=_work_dtype(x.device, dtype))


def rgb2gray_float(img: torch.Tensor) -> torch.Tensor:
    
    img = _as_float(img)
    if img.dim() == 2:
        return img
    if img.dim() != 3:
        raise ValueError(f"img must have shape [H,W] or [H,W,C], got {tuple(img.shape)}")
    if img.shape[-1] == 1:
        return img[..., 0]
    img = img[..., :3].clamp(0.0, 1.0)
    coeff = torch.tensor([0.2125, 0.7154, 0.0721], device=img.device, dtype=img.dtype)
    return (img * coeff).sum(dim=-1)


def mat2gray(x: torch.Tensor) -> torch.Tensor:
    x = _as_float(x)
    finite = torch.isfinite(x)
    if not bool(finite.any()):
        return torch.zeros_like(x)
    vals = x[finite]
    mn = vals.min()
    mx = vals.max()
    if not bool((mx > mn).detach().item()):
        return torch.zeros_like(x)
    return (x - mn) / (mx - mn)


def stretch(x: torch.Tensor) -> torch.Tensor:
    return mat2gray(x)


def _bilinear_sample2d(img: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    
    h, w = img.shape
    x0 = torch.floor(x).long()
    y0 = torch.floor(y).long()
    x1 = x0 + 1
    y1 = y0 + 1

    def gather(xx: torch.Tensor, yy: torch.Tensor) -> torch.Tensor:
        mask = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        xx_c = xx.clamp(0, w - 1)
        yy_c = yy.clamp(0, h - 1)
        val = img[yy_c, xx_c]
        return torch.where(mask, val, torch.zeros_like(val))

    Ia = gather(x0, y0)
    Ib = gather(x0, y1)
    Ic = gather(x1, y0)
    Id = gather(x1, y1)
    x0f = x0.to(dtype=img.dtype)
    y0f = y0.to(dtype=img.dtype)
    wa = (x1.to(dtype=img.dtype) - x) * (y1.to(dtype=img.dtype) - y)
    wb = (x1.to(dtype=img.dtype) - x) * (y - y0f)
    wc = (x - x0f) * (y1.to(dtype=img.dtype) - y)
    wd = (x - x0f) * (y - y0f)
    return Ia * wa + Ib * wb + Ic * wc + Id * wd


def _rotate_image_bilinear(img: torch.Tensor, angle_deg: float) -> torch.Tensor:
    h, w = img.shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    yy, xx = torch.meshgrid(
        torch.arange(h, device=img.device, dtype=img.dtype),
        torch.arange(w, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    theta = torch.tensor(float(angle_deg) * math.pi / 180.0, device=img.device, dtype=img.dtype)
    ct = torch.cos(theta)
    st = torch.sin(theta)
    
    x = xx - cx
    y = yy - cy
    src_x = ct * x + st * y + cx
    src_y = -st * x + ct * y + cy
    return _bilinear_sample2d(img, src_x, src_y)


def fspecial_motion(length: float, angle_deg: float, size: Optional[int] = None,
                    device: Optional[torch.device] = None,
                    dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _work_dtype(device, dtype)
    length_i = max(1, int(round(float(length))))
    if size is None:
        size = ensure_odd(max(3, length_i))
    else:
        size = ensure_odd(size)
    k = torch.zeros((size, size), device=device, dtype=dtype)
    c = size // 2
    x0 = c - (length_i - 1) / 2.0
    x1 = c + (length_i - 1) / 2.0
    pts = max(length_i * 4, 8)
    xs = torch.linspace(x0, x1, pts, device=device, dtype=dtype).round().long()
    ys = torch.full_like(xs, c)
    mask = (ys >= 0) & (ys < size) & (xs >= 0) & (xs < size)
    if bool(mask.any()):
        flat_idx = ys[mask] * size + xs[mask]
        k.view(-1).scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=dtype))
    k = _rotate_image_bilinear(k, float(angle_deg))
    k = k.clamp_min(0.0)
    s = k.sum()
    if not bool((s > 0).detach().item()):
        k[c, c] = 1.0
        s = k.sum()
    return k / s


def _dst_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), str(dtype), int(n))
    m = _DST_MATRIX_CACHE.get(key)
    if m is not None:
        return m
    idx = torch.arange(1, n + 1, device=device, dtype=dtype)
    mat = torch.sin(math.pi * idx[:, None] * idx[None, :] / (n + 1)) * math.sqrt(2.0 / (n + 1))
    _DST_MATRIX_CACHE[key] = mat
    return mat


def _dst2_ortho(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    S0 = _dst_matrix(n, x.device, x.dtype)
    S1 = _dst_matrix(m, x.device, x.dtype)
    return S0 @ x @ S1.T


def _idst2_ortho(x: torch.Tensor) -> torch.Tensor:
    
    return _dst2_ortho(x)


def _solve_min_laplacian(boundary_image: torch.Tensor) -> torch.Tensor:
    boundary_image = _as_float(boundary_image).clone()
    H, W = boundary_image.shape
    if H <= 2 or W <= 2:
        return boundary_image
    boundary_image[1:-1, 1:-1] = 0
    f_bp = torch.zeros((H, W), device=boundary_image.device, dtype=boundary_image.dtype)
    f_bp[1:-1, 1:-1] = (
        -4 * boundary_image[1:-1, 1:-1]
        + boundary_image[1:-1, 2:]
        + boundary_image[1:-1, :-2]
        + boundary_image[:-2, 1:-1]
        + boundary_image[2:, 1:-1]
    )
    f2 = (-f_bp)[1:-1, 1:-1]
    f2sin = _dst2_ortho(f2)
    x, y = torch.meshgrid(
        torch.arange(1, W - 1, device=boundary_image.device, dtype=boundary_image.dtype),
        torch.arange(1, H - 1, device=boundary_image.device, dtype=boundary_image.dtype),
        indexing="xy",
    )
    denom = (2 * torch.cos(math.pi * x / (W - 1)) - 2) + (2 * torch.cos(math.pi * y / (H - 1)) - 2)
    inner = _idst2_ortho(f2sin / denom)
    out = boundary_image.clone()
    out[1:-1, 1:-1] = inner
    return out


def _pad_reflect_or_replicate(img: torch.Tensor, pad: Tuple[int, int, int, int]) -> torch.Tensor:
    if img.dim() == 2:
        x = img[None, None]
        h, w = img.shape
        mode = "reflect" if h > max(pad[2], pad[3]) and w > max(pad[0], pad[1]) else "replicate"
        return F.pad(x, pad, mode=mode)[0, 0]
    if img.dim() == 3:
        x = img.permute(2, 0, 1)[None]
        h, w = img.shape[:2]
        mode = "reflect" if h > max(pad[2], pad[3]) and w > max(pad[0], pad[1]) else "replicate"
        return F.pad(x, pad, mode=mode)[0].permute(1, 2, 0)
    raise ValueError(f"unsupported image ndim {img.dim()}")


def wrap_boundary_liu(img: torch.Tensor, target_shape: Tuple[int, int]) -> torch.Tensor:
    
    img = _as_float(img)
    h, w = img.shape[:2]
    th, tw = int(target_shape[0]), int(target_shape[1])
    if th < h or tw < w:
        raise ValueError(f"target_shape {target_shape} must be >= image shape {(h, w)}")
    if th == h and tw == w:
        return img.clone()
    H_w, W_w = th - h, tw - w
    if H_w <= 1 or W_w <= 1:
        return _pad_reflect_or_replicate(img, (0, W_w, 0, H_w))

    if img.dim() == 2:
        img3 = img[..., None]
        squeeze = True
    else:
        img3 = img
        squeeze = False
    ret = torch.zeros((th, tw, img3.shape[2]), device=img.device, dtype=img.dtype)
    alpha = 1
    for ch in range(img3.shape[2]):
        HG = img3[..., ch]
        r_A = torch.zeros((2 * alpha + H_w, w), device=img.device, dtype=img.dtype)
        r_A[:alpha, :] = HG[-alpha:, :]
        r_A[-alpha:, :] = HG[:alpha, :]
        a = torch.arange(H_w, device=img.device, dtype=img.dtype) / (H_w - 1)
        r_A[alpha:-alpha, 0] = (1 - a) * r_A[alpha - 1, 0] + a * r_A[-alpha, 0]
        r_A[alpha:-alpha, -1] = (1 - a) * r_A[alpha - 1, -1] + a * r_A[-alpha, -1]
        A = _solve_min_laplacian(r_A)

        r_B = torch.zeros((h, 2 * alpha + W_w), device=img.device, dtype=img.dtype)
        r_B[:, :alpha] = HG[:, -alpha:]
        r_B[:, -alpha:] = HG[:, :alpha]
        a = torch.arange(W_w, device=img.device, dtype=img.dtype) / (W_w - 1)
        r_B[0, alpha:-alpha] = (1 - a) * r_B[0, alpha - 1] + a * r_B[0, -alpha]
        r_B[-1, alpha:-alpha] = (1 - a) * r_B[-1, alpha - 1] + a * r_B[-1, -alpha]
        B = _solve_min_laplacian(r_B)

        r_C = torch.zeros((2 * alpha + H_w, 2 * alpha + W_w), device=img.device, dtype=img.dtype)
        r_C[:alpha, :] = B[-alpha:, :]
        r_C[-alpha:, :] = B[:alpha, :]
        r_C[:, :alpha] = A[:, -alpha:]
        r_C[:, -alpha:] = A[:, :alpha]
        C = _solve_min_laplacian(r_C)

        A = A[:H_w, :]
        B = B[:, alpha:-alpha]
        C = C[alpha:-alpha, alpha:-alpha]
        top = torch.cat([HG, B], dim=1)
        bottom = torch.cat([A, C], dim=1)
        ret[..., ch] = torch.cat([top, bottom], dim=0)
    return ret[..., 0] if squeeze else ret


def psf2otf(psf: torch.Tensor, out_shape: Tuple[int, int]) -> torch.Tensor:
    psf = _as_float(psf)
    out = torch.zeros(tuple(map(int, out_shape)), device=psf.device, dtype=psf.dtype)
    h, w = psf.shape[:2]
    out[:h, :w] = psf[:h, :w]
    out = torch.roll(out, shifts=-(h // 2), dims=0)
    out = torch.roll(out, shifts=-(w // 2), dims=1)
    return torch.fft.fft2(out)


def otf2psf(otf: torch.Tensor, psf_shape: Tuple[int, int]) -> torch.Tensor:
    psf = torch.real(torch.fft.ifft2(otf))
    ph, pw = tuple(map(int, psf_shape))
    psf = torch.roll(psf, shifts=ph // 2, dims=0)
    psf = torch.roll(psf, shifts=pw // 2, dims=1)
    return psf[:ph, :pw]


def im2auto_corr(blur: torch.Tensor, auto_size: int) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    blur = _as_float(blur)
    ff = torch.fft.fft2(blur)
    fmag = torch.abs(ff)
    fphase = ff / torch.clamp(fmag, min=_TORCH_EPS)
    p_im = torch.abs(torch.real(torch.fft.ifft2(fphase)))
    if min(p_im.shape) > 4:
        p_im_new = p_im[2:-2, 2:-2]
    else:
        p_im_new = p_im

    f_paut = torch.fft.fft2(p_im_new)
    p_aut = torch.real(torch.fft.ifft2(f_paut * torch.conj(f_paut)))
    p_aut = torch.fft.fftshift(stretch(p_aut))

    text_aut = p_aut.clone()
    vals = text_aut.reshape(-1).clamp(0.0, 1.0)
    counts = torch.histc(vals, bins=256, min=0.0, max=1.0)
    edges = torch.linspace(0.0, 1.0, 257, device=blur.device, dtype=blur.dtype)
    bins = (edges[:-1] + edges[1:]) / 2
    mask = (counts != 0) & (bins != 0)
    counts2, bins2 = counts[mask], bins[mask]
    if counts2.numel() > 0:
        mode_idx = int(torch.argmax(counts2).detach().item())
        counts_tail, bins_tail = counts2[mode_idx + 1:], bins2[mode_idx + 1:]
        if counts_tail.numel() > 0:
            small = torch.nonzero(counts_tail <= int(auto_size), as_tuple=False).flatten()
            if small.numel() > 1 and int(small[0].detach().item()) > 0:
                text_aut[text_aut <= bins_tail[int(small[0].detach().item()) - 1]] = 0
            auto_s = min(max(int(bins_tail.numel()) - 1, 0), int(auto_size))
            if auto_s > 0 and bins_tail.numel() > auto_s:
                text_aut[text_aut < bins_tail[-auto_s]] = 0

    maxv = torch.max(text_aut)
    max_mask = text_aut == maxv
    coords = torch.nonzero(max_mask, as_tuple=False)
    if coords.numel() == 0:
        a, b = int(text_aut.shape[0] // 2), int(text_aut.shape[1] // 2)
    else:
        a, b = int(coords[0, 0].detach().item()), int(coords[0, 1].detach().item())
    text_aut[max_mask] = 0
    text_aut = mat2gray(text_aut)
    text_aut[max_mask] = 1

    p_aut_new = torch.zeros_like(blur)
    text_aut_new = torch.zeros_like(blur)
    if min(blur.shape) > 4 and p_aut.shape[0] == blur.shape[0] - 4 and p_aut.shape[1] == blur.shape[1] - 4:
        p_aut_new[2:-2, 2:-2] = p_aut
        text_aut_new[2:-2, 2:-2] = text_aut
        a += 2
        b += 2
    else:
        p_aut_new[:p_aut.shape[0], :p_aut.shape[1]] = p_aut
        text_aut_new[:text_aut.shape[0], :text_aut.shape[1]] = text_aut
    return p_aut_new, text_aut_new, int(a), int(b)


def _component_labels(binary: torch.Tensor) -> torch.Tensor:
    
    binary = binary.bool()
    h, w = binary.shape
    if not bool(binary.any().detach().item()):
        return torch.zeros((h, w), device=binary.device, dtype=torch.long)
    total = h * w
    labels = torch.arange(1, total + 1, device=binary.device, dtype=torch.float64).reshape(h, w)
    inf = torch.tensor(float(total + 1), device=binary.device, dtype=torch.float64)
    cur = torch.where(binary, labels, inf)
    
    for _ in range(h + w):
        padded = F.pad((-cur)[None, None], (1, 1, 1, 1), value=float(-(total + 1)))
        neigh_min = -F.max_pool2d(padded, kernel_size=3, stride=1)[0, 0]
        new = torch.where(binary, torch.minimum(cur, neigh_min), inf)
        if bool(torch.equal(new, cur)):
            cur = new
            break
        cur = new
    return torch.where(binary, cur.long(), torch.zeros_like(cur, dtype=torch.long))


def _component_centroids(binary: torch.Tensor) -> torch.Tensor:
    labels = _component_labels(binary)
    unique = torch.unique(labels)
    unique = unique[unique != 0]
    centers = []
    yy, xx = torch.meshgrid(
        torch.arange(labels.shape[0], device=labels.device, dtype=torch.float64),
        torch.arange(labels.shape[1], device=labels.device, dtype=torch.float64),
        indexing="ij",
    )
    for lab in unique:
        m = labels == lab
        cnt = m.sum()
        if int(cnt.detach().item()) == 0:
            continue
        centers.append(torch.stack([(xx[m].mean()).to(torch.float64), (yy[m].mean()).to(torch.float64)]))
    if not centers:
        return torch.empty((0, 2), device=binary.device, dtype=torch.float64)
    return torch.stack(centers, dim=0)


def _line_from_binary_pca(binary: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    ys, xs = torch.nonzero(binary, as_tuple=True)
    if xs.numel() < 2:
        h, w = binary.shape
        dtype = torch.float64
        return (
            torch.tensor([w / 2 - 1, h / 2], device=binary.device, dtype=dtype),
            torch.tensor([w / 2 + 1, h / 2], device=binary.device, dtype=dtype),
        )
    pts = torch.stack([xs.to(torch.float64), ys.to(torch.float64)], dim=1)
    mu = pts.mean(dim=0)
    centered = pts - mu
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    proj = centered @ direction
    p1 = mu + direction * proj.min()
    p2 = mu + direction * proj.max()
    return p1, p2


def auto2motion(text_aut: torch.Tensor) -> Tuple[int, float]:
    if min(text_aut.shape) > 4:
        text_aut_max = text_aut[2:-2, 2:-2].clone()
    else:
        text_aut_max = text_aut.clone()
    text_aut_max[text_aut_max == 1] = 0
    binary = text_aut_max != 0
    centers = _component_centroids(binary)

    if centers.shape[0] == 2:
        p1, p2 = centers[0], centers[1]
    else:
        p1, p2 = _line_from_binary_pca(binary)

    vec = p2 - p1
    norm = float(torch.linalg.norm(vec).detach().cpu())
    if norm < 1:
        return 3, 0.0
    blur_angle = -math.degrees(math.atan2(float(vec[1].detach().cpu()), float(vec[0].detach().cpu())))
    blur_len = int(math.ceil(norm / 2.0))
    return max(3, blur_len), float(blur_angle)


def init_kernel(size: int, device: torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    size = ensure_odd(size)
    k = torch.zeros((size, size), device=device, dtype=dtype)
    c = size // 2
    k[c, c:min(c + 2, size)] = 0.5
    if not bool((k.sum() > 0).detach().item()):
        k[c, c] = 1.0
    return k / k.sum()


def adjust_psf_center(psf: torch.Tensor) -> torch.Tensor:
    psf = _as_float(psf)
    total = psf.sum()
    if not bool((total > 0).detach().item()):
        return psf
    y, x = torch.meshgrid(
        torch.arange(psf.shape[0], device=psf.device, dtype=psf.dtype),
        torch.arange(psf.shape[1], device=psf.device, dtype=psf.dtype),
        indexing="ij",
    )
    xc = float(((psf * x).sum() / total).detach().cpu())
    yc = float(((psf * y).sum() / total).detach().cpu())
    target_x = (psf.shape[1] - 1) / 2.0
    target_y = (psf.shape[0] - 1) / 2.0
    shift_x = round(target_x - xc)
    shift_y = round(target_y - yc)
    shifted = torch.roll(psf, shifts=(shift_y, shift_x), dims=(0, 1))
    
    if shift_y > 0:
        shifted[:shift_y, :] = 0
    elif shift_y < 0:
        shifted[shift_y:, :] = 0
    if shift_x > 0:
        shifted[:, :shift_x] = 0
    elif shift_x < 0:
        shifted[:, shift_x:] = 0
    shifted = shifted.clamp_min(0.0)
    s = shifted.sum()
    return shifted / s if bool((s > 0).detach().item()) else psf


def _conv2_valid(img: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    img = _as_float(img)
    kernel = _as_float(kernel, img.dtype).to(device=img.device)
    weight = torch.flip(kernel, dims=(0, 1)).view(1, 1, kernel.shape[0], kernel.shape[1])
    return F.conv2d(img.view(1, 1, img.shape[0], img.shape[1]), weight)[0, 0]


def threshold_pxpy_v1(latent: torch.Tensor, psf_size: int, threshold: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor, float]:
    denoised = _as_float(latent)
    if denoised.dim() == 3:
        denoised = rgb2gray_float(denoised)
    dx = torch.tensor([[-1.0, 1.0], [0.0, 0.0]], device=denoised.device, dtype=denoised.dtype)
    dy = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], device=denoised.device, dtype=denoised.dtype)
    px = _conv2_valid(denoised, dx)
    py = _conv2_valid(denoised, dy)
    pm = px * px + py * py

    b_estimate = threshold is None
    if b_estimate:
        threshold_val = 0.0
        pd = torch.atan2(py, px + _TORCH_EPS)
        pm_steps = torch.arange(0.0, 2.0000001, 0.00006, device=denoised.device, dtype=denoised.dtype)
        sectors = [
            (pd >= 0) & (pd < math.pi / 4),
            (pd >= math.pi / 4) & (pd < math.pi / 2),
            (pd >= -math.pi / 4) & (pd < 0),
            (pd >= -math.pi / 2) & (pd < -math.pi / 4),
        ]
        hists = []
        for sec in sectors:
            if bool(sec.any().detach().item()):
                hist = torch.histc(pm[sec].clamp(0.0, float(pm_steps[-1].detach().cpu())),
                                   bins=pm_steps.numel(), min=0.0, max=float(pm_steps[-1].detach().cpu()))
            else:
                hist = torch.zeros(pm_steps.numel(), device=denoised.device, dtype=denoised.dtype)
            hists.append(torch.cumsum(torch.flip(hist, dims=(0,)), dim=0))
        hist_stack = torch.stack(hists, dim=0)
        th_count = max(int(psf_size) * 20, 10)
        ok = hist_stack.min(dim=0).values >= th_count
        idx = torch.nonzero(ok, as_tuple=False).flatten()
        if idx.numel() > 0:
            t = int(idx[0].detach().item())
            threshold_val = float(pm_steps[-t - 1].detach().cpu())
        if threshold_val <= 0:
            threshold_val = float(torch.quantile(pm.reshape(-1), 0.98).detach().cpu())
        threshold = threshold_val

    m = pm < float(threshold)
    guard = 0
    while bool(torch.all(m).detach().item()) and float(threshold) > 0 and guard < 20:
        threshold = float(threshold) * 0.81
        m = pm < float(threshold)
        guard += 1
    px = px.clone(); py = py.clone()
    px[m] = 0
    py[m] = 0
    if not b_estimate:
        threshold = float(threshold) / 1.1
    return px, py, float(threshold)


def l0_restoration(im: torch.Tensor, kernel: torch.Tensor, lam: float, kappa: float = 2.0) -> torch.Tensor:
    im = _as_float(im)
    kernel = _as_float(kernel, im.dtype).to(device=im.device)
    h0, w0 = im.shape[:2]
    target = opt_fft_size((h0 + kernel.shape[0] - 1, w0 + kernel.shape[1] - 1))
    im_pad = wrap_boundary_liu(im, target)
    if im_pad.dim() == 2:
        im_pad = im_pad[..., None]
        squeeze = True
    else:
        squeeze = False

    S = im_pad.clone()
    betamax = 1e5
    fx = torch.tensor([[1.0, -1.0]], device=im.device, dtype=im.dtype)
    fy = torch.tensor([[1.0], [-1.0]], device=im.device, dtype=im.dtype)
    N, M, D = S.shape
    otfFx = psf2otf(fx, (N, M))
    otfFy = psf2otf(fy, (N, M))
    KER = psf2otf(kernel, (N, M))
    den_ker = torch.abs(KER) ** 2
    den_grad = torch.abs(otfFx) ** 2 + torch.abs(otfFy) ** 2
    KER = KER[..., None]
    den_ker = den_ker[..., None]
    den_grad = den_grad[..., None]
    normin1 = torch.conj(KER) * torch.fft.fft2(S, dim=(0, 1))

    beta = max(2.0 * float(lam), 1e-8)
    while beta < betamax:
        denom = den_ker + beta * den_grad
        h = torch.cat([torch.diff(S, dim=1), S[:, :1, :] - S[:, -1:, :]], dim=1)
        v = torch.cat([torch.diff(S, dim=0), S[:1, :, :] - S[-1:, :, :]], dim=0)
        if D == 1:
            t = (h * h + v * v) < (float(lam) / beta)
        else:
            t2 = torch.sum(h * h + v * v, dim=2, keepdim=True) < (float(lam) / beta)
            t = t2.repeat(1, 1, D)
        h = h.masked_fill(t, 0.0)
        v = v.masked_fill(t, 0.0)
        normin2 = torch.cat([h[:, -1:, :] - h[:, :1, :], -torch.diff(h, dim=1)], dim=1)
        normin2 = normin2 + torch.cat([v[-1:, :, :] - v[:1, :, :], -torch.diff(v, dim=0)], dim=0)
        FS = (normin1 + beta * torch.fft.fft2(normin2, dim=(0, 1))) / denom
        S = torch.real(torch.fft.ifft2(FS, dim=(0, 1)))
        beta *= kappa

    S = S[:h0, :w0, :]
    return S[..., 0] if squeeze else S


def conjgrad(x: torch.Tensor, b: torch.Tensor, max_it: int, tol: float, ax_func, param) -> torch.Tensor:
    x = _as_float(x).clone()
    b = _as_float(b, x.dtype).to(device=x.device)
    r = b - ax_func(x, param)
    p = r.clone()
    rsold = torch.sum(r * r)
    for _ in range(max_it):
        Ap = ax_func(p, param)
        denom = torch.sum(p * Ap)
        if abs(float(denom.detach().cpu())) < _TORCH_EPS:
            break
        alpha = rsold / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = torch.sum(r * r)
        if math.sqrt(max(float(rsnew.detach().cpu()), 0.0)) < tol:
            break
        p = r + (rsnew / torch.clamp(rsold, min=_TORCH_EPS)) * p
        rsold = rsnew
    return x


class _PSFParamT:
    def __init__(self, m, img_size, psf_size, lam):
        self.m = m
        self.img_size = img_size
        self.psf_size = psf_size
        self.lam = lam


def _compute_Ax(x: torch.Tensor, p: _PSFParamT) -> torch.Tensor:
    x_f = psf2otf(x, p.img_size)
    y = otf2psf(p.m * x_f, p.psf_size)
    return y + p.lam * x


def estimate_psf(blurred_x: torch.Tensor, blurred_y: torch.Tensor, latent_x: torch.Tensor, latent_y: torch.Tensor,
                 weight: float, psf_size: Tuple[int, int]) -> torch.Tensor:
    latent_xf = torch.fft.fft2(latent_x)
    latent_yf = torch.fft.fft2(latent_y)
    blurred_xf = torch.fft.fft2(blurred_x)
    blurred_yf = torch.fft.fft2(blurred_y)
    b_f = torch.conj(latent_xf) * blurred_xf + torch.conj(latent_yf) * blurred_yf
    b = otf2psf(b_f, psf_size)
    m = torch.conj(latent_xf) * latent_xf + torch.conj(latent_yf) * latent_yf
    p = _PSFParamT(m=m, img_size=blurred_xf.shape, psf_size=psf_size, lam=float(weight))
    psf = torch.ones(psf_size, device=blurred_x.device, dtype=blurred_x.dtype) / float(math.prod(psf_size))
    psf = conjgrad(psf, b, 20, 1e-5, _compute_Ax, p)
    psf = torch.real(psf)
    mx = psf.max() if psf.numel() else torch.tensor(0.0, device=blurred_x.device, dtype=blurred_x.dtype)
    if bool((mx > 0).detach().item()):
        psf = torch.where(psf < mx * 0.05, torch.zeros_like(psf), psf)
    psf = psf.clamp_min(0.0)
    s = psf.sum()
    if not bool((s > 0).detach().item()):
        return torch.ones(psf_size, device=blurred_x.device, dtype=blurred_x.dtype) / float(math.prod(psf_size))
    return psf / s


def _embed_kernel(k: torch.Tensor, kernel_size: int) -> torch.Tensor:
    k = _as_float(k)
    kernel_size = ensure_odd(kernel_size)
    h, w = k.shape
    if h == w == kernel_size:
        out = k.clone()
    else:
        out = torch.zeros((kernel_size, kernel_size), device=k.device, dtype=k.dtype)
        hh, ww = (h - 1) // 2, (w - 1) // 2
        c = kernel_size // 2
        y0, y1 = max(0, c - hh), min(kernel_size, c - hh + h)
        x0, x1 = max(0, c - ww), min(kernel_size, c - ww + w)
        ky0, kx0 = max(0, -(c - hh)), max(0, -(c - ww))
        out[y0:y1, x0:x1] = k[ky0:ky0 + (y1 - y0), kx0:kx0 + (x1 - x0)]
    out = adjust_psf_center(out)
    out = out.clamp_min(0.0)
    s = out.sum()
    return out / s if bool((s > 0).detach().item()) else init_kernel(kernel_size, k.device, k.dtype)


def _remove_small_components(k: torch.Tensor, min_sum: float) -> torch.Tensor:
    labels = _component_labels(k > 0)
    out = k.clone()
    unique = torch.unique(labels)
    unique = unique[unique != 0]
    for lab in unique:
        mask = labels == lab
        if float(out[mask].sum().detach().cpu()) < float(min_sum):
            out[mask] = 0
    return out


def iter_deblur(blur_B: torch.Tensor, k: torch.Tensor, lambda_grad: float, para: Params) -> Tuple[torch.Tensor, float, torch.Tensor]:
    blur_B = _as_float(blur_B)
    k = _as_float(k, blur_B.dtype).to(device=blur_B.device)
    iter_num = int(para.iter_num)
    ksize = ensure_odd(max(max(k.shape), int(para.kernel_size)))
    k = _embed_kernel(k, ksize)

    _, _, threshold = threshold_pxpy_v1(blur_B, max(k.shape))
    H, W = blur_B.shape[:2]
    blur_pad = wrap_boundary_liu(blur_B, opt_fft_size((H + k.shape[0] - 1, W + k.shape[1] - 1)))
    blur_tmp = blur_pad[:H, :W]
    dx = torch.tensor([[-1.0, 1.0], [0.0, 0.0]], device=blur_B.device, dtype=blur_B.dtype)
    dy = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], device=blur_B.device, dtype=blur_B.dtype)
    Bx = _conv2_valid(blur_tmp, dx)
    By = _conv2_valid(blur_tmp, dy)

    S = blur_B.clone()
    for _ in range(iter_num):
        S = l0_restoration(blur_B, k, lambda_grad, 2.0)
        latent_x, latent_y, threshold = threshold_pxpy_v1(S, max(k.shape), threshold)
        k = estimate_psf(Bx, By, latent_x, latent_y, 2.0, tuple(k.shape))

        k = _remove_small_components(k, 0.1)
        k = k.clamp_min(0.0)
        k = torch.where(k < 3e-4, torch.zeros_like(k), k)
        s = k.sum()
        if not bool((s > 0).detach().item()):
            k = init_kernel(ksize, blur_B.device, blur_B.dtype)
        else:
            k = k / s
        if lambda_grad != 0:
            lambda_grad = max(lambda_grad / 1.1, 1e-4)
    k = k.clamp_min(0.0)
    k = k / torch.clamp(k.sum(), min=_TORCH_EPS)
    return k, float(lambda_grad), S


def _resize_kernel(k: torch.Tensor, out_size: int) -> torch.Tensor:
    out_size = ensure_odd(out_size)
    if tuple(k.shape) == (out_size, out_size):
        out = k.clone()
    else:
        out = F.interpolate(k[None, None].float(), size=(out_size, out_size), mode="bilinear", align_corners=False)[0, 0].to(device=k.device, dtype=k.dtype)
    out = out.clamp_min(0.0)
    s = out.sum()
    return out / s if bool((s > 0).detach().item()) else init_kernel(out_size, k.device, k.dtype)


def _resize_image(img: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
    if img.dim() == 2:
        return F.interpolate(img[None, None].float(), size=shape, mode="bilinear", align_corners=False)[0, 0].to(device=img.device, dtype=img.dtype)
    x = img.permute(2, 0, 1)[None].float()
    y = F.interpolate(x, size=shape, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    return y.to(device=img.device, dtype=img.dtype)


def iter_deblur_largek(blur_B: torch.Tensor, k: torch.Tensor, lambda_grad: float, para: Params) -> Tuple[torch.Tensor, float, torch.Tensor]:
    kernel_size = ensure_odd(max(max(k.shape), int(para.kernel_size)))
    ret = math.sqrt(0.5)
    maxitr = max(int(math.floor(math.log(5 / min(kernel_size, kernel_size)) / math.log(ret))), 0)
    retv = [ret ** i for i in range(maxitr + 1)]
    sizes = [ensure_odd(math.ceil(kernel_size * r)) for r in retv]
    ks = _embed_kernel(k, kernel_size)
    S = blur_B.clone()
    for s in reversed(range(len(sizes))):
        scale = retv[s]
        size_s = sizes[s]
        ks = _resize_kernel(ks, size_s)
        if scale == 1:
            ys = blur_B
        else:
            new_shape = (max(2, int(round(blur_B.shape[0] * scale))), max(2, int(round(blur_B.shape[1] * scale))))
            ys = _resize_image(blur_B, new_shape)
        sub_para = Params(**{**para.__dict__, "kernel_size": size_s, "iter_num": max(2, int(para.iter_num))})
        ks, lambda_grad, S = iter_deblur(ys, ks, lambda_grad, sub_para)
        ks = adjust_psf_center(ks).clamp_min(0.0)
        ks = ks / torch.clamp(ks.sum(), min=_TORCH_EPS)
    return ks, float(lambda_grad), S


def soft_threshold(x: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.clamp(torch.abs(x) - float(tau), min=0.0) * torch.sign(x)


def deblurring_adm_aniso(B: torch.Tensor, k: torch.Tensor, lam: float) -> torch.Tensor:
    B = _as_float(B)
    k = _as_float(k, B.dtype).to(device=B.device)
    I = B.clone()
    beta = 1.0 / max(float(lam), 1e-8)
    beta_min = 0.001
    m, n = B.shape
    otfk = psf2otf(k, (m, n))
    nomin1 = torch.conj(otfk) * torch.fft.fft2(B)
    denom1 = torch.abs(otfk) ** 2
    fx = torch.tensor([[1.0, -1.0]], device=B.device, dtype=B.dtype)
    fy = torch.tensor([[1.0], [-1.0]], device=B.device, dtype=B.dtype)
    denom2 = torch.abs(psf2otf(fx, (m, n))) ** 2 + torch.abs(psf2otf(fy, (m, n))) ** 2
    Ix = torch.cat([torch.diff(I, dim=1), I[:, :1] - I[:, -1:]], dim=1)
    Iy = torch.cat([torch.diff(I, dim=0), I[:1, :] - I[-1:, :]], dim=0)
    while beta > beta_min:
        gamma = 1.0 / (2.0 * beta)
        denom = denom1 + gamma * denom2
        Wx = soft_threshold(Ix, beta * float(lam))
        Wy = soft_threshold(Iy, beta * float(lam))
        Wxx = torch.cat([Wx[:, -1:] - Wx[:, :1], -torch.diff(Wx, dim=1)], dim=1)
        Wxx = Wxx + torch.cat([Wy[-1:, :] - Wy[:1, :], -torch.diff(Wy, dim=0)], dim=0)
        I = torch.real(torch.fft.ifft2((nomin1 + gamma * torch.fft.fft2(Wxx)) / denom))
        Ix = torch.cat([torch.diff(I, dim=1), I[:, :1] - I[:, -1:]], dim=1)
        Iy = torch.cat([torch.diff(I, dim=0), I[:1, :] - I[-1:, :]], dim=0)
        beta /= 2.0
    return I


def _bilateral_single_channel(diff: torch.Tensor, sigma_s: float, sigma: float) -> torch.Tensor:
    h, w = diff.shape
    radius = int(math.ceil(3 * sigma_s))
    pad_mode = "reflect" if h > radius and w > radius else "replicate"
    padded = F.pad(diff[None, None], (radius, radius, radius, radius), mode=pad_mode)[0, 0]
    center = diff
    out = torch.zeros_like(diff)
    norm = torch.zeros_like(diff)
    denom_s = 2.0 * float(sigma_s) * float(sigma_s)
    denom_r = 2.0 * float(sigma) * float(sigma)
    for oy in range(-radius, radius + 1):
        for ox in range(-radius, radius + 1):
            shifted = padded[radius + oy:radius + oy + h, radius + ox:radius + ox + w]
            spatial = math.exp(-(ox * ox + oy * oy) / denom_s)
            rng = torch.exp(-((shifted - center) ** 2) / denom_r)
            ww = spatial * rng
            out = out + ww * shifted
            norm = norm + ww
    return out / torch.clamp(norm, min=_TORCH_EPS)


def bilateral_filter_diff(diff: torch.Tensor, sigma_s: float = 3.0, sigma: float = 0.1) -> torch.Tensor:
    diff = _as_float(diff, torch.float64)
    if diff.dim() == 2:
        return _bilateral_single_channel(diff, sigma_s, sigma)
    chans = [_bilateral_single_channel(diff[..., c], sigma_s, sigma) for c in range(diff.shape[2])]
    return torch.stack(chans, dim=2)


def deringing(y: torch.Tensor, kernel: torch.Tensor, para: Params) -> torch.Tensor:
    y = _as_float(y)
    kernel = _as_float(kernel, y.dtype).to(device=y.device)
    h, w = y.shape[:2]
    y_pad = wrap_boundary_liu(y, opt_fft_size((h + kernel.shape[0] - 1, w + kernel.shape[1] - 1)))
    if y_pad.dim() == 2:
        y_pad_3 = y_pad[..., None]
        squeeze = True
    else:
        y_pad_3 = y_pad
        squeeze = False
    latent_tv = torch.zeros_like(y_pad_3)
    for c in range(y_pad_3.shape[2]):
        latent_tv[..., c] = deblurring_adm_aniso(y_pad_3[..., c], kernel, para.lambda_tv)
    latent_tv = latent_tv[:h, :w, :]
    latent_l0 = l0_restoration(y_pad_3, kernel, para.lambda_l0, 2.0)[:h, :w, :]
    diff = latent_tv - latent_l0
    bf_diff = bilateral_filter_diff(diff, 3.0, 0.1)
    result = latent_tv - para.weight_ring * bf_diff
    result = result.clamp(0.0, 1.0)
    return result[..., 0] if squeeze else result


def kernelwithLatent(blurc: torch.Tensor, psf: torch.Tensor, para: Params) -> Tuple[torch.Tensor, torch.Tensor]:
    blurc = _as_float(blurc)
    psf = _as_float(psf, blurc.dtype).to(device=blurc.device)
    blur = rgb2gray_float(blurc)
    lambda_grad = float(para.lambda_grad)
    if para.motion == 1 or para.fast == 1:
        kernel, _, _ = iter_deblur(blur, psf, lambda_grad, para)
    else:
        kernel, _, _ = iter_deblur_largek(blur, psf, lambda_grad, para)
    deblur_latent = deringing(blurc, kernel, para)
    return kernel, deblur_latent


def estimate_initial_kernel(blur_gray: torch.Tensor, para: Params) -> Tuple[torch.Tensor, dict]:
    blur_gray = _as_float(blur_gray)
    auto_size = para.auto_size if para.auto_size is not None else max(30, int(para.kernel_size))
    _, text_aut, center_h, center_w = im2auto_corr(blur_gray, auto_size)
    blurlen, blurangle = auto2motion(text_aut)
    if para.motion == 1:
        cPSF = fspecial_motion(blurlen, blurangle, device=blur_gray.device, dtype=blur_gray.dtype)
    else:
        sn = max(int(para.kernel_size) // 2, blurlen // 2)
        y0, y1 = max(0, center_h - sn), min(text_aut.shape[0], center_h + sn + 1)
        x0, x1 = max(0, center_w - sn), min(text_aut.shape[1], center_w + sn + 1)
        cPSF = text_aut[y0:y1, x0:x1].clone()
        cPSF = cPSF.clamp_min(0.0)
        cPSF = cPSF / torch.clamp(cPSF.sum(), min=_TORCH_EPS)
    info = {"auto_corr": text_aut, "center": (center_h, center_w), "initial_length": blurlen, "initial_angle": blurangle}
    return cPSF, info


def _tensor_to_torch_image01(x: torch.Tensor, index: int = 0, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    
    t = x[index].detach().to(device=x.device, dtype=_work_dtype(x.device, dtype))
    ymin = float(t.amin().detach().cpu())
    if ymin < -0.05:
        t = (t + 1.0) / 2.0
    t = t.clamp(0.0, 1.0)
    if t.size(0) == 1:
        return t[0]
    return t[:3].permute(1, 2, 0).contiguous()


def _torch_image01_to_tensor(img: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    
    arr = _as_float(img, ref.dtype if ref.dtype in (torch.float32, torch.float64) else torch.float32).to(device=ref.device)
    if arr.dim() == 2:
        arr = arr[..., None]
    channels = int(ref.size(1))
    if channels == 1 and arr.shape[2] != 1:
        arr = rgb2gray_float(arr)[..., None]
    elif channels >= 3 and arr.shape[2] == 1:
        arr = arr.repeat(1, 1, 3)
    elif channels >= 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    elif channels > 3 and arr.shape[2] < channels:
        reps = int(math.ceil(channels / arr.shape[2]))
        arr = arr.repeat(1, 1, reps)[..., :channels]
    arr = arr.clamp(0.0, 1.0)
    t = arr.permute(2, 0, 1).unsqueeze(0).to(device=ref.device, dtype=ref.dtype)
    lo, hi = _infer_image_range(ref)
    if lo < 0:
        t = t * (hi - lo) + lo
    return t









TensorOrTuple = Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]


@dataclass
class SFAConfig:
    

    
    enabled: bool = False
    interval: int = 200
    start_t: int = 1000
    end_t: int = 1

    
    iter_num: int = 10
    lambda_grad: float = 4e-3
    lambda_tv: float = 1e-3
    lambda_l0: float = 2e-3
    weight_ring: float = 1.0
    motion: int = 1
    fast: int = 1
    kernel_size: int = 35
    auto_size: Optional[int] = None

    
    kernel_update: str = "paper"  
    latent_update_alpha: float = 1.0
    save_intermediates: bool = False
    print_sfa: bool = False


def build_sfa_config(config) -> SFAConfig:
    

    sfa = getattr(config, "sfa", None)
    cfg = SFAConfig()
    if sfa is None:
        return cfg

    for field in cfg.__dataclass_fields__.keys():
        if hasattr(sfa, field):
            setattr(cfg, field, getattr(sfa, field))

    cfg.enabled = bool(cfg.enabled)
    cfg.interval = max(1, int(cfg.interval))
    cfg.start_t = int(cfg.start_t)
    cfg.end_t = int(cfg.end_t)
    cfg.kernel_size = ensure_odd(cfg.kernel_size)
    cfg.iter_num = max(0, int(cfg.iter_num))
    cfg.lambda_grad = float(cfg.lambda_grad)
    cfg.lambda_tv = float(cfg.lambda_tv)
    cfg.lambda_l0 = float(cfg.lambda_l0)
    cfg.weight_ring = float(cfg.weight_ring)
    cfg.motion = int(bool(cfg.motion))
    cfg.fast = int(bool(cfg.fast))
    cfg.kernel_update = str(cfg.kernel_update).lower()
    if cfg.kernel_update not in {"replace", "paper"}:
        raise ValueError(f"Unsupported sfa.kernel_update={cfg.kernel_update!r}; use replace or paper")
    cfg.latent_update_alpha = float(cfg.latent_update_alpha)
    if cfg.auto_size is not None:
        cfg.auto_size = int(cfg.auto_size)
    return cfg


def _params_from_sfa(cfg: SFAConfig) -> Params:
    return Params(
        iter_num=int(cfg.iter_num),
        lambda_grad=float(cfg.lambda_grad),
        lambda_tv=float(cfg.lambda_tv),
        lambda_l0=float(cfg.lambda_l0),
        weight_ring=float(cfg.weight_ring),
        motion=int(cfg.motion),
        fast=int(cfg.fast),
        kernel_size=ensure_odd(cfg.kernel_size),
        auto_size=cfg.auto_size,
    )


def _check_image_tensor(x: torch.Tensor, name: str = "x") -> torch.Tensor:
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.dim() != 4:
        raise ValueError(f"{name} must have shape [B,C,H,W], got {tuple(x.shape)}")
    if x.size(1) < 1:
        raise ValueError(f"{name} must contain at least one channel")
    return x


def _infer_image_range(y: torch.Tensor) -> Tuple[float, float]:
    ymin = float(y.detach().amin().cpu())
    if ymin < -0.05:
        return -1.0, 1.0
    return 0.0, 1.0




def identity_kernel(batch: int, size: int, device=None, dtype=None) -> torch.Tensor:
    size = ensure_odd(size)
    k = torch.zeros(batch, 1, size, size, device=device, dtype=dtype or torch.float32)
    k[:, :, size // 2, size // 2] = 1.0
    return k


def _center_kernel_by_com(k: torch.Tensor) -> torch.Tensor:
    b, _, h, w = k.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=k.device, dtype=k.dtype),
        torch.arange(w, device=k.device, dtype=k.dtype),
        indexing="ij",
    )
    mass = k.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    cy = (k[:, 0] * yy).sum(dim=(-2, -1)) / mass[:, 0, 0, 0]
    cx = (k[:, 0] * xx).sum(dim=(-2, -1)) / mass[:, 0, 0, 0]
    target_y = (h - 1) / 2.0
    target_x = (w - 1) / 2.0
    outs = []
    for bi in range(b):
        sy = int(round(float(target_y - cy[bi].detach().cpu())))
        sx = int(round(float(target_x - cx[bi].detach().cpu())))
        outs.append(torch.roll(k[bi:bi + 1], shifts=(sy, sx), dims=(-2, -1)))
    return torch.cat(outs, dim=0)


def normalize_kernel(k: torch.Tensor, center: bool = False) -> torch.Tensor:
    if k.dim() != 4 or k.size(1) != 1:
        raise ValueError(f"kernel must have shape [B,1,K,K], got {tuple(k.shape)}")
    k = torch.nan_to_num(k.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if center:
        k = _center_kernel_by_com(k).clamp_min(0.0)
    s = k.sum(dim=(-2, -1), keepdim=True)
    ident = identity_kernel(k.size(0), k.shape[-1], k.device, k.dtype)
    return torch.where(s > 1e-8, k / (s + 1e-8), ident)


def resize_kernel(k: torch.Tensor, size: int) -> torch.Tensor:
    size = ensure_odd(size)
    if k.shape[-2:] == (size, size):
        return normalize_kernel(k, center=True)
    k = F.interpolate(k.float(), size=(size, size), mode="bilinear", align_corners=False)
    return normalize_kernel(k, center=True)


def fft_amp_phase(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    x = _check_image_tensor(x).float()
    freq = torch.fft.fft2(x, dim=(-2, -1))
    return torch.abs(freq), torch.angle(freq)

def estimate_kernel_from_phase(
    x: torch.Tensor,
    kernel_size: int = 35,
    return_info: bool = False,
    cfg: Optional[SFAConfig] = None,
) -> TensorOrTuple:
    

    x = _check_image_tensor(x)
    if cfg is None:
        cfg = SFAConfig(kernel_size=kernel_size)
    cfg.kernel_size = ensure_odd(kernel_size)
    cfg.motion = int(bool(cfg.motion))
    para = _params_from_sfa(cfg)

    kernels = []
    autocorr = []
    lengths = []
    angles = []
    centers = []
    work_dtype = _work_dtype(x.device)
    for bi in range(x.size(0)):
        img = _tensor_to_torch_image01(x, bi, dtype=work_dtype)
        gray = rgb2gray_float(img)
        c_psf, info_t = estimate_initial_kernel(gray, para)
        k_t = _embed_kernel(c_psf, para.kernel_size).to(device=x.device, dtype=x.dtype if x.dtype.is_floating_point else torch.float32)
        kernels.append(k_t.view(1, 1, k_t.shape[0], k_t.shape[1]))
        ac_t = info_t["auto_corr"].to(device=x.device, dtype=x.dtype if x.dtype.is_floating_point else torch.float32)
        autocorr.append(ac_t.view(1, 1, *ac_t.shape))
        lengths.append(float(info_t.get("initial_length", 0.0)))
        angles.append(float(info_t.get("initial_angle", 0.0)))
        cy, cx = info_t.get("center", (gray.shape[0] // 2, gray.shape[1] // 2))
        centers.append([float(cy), float(cx)])

    k = normalize_kernel(torch.cat(kernels, dim=0), center=True)
    out_dtype = x.dtype if x.dtype.is_floating_point else torch.float32
    info: Dict[str, torch.Tensor] = {
        "autocorr": torch.cat(autocorr, dim=0).detach(),
        "auto_corr": torch.cat(autocorr, dim=0).detach(),
        "initial_length": torch.tensor(lengths, device=x.device, dtype=out_dtype),
        "initial_angle": torch.tensor(angles, device=x.device, dtype=out_dtype),
        "center_yx": torch.tensor(centers, device=x.device, dtype=out_dtype),
        "confidence": torch.tensor(lengths, device=x.device, dtype=out_dtype),
        "mode_id": torch.full((x.size(0),), int(cfg.motion), device=x.device, dtype=torch.long),
    }
    return (k, info) if return_info else k

def conv2d_per_sample_kernel(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    x = _check_image_tensor(x)
    if k.dim() != 4 or k.size(0) != x.size(0) or k.size(1) != 1:
        raise ValueError(f"k must have shape [B,1,K,K] matching x; got x={x.shape}, k={k.shape}")
    b, c, h, w = x.shape
    ks = k.shape[-1]
    pad = ks // 2
    pad_mode = "reflect" if h > pad and w > pad else "replicate"
    x_pad = F.pad(x, (pad, pad, pad, pad), mode=pad_mode)
    outs = []
    for bi in range(b):
        weight = k[bi:bi + 1].to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)
        outs.append(F.conv2d(x_pad[bi:bi + 1], weight, groups=c))
    return torch.cat(outs, dim=0)

def truncated_quadratic_gradient(x: torch.Tensor, tau: float) -> torch.Tensor:
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    tau2 = x.new_tensor(float(tau) ** 2)
    return torch.minimum(dx.square(), tau2).mean() + torch.minimum(dy.square(), tau2).mean()

def blind_deconv_step(
    y_blur: torch.Tensor,
    kernel_init: torch.Tensor,
    cfg: SFAConfig,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    

    y_blur = _check_image_tensor(y_blur, "y_blur").detach().float()
    kernel_init = normalize_kernel(resize_kernel(kernel_init.detach(), cfg.kernel_size), center=True)
    para = _params_from_sfa(cfg)

    latents = []
    kernels = []
    work_dtype = _work_dtype(y_blur.device)
    for bi in range(y_blur.size(0)):
        img_t = _tensor_to_torch_image01(y_blur, bi, dtype=work_dtype)
        k0_t = kernel_init[bi, 0].detach().to(device=y_blur.device, dtype=work_dtype)
        k_t, latent_t = kernelwithLatent(img_t, k0_t, para)
        k_t = _embed_kernel(k_t, para.kernel_size).to(device=y_blur.device, dtype=y_blur.dtype)
        kernels.append(k_t.view(1, 1, k_t.shape[0], k_t.shape[1]))
        latents.append(_torch_image01_to_tensor(latent_t, y_blur[bi:bi + 1]))

    latent = torch.cat(latents, dim=0).detach()
    kernel = normalize_kernel(torch.cat(kernels, dim=0), center=True).detach()
    with torch.no_grad():
        recon = conv2d_per_sample_kernel(latent, kernel)
        stats = {
            "data_loss": float(F.mse_loss(recon, y_blur).detach().cpu()),
            "grad_loss": float(truncated_quadratic_gradient(latent, 0.02).detach().cpu()),
        }
    return latent, kernel, stats


class SFAState:
    

    def __init__(self, input_y: torch.Tensor, cfg: SFAConfig, x: torch.Tensor):
        self.cfg = cfg
        self.y_observed = _check_image_tensor(input_y, "input_y").detach().float()
        self.y_hat = self.y_observed.clone()
        self.kernel, info = estimate_kernel_from_phase(
            self.y_hat,
            kernel_size=cfg.kernel_size,
            return_info=True,
            cfg=cfg,
        )
        self.kernel = normalize_kernel(self.kernel, center=True)
        self.initial_kernel = self.kernel.detach().clone()
        self.confidence = info["confidence"].view(-1, 1, 1, 1).detach()
        self.last_info: Dict[str, torch.Tensor] = info
        self.update_count = 0
        self.x0_t_hat = x

    def guidance_frequency(self) -> Tuple[torch.Tensor, torch.Tensor]:
        freq = torch.fft.fft2(self.y_hat, dim=(-2, -1))
        return freq, torch.angle(freq)

    def guidance_amp_phase(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return fft_amp_phase(self.y_hat)

    def maybe_update(self, paper_t: int, x0_t_hat: torch.Tensor) -> bool:
        cfg = self.cfg
        if not cfg.enabled:
            return False
        if int(paper_t) > int(cfg.start_t) or int(paper_t) < int(cfg.end_t):
            return False
        if int(paper_t) % int(cfg.interval) != 0:
            return False

        self.x0_t_hat = x0_t_hat
        before = self.y_hat.detach()
        old_kernel = self.kernel.detach()

        kt, info = estimate_kernel_from_phase(
            x0_t_hat.detach().float(),
            kernel_size=cfg.kernel_size,
            return_info=True,
            cfg=cfg,
        )
        kt = resize_kernel(kt, cfg.kernel_size)

        if cfg.kernel_update == "paper":
            alpha = 1.0 / max(float(paper_t), 1.0)
            mixed_kernel = (1.0 - alpha) * old_kernel + alpha * kt
        else:
            mixed_kernel = kt
        mixed_kernel = normalize_kernel(mixed_kernel, center=True)

        
        
        latent_new, kernel_new, stats = blind_deconv_step(self.y_observed, mixed_kernel, cfg)
        a = float(cfg.latent_update_alpha)
        self.y_hat = ((1.0 - a) * self.y_hat + a * latent_new).detach()
        lo, hi = _infer_image_range(self.y_observed)
        self.y_hat = self.y_hat.clamp(lo, hi)
        self.kernel = normalize_kernel(kernel_new.detach(), center=True)
        self.confidence = info["confidence"].view(-1, 1, 1, 1).detach()
        self.last_info = info
        self.update_count += 1

        if bool(cfg.print_sfa):
            latent_delta = (self.y_hat - before).abs().mean().item()
            kernel_delta = (self.kernel - old_kernel).abs().mean().item()
            mode_name = "motion" if int(cfg.motion) == 1 else "autocorr-map"
            lengths = info.get("initial_length")
            angles = info.get("initial_angle")
            length_msg = float(lengths.float().mean().detach().cpu()) if torch.is_tensor(lengths) else float("nan")
            angle_msg = float(angles.float().mean().detach().cpu()) if torch.is_tensor(angles) else float("nan")
            tqdm.tqdm.write(
                f"SFA @ paper_t={int(paper_t)}: "
                f"phase_kernel_mode={mode_name}, length={length_msg:.2f}, angle={angle_msg:.2f}, "
                f"latent_delta={latent_delta:.6f}, kernel_delta={kernel_delta:.6f}, "
                f"kernel_max={self.kernel.max().item():.6f}, "
                f"data_loss={stats.get('data_loss', float('nan')):.6f}, "
                f"grad_loss={stats.get('grad_loss', float('nan')):.6f}"
            )
        return True
