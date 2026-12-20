
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class I2RInitStats:
    

    enabled: bool = False
    first_t: int = -1
    inversion: str = "none"
    refine_steps: int = 0
    rectified: bool = False
    abnormal_ratio: float = 0.0
    selected_patches: int = 0
    total_patches: int = 0
    patch_size: int = 0
    patch_stride: int = 0
    replace_strength: float = 0.0
    candidates: int = 0
    final_mean: float = 0.0
    final_std: float = 0.0


def _cfg_value(cfg, name: str, default=None):
    return getattr(cfg, name, default) if cfg is not None else default


def _model_eps(model, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    
    eps = model(x, t)
    if eps.size(1) >= x.size(1):
        eps = eps[:, : x.size(1)]
    return eps


def _predict_x0_from_xt(
    model,
    x_t: torch.Tensor,
    t_index: int,
    betas: torch.Tensor,
    compute_alpha_fn,
    normalize: bool = True,
) -> torch.Tensor:
    b = x_t.shape[0]
    t = torch.full((b,), int(t_index), device=x_t.device, dtype=torch.long)
    at = compute_alpha_fn(betas, t).to(device=x_t.device, dtype=x_t.dtype)
    eps = _model_eps(model, x_t, t)
    x0 = (x_t - eps * (1.0 - at).sqrt()) / at.sqrt().clamp_min(1e-12)
    if normalize:
        dims = tuple(range(1, x0.dim()))
        x0 = (x0 - x0.amin(dim=dims, keepdim=True)) / (
            x0.amax(dim=dims, keepdim=True) - x0.amin(dim=dims, keepdim=True)
        ).clamp_min(1e-12)
    return x0


def _gradient_l1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    
    x_dx = x[..., :, 1:] - x[..., :, :-1]
    y_dx = y[..., :, 1:] - y[..., :, :-1]
    x_dy = x[..., 1:, :] - x[..., :-1, :]
    y_dy = y[..., 1:, :] - y[..., :-1, :]
    return F.l1_loss(x_dx, y_dx) + F.l1_loss(x_dy, y_dy)


def _ascending_schedule_to_first_t(
    time_pairs: Sequence[Tuple[int, int]], first_t: int, inversion_steps: int = 0
) -> List[int]:
    
    if int(inversion_steps) > 0 and int(first_t) > 0:
        
        
        return [
            int(round(k * int(first_t) / int(inversion_steps)))
            for k in range(int(inversion_steps) + 1)
        ]

    positives = {0, int(first_t)}
    for i, j in time_pairs:
        if int(i) >= 0:
            positives.add(int(i))
        if int(j) >= 0:
            positives.add(int(j))
    ordered = sorted(t for t in positives if 0 <= t <= int(first_t))
    if ordered[-1] != int(first_t):
        ordered.append(int(first_t))
    return ordered


@torch.no_grad()
def approximate_ddim_inversion(
    model,
    input_y: torch.Tensor,
    betas: torch.Tensor,
    time_pairs: Sequence[Tuple[int, int]],
    first_t: int,
    compute_alpha_fn,
    clamp_x0: bool = True,
    inversion_steps: int = 0,
) -> torch.Tensor:
    
    schedule = _ascending_schedule_to_first_t(time_pairs, first_t, inversion_steps)
    if len(schedule) <= 1:
        return input_y.detach().clone()

    x = input_y.detach().clone()
    b = x.shape[0]
    for cur_t, next_t in zip(schedule[:-1], schedule[1:]):
        t = torch.full((b,), int(cur_t), device=x.device, dtype=torch.long)
        next_t_tensor = torch.full((b,), int(next_t), device=x.device, dtype=torch.long)
        at = compute_alpha_fn(betas, t).to(device=x.device, dtype=x.dtype)
        at_next = compute_alpha_fn(betas, next_t_tensor).to(device=x.device, dtype=x.dtype)
        eps = _model_eps(model, x, t)
        x0 = (x - (1.0 - at).sqrt() * eps) / at.sqrt().clamp_min(1e-12)
        if clamp_x0:
            x0 = x0.clamp(0.0, 1.0)
        x = at_next.sqrt() * x0 + (1.0 - at_next).sqrt() * eps
    return x.detach()


def refine_initial_state_one_step(
    model,
    x_init: torch.Tensor,
    input_y: torch.Tensor,
    betas: torch.Tensor,
    first_t: int,
    compute_alpha_fn,
    steps: int = 0,
    lr: float = 1e-2,
    grad_weight: float = 0.05,
    normalize_pred: bool = True,
    clip_value: float = 5.0,
) -> torch.Tensor:
    
    steps = int(steps)
    if steps <= 0:
        return x_init.detach()

    was_training = model.training
    model.eval()
    requires_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    x = x_init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=float(lr))
    target = input_y.detach()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        x0 = _predict_x0_from_xt(
            model,
            x,
            int(first_t),
            betas,
            compute_alpha_fn,
            normalize=bool(normalize_pred),
        )
        loss = F.l1_loss(x0, target)
        if float(grad_weight) > 0:
            loss = loss + float(grad_weight) * _gradient_l1(x0, target)
        loss.backward()
        opt.step()
        if clip_value is not None and float(clip_value) > 0:
            with torch.no_grad():
                x.clamp_(min=-float(clip_value), max=float(clip_value))

    for p, rg in zip(model.parameters(), requires_grad):
        p.requires_grad_(rg)
    if was_training:
        model.train()
    return x.detach()


def _patch_moment_scores(patches: torch.Tensor) -> torch.Tensor:
    
    mean = patches.mean(dim=1)
    centered = patches - mean.unsqueeze(1)
    var = centered.pow(2).mean(dim=1).clamp_min(1e-12)
    std = var.sqrt()
    z = centered / std.unsqueeze(1).clamp_min(1e-6)
    skew = z.pow(3).mean(dim=1).abs()
    excess_kurt = (z.pow(4).mean(dim=1) - 3.0).abs()
    return mean.abs() + (std - 1.0).abs() + 0.25 * skew + 0.10 * excess_kurt


@torch.no_grad()
def rectify_noise_patches(
    z: torch.Tensor,
    patch_size: int = 16,
    stride: Optional[int] = None,
    abnormal_ratio: float = 0.20,
    replace_strength: float = 0.20,
    candidates: int = 256,
    chunk_size: int = 64,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, I2RInitStats]:
    
    stats = I2RInitStats(rectified=False)
    if z.dim() != 4:
        raise ValueError(f"Expected z with shape [B,C,H,W], got {tuple(z.shape)}")

    b, c, h, w = z.shape
    patch_size = int(patch_size)
    if patch_size <= 0:
        return z.detach(), stats
    stride = int(stride or max(1, patch_size // 2))
    abnormal_ratio = float(abnormal_ratio)
    replace_strength = float(replace_strength)
    candidates = int(candidates)

    if abnormal_ratio <= 0 or replace_strength <= 0 or candidates <= 0:
        return z.detach(), stats

    
    pad_h = (stride - (h - patch_size) % stride) % stride if h >= patch_size else patch_size - h
    pad_w = (stride - (w - patch_size) % stride) % stride if w >= patch_size else patch_size - w
    z_pad = F.pad(z, (0, pad_w, 0, pad_h), mode="reflect") if pad_h or pad_w else z
    hp, wp = z_pad.shape[-2:]

    patches = F.unfold(z_pad, kernel_size=patch_size, stride=stride)  
    scores = _patch_moment_scores(patches)
    total = int(scores.numel())
    k = max(1, min(total, int(round(total * abnormal_ratio))))

    flat_scores = scores.reshape(-1)
    selected_flat = torch.topk(flat_scores, k=k, largest=True).indices
    selected_b = selected_flat // scores.shape[1]
    selected_l = selected_flat % scores.shape[1]

    patched = patches.clone()
    d = patches.shape[1]

    gen = None
    if seed is not None:
        try:
            gen = torch.Generator(device=z.device)
            gen.manual_seed(int(seed))
        except TypeError:
            gen = torch.Generator()
            gen.manual_seed(int(seed))

    cand = torch.randn(
        candidates,
        d,
        device=z.device,
        dtype=z.dtype,
        generator=gen,
    )

    
    chunk_size = max(1, int(chunk_size))
    sel = patches[selected_b, :, selected_l]  
    replacements = []
    for start in range(0, sel.shape[0], chunk_size):
        cur = sel[start : start + chunk_size]
        dist = torch.cdist(cur.float(), cand.float(), p=2)
        nn_idx = dist.argmin(dim=1)
        replacements.append(cand[nn_idx])
    nn_patches = torch.cat(replacements, dim=0).to(dtype=z.dtype)

    alpha = min(max(replace_strength, 0.0), 1.0)
    new_patches = (1.0 - alpha) * sel + alpha * nn_patches
    patched[selected_b, :, selected_l] = new_patches

    out = F.fold(patched, output_size=(hp, wp), kernel_size=patch_size, stride=stride)
    weight = F.fold(
        torch.ones_like(patched),
        output_size=(hp, wp),
        kernel_size=patch_size,
        stride=stride,
    ).clamp_min(1e-12)
    out = (out / weight)[:, :, :h, :w].detach()

    stats.rectified = True
    stats.abnormal_ratio = abnormal_ratio
    stats.selected_patches = int(k)
    stats.total_patches = int(total)
    stats.patch_size = patch_size
    stats.patch_stride = stride
    stats.replace_strength = alpha
    stats.candidates = candidates
    stats.final_mean = float(out.mean().detach().cpu())
    stats.final_std = float(out.std(unbiased=False).detach().cpu())
    return out, stats


def build_i2r_initial_state(
    model,
    input_y: torch.Tensor,
    betas: torch.Tensor,
    time_pairs: Sequence[Tuple[int, int]],
    first_t: int,
    compute_alpha_fn,
    cfg,
    seed: int = 0,
) -> Tuple[torch.Tensor, I2RInitStats]:
    
    stats = I2RInitStats(enabled=True, first_t=int(first_t))
    inversion_mode = str(_cfg_value(cfg, "inversion", "ddim")).lower().replace("-", "_")
    stats.inversion = inversion_mode

    if inversion_mode in {"ddim", "approx_ddim", "model_ddim"}:
        x = approximate_ddim_inversion(
            model,
            input_y,
            betas,
            time_pairs,
            int(first_t),
            compute_alpha_fn,
            clamp_x0=bool(_cfg_value(cfg, "clamp_x0", True)),
            inversion_steps=int(_cfg_value(cfg, "inversion_steps", 0)),
        )
    elif inversion_mode in {"q_sample", "observed", "warm_start"}:
        gen = torch.Generator(device=input_y.device)
        gen.manual_seed(int(seed))
        z = torch.randn(input_y.shape, device=input_y.device, dtype=input_y.dtype, generator=gen)
        t = torch.full((input_y.shape[0],), int(first_t), device=input_y.device, dtype=torch.long)
        at = compute_alpha_fn(betas, t).to(device=input_y.device, dtype=input_y.dtype)
        x = at.sqrt() * input_y.clamp(0.0, 1.0) + (1.0 - at).sqrt() * z
    else:
        raise ValueError(
            f"Unsupported content_anchored_inversion.inversion={inversion_mode!r}. "
            "Use ddim or q_sample."
        )

    refine_steps = int(_cfg_value(cfg, "refine_steps", 0))
    stats.refine_steps = refine_steps
    if refine_steps > 0:
        x = refine_initial_state_one_step(
            model,
            x,
            input_y,
            betas,
            int(first_t),
            compute_alpha_fn,
            steps=refine_steps,
            lr=float(_cfg_value(cfg, "refine_lr", 1e-2)),
            grad_weight=float(_cfg_value(cfg, "grad_weight", 0.05)),
            normalize_pred=bool(_cfg_value(cfg, "normalize_pred", True)),
            clip_value=float(_cfg_value(cfg, "clip_value", 5.0)),
        )

    if bool(_cfg_value(cfg, "rectify", True)):
        rectified, rect_stats = rectify_noise_patches(
            x,
            patch_size=int(_cfg_value(cfg, "patch_size", 16)),
            stride=int(_cfg_value(cfg, "stride", max(1, int(_cfg_value(cfg, "patch_size", 16)) // 2))),
            abnormal_ratio=float(_cfg_value(cfg, "abnormal_ratio", 0.20)),
            replace_strength=float(_cfg_value(cfg, "replace_strength", 0.20)),
            candidates=int(_cfg_value(cfg, "candidates", 256)),
            chunk_size=int(_cfg_value(cfg, "chunk_size", 64)),
            seed=int(seed) + int(_cfg_value(cfg, "seed_offset", 10000)),
        )
        x = rectified
        stats.rectified = rect_stats.rectified
        stats.abnormal_ratio = rect_stats.abnormal_ratio
        stats.selected_patches = rect_stats.selected_patches
        stats.total_patches = rect_stats.total_patches
        stats.patch_size = rect_stats.patch_size
        stats.patch_stride = rect_stats.patch_stride
        stats.replace_strength = rect_stats.replace_strength
        stats.candidates = rect_stats.candidates

    stats.final_mean = float(x.mean().detach().cpu())
    stats.final_std = float(x.std(unbiased=False).detach().cpu())
    return x.detach(), stats
