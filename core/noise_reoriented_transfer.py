import torch
import torch.nn as nn
import numpy as np


class mix_x0that(nn.Module):
    def __init__(self, init_level=1.0):
        super(mix_x0that, self).__init__()
        self.level = nn.Parameter(torch.tensor([float(init_level)]), requires_grad=True)

    def forward(self, y_frequency, x0_t_frequency):
        return y_frequency + self.level.to(y_frequency.device) * x0_t_frequency

class L_bri(nn.Module):
    def __init__(self, patch_size=16, mean_val=0.5):
        super(L_bri, self).__init__()
        self.pool = nn.AvgPool2d(int(patch_size))
        self.mean_val = float(mean_val)
    def forward(self, x):
        x = torch.mean(x, 1, keepdim=True)
        mean = self.pool(x)
        target = torch.tensor([self.mean_val], dtype=x.dtype, device=x.device)
        d = torch.mean(torch.pow(mean - target, 2))
        return d

def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == 'quad':
        betas = (
            np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_diffusion_timesteps, dtype=np.float64) ** 2
        )
    elif beta_schedule == 'linear':
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == 'const':
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == 'jsd':
        betas = 1.0 / np.linspace(num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == 'sigmoid':
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas

def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a


def _apply_pce_warm_start(image, parameters, use_inner=True):
    
    if not parameters.apply_pce or parameters.outer_iters <= 0:
        return image
    indicator = float(parameters.indicator)
    x = image + indicator * image * (1.0 - image)
    for outer_index in range(parameters.outer_iters):
        x0 = x
        if use_inner:
            inner_count = int(parameters.inner_iters[outer_index])
            for _ in range(inner_count):
                x = x0 + indicator * x * (1.0 - x)
        else:
            x = x0
    return x.clamp(0.0, 1.0)

def _next_reverse_state(xt, x0_t_hat, et, at, at_next, gamma_t, mode="anti_ddim", eta=0.1):
    
    mode = str(mode).lower().replace('-', '_')
    eta = float(eta)
    eta = min(max(eta, 0.0), 1.0)

    c1 = (1.0 - at_next).sqrt() * eta
    c2 = (1.0 - at_next).sqrt() * ((1.0 - eta ** 2) ** 0.5)

    if mode in {'ddnm', 'original'}:
        
        return at_next.sqrt() * x0_t_hat + gamma_t * (c1 * torch.randn_like(x0_t_hat) + c2 * et)

    denom = (1.0 - at).sqrt().clamp_min(1e-12)
    eps_hat = (xt - at.sqrt() * x0_t_hat) / denom

    if mode in {'ddim', 'sparse_ddim'}:
        eps_dir = eps_hat
        return at_next.sqrt() * x0_t_hat + (1.0 - at_next).sqrt() * (
            ((1.0 - eta ** 2) ** 0.5) * eps_dir + eta * torch.randn_like(x0_t_hat)
        )

    if mode in {'anti_ddim', 'antiddim', 'anti_correlated_ddim'}:
        eps_dir = -eps_hat
        return at_next.sqrt() * x0_t_hat + (1.0 - at_next).sqrt() * (
            ((1.0 - eta ** 2) ** 0.5) * eps_dir + eta * torch.randn_like(x0_t_hat)
        )

    if mode in {'anti_ddnm', 'anti_correlated_ddnm'}:
        eps_dir = -eps_hat
        return at_next.sqrt() * x0_t_hat + gamma_t * (
            c1 * torch.randn_like(x0_t_hat) + c2 * eps_dir
        )

    raise ValueError(
        f"Unsupported fast_sampling.sampler={mode!r}. "
        "Use ddnm, ddim, anti_ddim, or anti_ddnm."
    )

def fourier_correction(guidance_frequency, guidance_phase, clean_estimate, weight=1.0):
    
    clean_frequency = torch.fft.fft2(clean_estimate, dim=(2, 3))
    amplitude = torch.abs(guidance_frequency + weight * clean_frequency)
    return torch.abs(torch.fft.ifft2(amplitude * torch.exp(1j * guidance_phase), dim=(2, 3)))
