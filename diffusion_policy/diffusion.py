"""Diffusion utilities for low-dimensional humanoid action sequences.

Step-3 implementation from ``DIFFUSION_LIFT_PLAN.md``:
- noise schedule
- forward noising
- denoising sampling loop
- action clipping
"""

from __future__ import annotations

import argparse
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

try:
    from diffusion_policy.networks import DiffusionMLP
except ModuleNotFoundError:
    from networks import DiffusionMLP


def linear_beta_schedule(
    num_timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
) -> torch.Tensor:
    """Returns a standard linear DDPM beta schedule."""
    if num_timesteps <= 0:
        raise ValueError("num_timesteps must be > 0")
    return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)


def _extract(values: torch.Tensor, timesteps: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    """Extracts per-batch coefficients and reshapes for broadcasting."""
    if timesteps.ndim == 2 and timesteps.shape[-1] == 1:
        timesteps = timesteps[:, 0]
    timesteps = timesteps.long()
    out = values.gather(0, timesteps)
    return out.reshape(timesteps.shape[0], *((1,) * (len(target_shape) - 1)))


class GaussianDiffusionActionPrior(nn.Module):
    """DDPM wrapper for conditional action-sequence denoising."""

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        action_clip: Optional[float] = 1.0,
    ):
        super().__init__()
        if horizon <= 0 or action_dim <= 0:
            raise ValueError("horizon and action_dim must be > 0")

        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.num_timesteps = int(num_timesteps)
        self.action_clip = action_clip

        betas = linear_beta_schedule(num_timesteps, beta_start, beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    def q_sample(
        self,
        clean_action_seq: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Samples x_t from q(x_t | x_0)."""
        self._check_action_shape(clean_action_seq, "clean_action_seq")
        if noise is None:
            noise = torch.randn_like(clean_action_seq)
        return (
            _extract(self.sqrt_alphas_cumprod, timesteps, clean_action_seq.shape) * clean_action_seq
            + _extract(self.sqrt_one_minus_alphas_cumprod, timesteps, clean_action_seq.shape) * noise
        )

    def training_loss(
        self,
        model: nn.Module,
        clean_action_seq: torch.Tensor,
        condition: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Computes denoising MSE for one training batch."""
        self._check_action_shape(clean_action_seq, "clean_action_seq")
        batch_size = clean_action_seq.shape[0]
        device = clean_action_seq.device

        if timesteps is None:
            timesteps = torch.randint(0, self.num_timesteps, (batch_size,), device=device)
        if noise is None:
            noise = torch.randn_like(clean_action_seq)

        noisy_action_seq = self.q_sample(clean_action_seq, timesteps, noise)
        pred_noise = model(noisy_action_seq, timesteps, condition)
        loss = F.mse_loss(pred_noise, noise)
        return loss, {
            "loss": loss.detach(),
            "pred_noise_mse": loss.detach(),
            "t_mean": timesteps.float().mean().detach(),
        }

    def predict_start_from_noise(
        self,
        noisy_action_seq: torch.Tensor,
        timesteps: torch.Tensor,
        pred_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstructs x_0 estimate from x_t and predicted noise."""
        return (
            _extract(self.sqrt_recip_alphas_cumprod, timesteps, noisy_action_seq.shape) * noisy_action_seq
            - _extract(self.sqrt_recipm1_alphas_cumprod, timesteps, noisy_action_seq.shape) * pred_noise
        )

    def p_mean_variance(
        self,
        model: nn.Module,
        noisy_action_seq: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes p(x_{t-1} | x_t) parameters."""
        pred_noise = model(noisy_action_seq, timesteps, condition)
        pred_x0 = self.predict_start_from_noise(noisy_action_seq, timesteps, pred_noise)
        if self.action_clip is not None:
            pred_x0 = pred_x0.clamp(-self.action_clip, self.action_clip)

        model_mean = (
            _extract(self.posterior_mean_coef1, timesteps, noisy_action_seq.shape) * pred_x0
            + _extract(self.posterior_mean_coef2, timesteps, noisy_action_seq.shape) * noisy_action_seq
        )
        posterior_log_variance = _extract(
            self.posterior_log_variance_clipped,
            timesteps,
            noisy_action_seq.shape,
        )
        return model_mean, posterior_log_variance, pred_x0

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        noisy_action_seq: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """Samples one reverse diffusion step."""
        model_mean, model_log_variance, _ = self.p_mean_variance(
            model,
            noisy_action_seq,
            timesteps,
            condition,
        )
        noise = torch.randn_like(noisy_action_seq)
        nonzero_mask = (timesteps != 0).float().reshape(
            noisy_action_seq.shape[0],
            *((1,) * (noisy_action_seq.ndim - 1)),
        )
        return model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        condition: torch.Tensor,
        num_samples: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Generates action sequences by iterative denoising from Gaussian noise."""
        if condition.ndim != 2:
            raise ValueError(f"condition must have shape [B,C], got {tuple(condition.shape)}")
        if device is None:
            device = condition.device
        if num_samples is None:
            num_samples = condition.shape[0]
        if condition.shape[0] != num_samples:
            raise ValueError("num_samples must match condition batch size for this simple sampler")

        action_seq = torch.randn(num_samples, self.horizon, self.action_dim, device=device)
        for step in reversed(range(self.num_timesteps)):
            timesteps = torch.full((num_samples,), step, device=device, dtype=torch.long)
            action_seq = self.p_sample(model, action_seq, timesteps, condition)

        if self.action_clip is not None:
            action_seq = action_seq.clamp(-self.action_clip, self.action_clip)
        return action_seq

    def _check_action_shape(self, action_seq: torch.Tensor, name: str) -> None:
        if action_seq.ndim != 3:
            raise ValueError(f"{name} must have shape [B,H,A], got {tuple(action_seq.shape)}")
        if action_seq.shape[1] != self.horizon or action_seq.shape[2] != self.action_dim:
            raise ValueError(
                f"{name} must have shape [B,{self.horizon},{self.action_dim}], "
                f"got {tuple(action_seq.shape)}"
            )


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test diffusion utilities")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--action_dim", type=int, default=12)
    parser.add_argument("--condition_dim", type=int, default=47)
    parser.add_argument("--num_timesteps", type=int, default=16)
    return parser


def main() -> None:
    args = _build_argparser().parse_args()
    model = DiffusionMLP(
        action_dim=args.action_dim,
        horizon=args.horizon,
        condition_dim=args.condition_dim,
    )
    diffusion = GaussianDiffusionActionPrior(
        horizon=args.horizon,
        action_dim=args.action_dim,
        num_timesteps=args.num_timesteps,
    )

    condition = torch.randn(args.batch_size, args.condition_dim)
    clean_action_seq = torch.randn(args.batch_size, args.horizon, args.action_dim).clamp(-1.0, 1.0)
    loss, metrics = diffusion.training_loss(model, clean_action_seq, condition)
    sampled_action_seq = diffusion.sample(model, condition)

    print("training loss:", float(loss.detach()))
    print("metric keys:", sorted(metrics.keys()))
    print("sample shape:", tuple(sampled_action_seq.shape))


if __name__ == "__main__":
    main()
