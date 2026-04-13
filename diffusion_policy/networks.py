"""Neural networks for diffusion action-prior modeling.

Step-2 implementation from ``DIFFUSION_LIFT_PLAN.md``:
- Input: noisy action sequence + diffusion timestep + condition.
- Output: predicted noise with same shape as action sequence.
"""

from __future__ import annotations

import argparse
import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal embedding for scalar diffusion timestep."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be > 0")
        self.embedding_dim = int(embedding_dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Returns [B, embedding_dim] time embedding.

        Args:
            timesteps: Integer/float timesteps with shape [B] or [B, 1].
        """
        if timesteps.ndim == 2 and timesteps.shape[-1] == 1:
            timesteps = timesteps[:, 0]
        if timesteps.ndim != 1:
            raise ValueError(f"timesteps must have shape [B] or [B,1], got {tuple(timesteps.shape)}")

        device = timesteps.device
        dtype = torch.float32
        half_dim = self.embedding_dim // 2

        if half_dim == 0:
            return timesteps.to(dtype).unsqueeze(-1)

        # log space frequencies as used in diffusion literature.
        freq_exponent = -math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, device=device, dtype=dtype) * freq_exponent)
        args = timesteps.to(dtype).unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        # If embedding_dim is odd, pad one dimension.
        if self.embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb


class DiffusionMLP(nn.Module):
    """A compact MLP denoiser for low-dimensional action sequences.

    This model is intentionally simple for the first iteration:
    - flatten action horizon dimension,
    - fuse condition and timestep embeddings,
    - predict noise for each action in the horizon.
    """

    def __init__(
        self,
        action_dim: int,
        horizon: int,
        condition_dim: int,
        hidden_dim: int = 512,
        time_embed_dim: int = 128,
        cond_embed_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        if action_dim <= 0 or horizon <= 0 or condition_dim <= 0:
            raise ValueError("action_dim, horizon, condition_dim must be > 0")

        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.condition_dim = int(condition_dim)

        flat_action_dim = self.action_dim * self.horizon

        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.cond_mlp = nn.Sequential(
            nn.Linear(self.condition_dim, cond_embed_dim),
            nn.SiLU(),
            nn.Linear(cond_embed_dim, hidden_dim),
        )

        self.action_mlp = nn.Sequential(
            nn.Linear(flat_action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, flat_action_dim),
        )

    def forward(
        self,
        noisy_action_seq: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """Predicts diffusion noise.

        Args:
            noisy_action_seq: [B, H, A]
            timesteps: [B] or [B,1]
            condition: [B, C]

        Returns:
            pred_noise: [B, H, A]
        """
        if noisy_action_seq.ndim != 3:
            raise ValueError(
                f"noisy_action_seq must have shape [B,H,A], got {tuple(noisy_action_seq.shape)}"
            )
        bsz, horizon, action_dim = noisy_action_seq.shape
        if horizon != self.horizon or action_dim != self.action_dim:
            raise ValueError(
                f"Expected noisy_action_seq[:, {self.horizon}, {self.action_dim}], "
                f"got {tuple(noisy_action_seq.shape)}"
            )
        if condition.ndim != 2 or condition.shape[0] != bsz or condition.shape[1] != self.condition_dim:
            raise ValueError(
                f"condition must have shape [B,{self.condition_dim}], got {tuple(condition.shape)}"
            )

        flat_action = noisy_action_seq.reshape(bsz, self.horizon * self.action_dim)

        action_feat = self.action_mlp(flat_action)
        cond_feat = self.cond_mlp(condition)
        time_feat = self.time_mlp(self.time_embed(timesteps))

        fused = torch.cat([action_feat, cond_feat, time_feat], dim=-1)
        pred_flat = self.fusion(fused)
        return pred_flat.reshape(bsz, self.horizon, self.action_dim)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test DiffusionMLP forward shapes")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--action_dim", type=int, default=12)
    parser.add_argument("--condition_dim", type=int, default=47)
    return parser


def main() -> None:
    args = _build_argparser().parse_args()

    model = DiffusionMLP(
        action_dim=args.action_dim,
        horizon=args.horizon,
        condition_dim=args.condition_dim,
    )

    noisy_action_seq = torch.randn(args.batch_size, args.horizon, args.action_dim)
    timesteps = torch.randint(0, 1000, (args.batch_size,))
    condition = torch.randn(args.batch_size, args.condition_dim)

    pred_noise = model(noisy_action_seq, timesteps, condition)
    print("input shape:", tuple(noisy_action_seq.shape))
    print("output shape:", tuple(pred_noise.shape))


if __name__ == "__main__":
    main()
