"""Offline evaluation for a trained diffusion action prior."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from diffusion_policy.dataset import ActionSequenceDataset
from diffusion_policy.diffusion import GaussianDiffusionActionPrior
from diffusion_policy.networks import DiffusionMLP


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a diffusion action prior")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, default=None, help="Overrides checkpoint config data_path")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--env_name", type=str, default=None)
    parser.add_argument("--condition_key", type=str, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--max_shards", type=int, default=1)
    parser.add_argument("--max_transitions_per_shard", type=int, default=100000)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_batches", type=int, default=100)
    parser.add_argument("--num_generate_batches", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(device_arg)


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device=device, dtype=torch.float32) for key, value in batch.items()}


def _action_smoothness(action_seq: torch.Tensor) -> torch.Tensor:
    if action_seq.shape[1] < 2:
        return torch.zeros((), device=action_seq.device)
    return torch.mean(torch.square(action_seq[:, 1:] - action_seq[:, :-1]))


def _flat_stats(prefix: str, action_seq: torch.Tensor) -> Dict[str, float]:
    return {
        f"{prefix}_mean": float(action_seq.mean().detach().cpu()),
        f"{prefix}_std": float(action_seq.std().detach().cpu()),
        f"{prefix}_min": float(action_seq.min().detach().cpu()),
        f"{prefix}_max": float(action_seq.max().detach().cpu()),
        f"{prefix}_smoothness": float(_action_smoothness(action_seq).detach().cpu()),
    }


def _mean(values: List[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


def _load_model_and_diffusion(checkpoint_path: pathlib.Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint["config"]
    horizon = int(checkpoint.get("horizon", cfg["horizon"]))
    action_dim = int(checkpoint.get("action_dim", 12))
    condition_dim = int(checkpoint.get("condition_dim", 47))

    model = DiffusionMLP(
        action_dim=action_dim,
        horizon=horizon,
        condition_dim=condition_dim,
        hidden_dim=int(cfg.get("hidden_dim", 512)),
        time_embed_dim=int(cfg.get("time_embed_dim", 128)),
        cond_embed_dim=int(cfg.get("cond_embed_dim", 256)),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    diffusion = GaussianDiffusionActionPrior(
        horizon=horizon,
        action_dim=action_dim,
        num_timesteps=int(cfg.get("num_diffusion_steps", checkpoint.get("diffusion_num_timesteps", 1000))),
        beta_start=float(cfg.get("beta_start", 1e-4)),
        beta_end=float(cfg.get("beta_end", 2e-2)),
        action_clip=float(cfg.get("action_clip", 1.0)),
    ).to(device)
    diffusion.eval()
    return model, diffusion, cfg, checkpoint


@torch.no_grad()
def _evaluate_reconstruction(
    model: DiffusionMLP,
    diffusion: GaussianDiffusionActionPrior,
    loader: DataLoader,
    device: torch.device,
    num_batches: int,
) -> Dict[str, float]:
    noise_mse_values = []
    x0_mse_values = []
    low_t_x0_mse = []
    mid_t_x0_mse = []
    high_t_x0_mse = []

    for batch_idx, batch in enumerate(tqdm(loader, desc="reconstruction", leave=False)):
        if batch_idx >= num_batches:
            break
        batch = _move_batch_to_device(batch, device)
        clean = batch["action_seq"]
        condition = batch["condition"]
        batch_size = clean.shape[0]
        timesteps = torch.randint(0, diffusion.num_timesteps, (batch_size,), device=device)
        noise = torch.randn_like(clean)
        noisy = diffusion.q_sample(clean, timesteps, noise)
        pred_noise = model(noisy, timesteps, condition)
        pred_x0 = diffusion.predict_start_from_noise(noisy, timesteps, pred_noise)
        if diffusion.action_clip is not None:
            pred_x0 = pred_x0.clamp(-diffusion.action_clip, diffusion.action_clip)

        noise_mse_values.append(float(F.mse_loss(pred_noise, noise).detach().cpu()))
        x0_mse = torch.mean(torch.square(pred_x0 - clean), dim=(1, 2))
        x0_mse_values.append(float(x0_mse.mean().detach().cpu()))

        low_mask = timesteps < diffusion.num_timesteps // 3
        mid_mask = (timesteps >= diffusion.num_timesteps // 3) & (timesteps < 2 * diffusion.num_timesteps // 3)
        high_mask = timesteps >= 2 * diffusion.num_timesteps // 3
        if low_mask.any():
            low_t_x0_mse.append(float(x0_mse[low_mask].mean().detach().cpu()))
        if mid_mask.any():
            mid_t_x0_mse.append(float(x0_mse[mid_mask].mean().detach().cpu()))
        if high_mask.any():
            high_t_x0_mse.append(float(x0_mse[high_mask].mean().detach().cpu()))

    return {
        "noise_mse": _mean(noise_mse_values),
        "x0_reconstruction_mse": _mean(x0_mse_values),
        "x0_mse_low_t": _mean(low_t_x0_mse),
        "x0_mse_mid_t": _mean(mid_t_x0_mse),
        "x0_mse_high_t": _mean(high_t_x0_mse),
    }


@torch.no_grad()
def _evaluate_generation(
    model: DiffusionMLP,
    diffusion: GaussianDiffusionActionPrior,
    loader: DataLoader,
    device: torch.device,
    num_batches: int,
) -> Dict[str, float]:
    generated_chunks = []
    replay_chunks = []
    condition_chunks = []

    for batch_idx, batch in enumerate(tqdm(loader, desc="generation", leave=False)):
        if batch_idx >= num_batches:
            break
        batch = _move_batch_to_device(batch, device)
        generated = diffusion.sample(model, batch["condition"])
        generated_chunks.append(generated.cpu())
        replay_chunks.append(batch["action_seq"].cpu())
        condition_chunks.append(batch["condition"].cpu())

    generated_all = torch.cat(generated_chunks, dim=0)
    replay_all = torch.cat(replay_chunks, dim=0)
    condition_all = torch.cat(condition_chunks, dim=0)

    metrics = {}
    metrics.update(_flat_stats("generated", generated_all))
    metrics.update(_flat_stats("replay", replay_all))
    metrics["mean_abs_mean_gap"] = abs(metrics["generated_mean"] - metrics["replay_mean"])
    metrics["std_gap"] = abs(metrics["generated_std"] - metrics["replay_std"])
    metrics["smoothness_gap"] = abs(metrics["generated_smoothness"] - metrics["replay_smoothness"])
    metrics["clip_fraction_generated"] = float((generated_all.abs() > 0.999).float().mean())

    return metrics, {
        "condition": condition_all,
        "generated_action_seq": generated_all,
        "replay_action_seq": replay_all,
    }


def _write_metrics(path: pathlib.Path, metrics: Dict[str, float]) -> None:
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(path.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        for key, value in metrics.items():
            writer.writerow({"metric": key, "value": value})


def _plot_action_histograms(path: pathlib.Path, samples: Dict[str, torch.Tensor]) -> None:
    generated = samples["generated_action_seq"].reshape(-1).numpy()
    replay = samples["replay_action_seq"].reshape(-1).numpy()
    plt.figure(figsize=(7, 4))
    plt.hist(replay, bins=80, alpha=0.55, density=True, label="replay")
    plt.hist(generated, bins=80, alpha=0.55, density=True, label="generated")
    plt.xlabel("action value")
    plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_per_dim_stats(path: pathlib.Path, samples: Dict[str, torch.Tensor]) -> None:
    generated = samples["generated_action_seq"]
    replay = samples["replay_action_seq"]
    gen_std = generated.reshape(-1, generated.shape[-1]).std(dim=0)
    replay_std = replay.reshape(-1, replay.shape[-1]).std(dim=0)
    dims = list(range(generated.shape[-1]))
    plt.figure(figsize=(8, 4))
    plt.plot(dims, replay_std.numpy(), marker="o", label="replay std")
    plt.plot(dims, gen_std.numpy(), marker="o", label="generated std")
    plt.xlabel("action dimension")
    plt.ylabel("std")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    args = _build_argparser().parse_args()
    torch.manual_seed(args.seed)

    checkpoint_path = pathlib.Path(args.checkpoint).expanduser().resolve()
    save_dir = pathlib.Path(args.save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)

    model, diffusion, cfg, checkpoint = _load_model_and_diffusion(checkpoint_path, device)
    data_path = args.data_path or cfg["data_path"]
    env_name = args.env_name or cfg["env_name"]
    condition_key = args.condition_key or cfg.get("condition_key", "state")
    horizon = args.horizon or int(checkpoint.get("horizon", cfg["horizon"]))

    dataset = ActionSequenceDataset(
        data_path=data_path,
        env_name=env_name,
        horizon=horizon,
        condition_key=condition_key,
        stride=int(cfg.get("stride", 1)),
        max_shards=args.max_shards,
        max_transitions_per_shard=args.max_transitions_per_shard,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    reconstruction_metrics = _evaluate_reconstruction(
        model,
        diffusion,
        loader,
        device,
        args.num_batches,
    )
    generation_metrics, samples = _evaluate_generation(
        model,
        diffusion,
        loader,
        device,
        args.num_generate_batches,
    )

    metrics = {
        "checkpoint": str(checkpoint_path),
        "data_path": str(data_path),
        "dataset_size": len(dataset),
        "eval_batches": args.num_batches,
        "generate_batches": args.num_generate_batches,
        "batch_size": args.batch_size,
        **reconstruction_metrics,
        **generation_metrics,
    }

    _write_metrics(save_dir / "eval_metrics", metrics)
    torch.save(samples, save_dir / "eval_samples.pt")
    _plot_action_histograms(save_dir / "action_histogram.png", samples)
    _plot_per_dim_stats(save_dir / "per_action_dim_std.png", samples)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
