"""Train an offline diffusion action prior from SAC replay data."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from diffusion_policy.dataset import ActionSequenceDataset
from diffusion_policy.diffusion import GaussianDiffusionActionPrior
from diffusion_policy.networks import DiffusionMLP


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train diffusion action prior from LIFT SAC replay")
    parser.add_argument("--data_path", type=str, required=True, help="Log dir or buffer_data dir")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--env_name", type=str, default="T1LowDimSimFinetuneJoystickFlatTerrain")
    parser.add_argument("--condition_key", type=str, default="state")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max_shards", type=int, default=None)
    parser.add_argument("--max_transitions_per_shard", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--time_embed_dim", type=int, default=128)
    parser.add_argument("--cond_embed_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--num_diffusion_steps", type=int, default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=2e-2)
    parser.add_argument("--action_clip", type=float, default=1.0)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--sample_every", type=int, default=1)
    parser.add_argument("--num_visual_samples", type=int, default=16)
    return parser


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(device_arg)


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device=device, dtype=torch.float32) for key, value in batch.items()}


def _evaluate(
    model: DiffusionMLP,
    diffusion: GaussianDiffusionActionPrior,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 20,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= max_batches:
                break
            batch = _move_batch_to_device(batch, device)
            loss, _ = diffusion.training_loss(model, batch["action_seq"], batch["condition"])
            losses.append(float(loss.detach().cpu()))
    model.train()
    if not losses:
        return float("nan")
    return sum(losses) / len(losses)


def _save_checkpoint(
    path: pathlib.Path,
    model: DiffusionMLP,
    optimizer: torch.optim.Optimizer,
    diffusion: GaussianDiffusionActionPrior,
    epoch: int,
    global_step: int,
    args: argparse.Namespace,
    dataset: ActionSequenceDataset,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "config": vars(args),
            "condition_dim": dataset.condition_dim,
            "action_dim": dataset.action_dim,
            "horizon": args.horizon,
            "diffusion_num_timesteps": diffusion.num_timesteps,
        },
        path,
    )


def _write_metrics_csv(path: pathlib.Path, rows) -> None:
    fieldnames = [
        "epoch",
        "global_step",
        "train_loss",
        "val_loss",
        "generated_mean",
        "generated_std",
        "generated_min",
        "generated_max",
        "generated_smoothness",
        "replay_mean",
        "replay_std",
        "replay_min",
        "replay_max",
        "replay_smoothness",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _plot_loss_curve(path: pathlib.Path, rows) -> None:
    if not rows:
        return
    epochs = [row["epoch"] for row in rows]
    train_losses = [row["train_loss"] for row in rows]
    val_losses = [row["val_loss"] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, train_losses, label="train")
    plt.plot(epochs, val_losses, label="val")
    plt.xlabel("epoch")
    plt.ylabel("denoising MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _action_smoothness(action_seq: torch.Tensor) -> torch.Tensor:
    """Mean squared action difference across the horizon."""
    if action_seq.shape[1] < 2:
        return torch.zeros((), device=action_seq.device)
    return torch.mean(torch.square(action_seq[:, 1:] - action_seq[:, :-1]))


def _summarize_actions(generated: torch.Tensor, replay: torch.Tensor) -> Dict[str, float]:
    generated = generated.detach().cpu()
    replay = replay.detach().cpu()
    return {
        "generated_mean": float(generated.mean()),
        "generated_std": float(generated.std()),
        "generated_min": float(generated.min()),
        "generated_max": float(generated.max()),
        "generated_smoothness": float(_action_smoothness(generated)),
        "replay_mean": float(replay.mean()),
        "replay_std": float(replay.std()),
        "replay_min": float(replay.min()),
        "replay_max": float(replay.max()),
        "replay_smoothness": float(_action_smoothness(replay)),
    }


def _sample_action_summary(
    model: DiffusionMLP,
    diffusion: GaussianDiffusionActionPrior,
    loader: DataLoader,
    device: torch.device,
    num_visual_samples: int,
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        batch = next(iter(loader))
        batch = _move_batch_to_device(batch, device)
        sample_count = min(num_visual_samples, batch["condition"].shape[0])
        generated = diffusion.sample(model, batch["condition"][:sample_count])
        replay = batch["action_seq"][:sample_count]
        summary = _summarize_actions(generated, replay)
    model.train()
    return summary


def _plot_action_stats(path: pathlib.Path, rows) -> None:
    rows = [row for row in rows if "generated_std" in row]
    if not rows:
        return
    epochs = [row["epoch"] for row in rows]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [row["generated_std"] for row in rows], label="generated std")
    plt.plot(epochs, [row["replay_std"] for row in rows], label="replay std")
    plt.plot(epochs, [row["generated_mean"] for row in rows], label="generated mean")
    plt.plot(epochs, [row["replay_mean"] for row in rows], label="replay mean")
    plt.xlabel("epoch")
    plt.ylabel("action statistic")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_smoothness(path: pathlib.Path, rows) -> None:
    rows = [row for row in rows if "generated_smoothness" in row]
    if not rows:
        return
    epochs = [row["epoch"] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [row["generated_smoothness"] for row in rows], label="generated")
    plt.plot(epochs, [row["replay_smoothness"] for row in rows], label="replay")
    plt.xlabel("epoch")
    plt.ylabel("mean squared action delta")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    args = _build_argparser().parse_args()
    torch.manual_seed(args.seed)

    save_dir = pathlib.Path(args.save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)

    dataset = ActionSequenceDataset(
        data_path=args.data_path,
        env_name=args.env_name,
        horizon=args.horizon,
        condition_key=args.condition_key,
        stride=args.stride,
        max_shards=args.max_shards,
        max_transitions_per_shard=args.max_transitions_per_shard,
    )

    val_size = int(len(dataset) * args.val_ratio)
    train_size = len(dataset) - val_size
    if train_size <= 0:
        raise ValueError("Training split is empty; reduce --val_ratio or load more data")
    generator = torch.Generator().manual_seed(args.seed)
    if val_size > 0:
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    else:
        train_dataset, val_dataset = dataset, None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

    model = DiffusionMLP(
        action_dim=dataset.action_dim,
        horizon=args.horizon,
        condition_dim=dataset.condition_dim,
        hidden_dim=args.hidden_dim,
        time_embed_dim=args.time_embed_dim,
        cond_embed_dim=args.cond_embed_dim,
        dropout=args.dropout,
    ).to(device)
    diffusion = GaussianDiffusionActionPrior(
        horizon=args.horizon,
        action_dim=dataset.action_dim,
        num_timesteps=args.num_diffusion_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        action_clip=args.action_clip,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **vars(args),
                "dataset_size": len(dataset),
                "train_size": train_size,
                "val_size": val_size,
                "condition_dim": dataset.condition_dim,
                "action_dim": dataset.action_dim,
                "device": str(device),
            },
            f,
            indent=2,
        )

    rows = []
    global_step = 0
    best_val_loss = float("inf")
    model.train()

    for epoch in range(1, args.num_epochs + 1):
        epoch_losses = []
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.num_epochs}", leave=False)
        for batch in progress:
            batch = _move_batch_to_device(batch, device)
            loss, metrics = diffusion.training_loss(model, batch["action_seq"], batch["condition"])

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1
            loss_value = float(loss.detach().cpu())
            epoch_losses.append(loss_value)
            if args.log_every > 0 and global_step % args.log_every == 0:
                progress.set_postfix(loss=f"{loss_value:.5f}", t_mean=f"{float(metrics['t_mean'].cpu()):.1f}")

        train_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        val_loss = _evaluate(model, diffusion, val_loader, device) if val_loader is not None else float("nan")
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        eval_loader = val_loader or train_loader
        if args.sample_every > 0 and epoch % args.sample_every == 0:
            row.update(
                _sample_action_summary(
                    model,
                    diffusion,
                    eval_loader,
                    device,
                    args.num_visual_samples,
                )
            )
        rows.append(row)
        _write_metrics_csv(save_dir / "losses.csv", rows)
        _plot_loss_curve(save_dir / "loss_curve.png", rows)
        _plot_action_stats(save_dir / "action_stats.png", rows)
        _plot_smoothness(save_dir / "smoothness_curve.png", rows)

        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if epoch % args.save_every == 0:
            _save_checkpoint(
                save_dir / f"checkpoint_epoch_{epoch}.pt",
                model,
                optimizer,
                diffusion,
                epoch,
                global_step,
                args,
                dataset,
            )
        if val_loader is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint(
                save_dir / "best.pt",
                model,
                optimizer,
                diffusion,
                epoch,
                global_step,
                args,
                dataset,
            )

    _save_checkpoint(save_dir / "last.pt", model, optimizer, diffusion, args.num_epochs, global_step, args, dataset)

    model.eval()
    with torch.no_grad():
        sample_batch = next(iter(val_loader or train_loader))
        sample_batch = _move_batch_to_device(sample_batch, device)
        generated = diffusion.sample(model, sample_batch["condition"][: min(16, sample_batch["condition"].shape[0])])
        torch.save(
            {
                "condition": sample_batch["condition"][: generated.shape[0]].cpu(),
                "generated_action_seq": generated.cpu(),
                "replay_action_seq": sample_batch["action_seq"][: generated.shape[0]].cpu(),
            },
            save_dir / "generated_samples.pt",
        )


if __name__ == "__main__":
    main()
