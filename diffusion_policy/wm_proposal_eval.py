"""Evaluate action-sequence proposal methods before SAC integration.

Step 6 from ``DIFFUSION_LIFT_PLAN.md``.

This script compares candidate action-sequence proposal distributions on the
same replay states:

- replay_future: the actual future action sequence from SAC replay
- random_uniform: action sequences sampled uniformly in the action range
- random_gaussian: replay-statistics Gaussian action sequences
- diffusion: action sequences sampled from the trained diffusion prior

If ``--wm_checkpoint`` is provided, the same candidates are also rolled out in
the pretrained world model and scored by predicted return.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

import dill
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BRAX_ROOT = _REPO_ROOT / "brax_env"
if str(_BRAX_ROOT) not in sys.path:
    sys.path.insert(0, str(_BRAX_ROOT))

from diffusion_policy.dataset import ActionSequenceDataset
from diffusion_policy.diffusion import GaussianDiffusionActionPrior
from diffusion_policy.networks import DiffusionMLP


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate diffusion proposals for WM use")
    parser.add_argument("--diffusion_checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, default=None, help="Replay log dir or buffer_data dir")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--env_name", type=str, default=None)
    parser.add_argument("--condition_key", type=str, default="state")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--max_shards", type=int, default=1)
    parser.add_argument("--max_transitions_per_shard", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_batches", type=int, default=20)
    parser.add_argument("--proposals_per_state", type=int, default=4)
    parser.add_argument("--action_clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--wm_checkpoint", type=str, default=None)
    parser.add_argument("--sac_checkpoint", type=str, default=None)
    parser.add_argument("--wm_batches", type=int, default=4)
    parser.add_argument("--actor_noise_std", type=float, default=0.10)
    parser.add_argument(
        "--skip_wm",
        action="store_true",
        help="Only run distribution/proposal diagnostics even if a WM checkpoint is given.",
    )
    return parser


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(device_arg)


def _load_diffusion(checkpoint_path: pathlib.Path, device: torch.device):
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
        num_timesteps=int(cfg.get("num_diffusion_steps", 1000)),
        beta_start=float(cfg.get("beta_start", 1e-4)),
        beta_end=float(cfg.get("beta_end", 2e-2)),
        action_clip=float(cfg.get("action_clip", 1.0)),
    ).to(device)
    diffusion.eval()
    return model, diffusion, cfg, checkpoint


def _move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device=device, dtype=torch.float32) for k, v in batch.items()}


def _smoothness(action_seq: torch.Tensor) -> torch.Tensor:
    if action_seq.shape[-2] < 2:
        return torch.zeros((), device=action_seq.device)
    return torch.mean(torch.square(action_seq[..., 1:, :] - action_seq[..., :-1, :]))


def _proposal_diversity(action_seq: torch.Tensor) -> float:
    """Mean variance over proposals for tensors shaped [B, K, H, A]."""
    if action_seq.ndim != 4 or action_seq.shape[1] <= 1:
        return 0.0
    return float(action_seq.var(dim=1).mean().detach().cpu())


def _flat_action_stats(prefix: str, action_seq: torch.Tensor, action_clip: float) -> Dict[str, float]:
    return {
        f"{prefix}/mean": float(action_seq.mean().detach().cpu()),
        f"{prefix}/std": float(action_seq.std().detach().cpu()),
        f"{prefix}/min": float(action_seq.min().detach().cpu()),
        f"{prefix}/max": float(action_seq.max().detach().cpu()),
        f"{prefix}/smoothness": float(_smoothness(action_seq).detach().cpu()),
        f"{prefix}/clip_fraction": float((action_seq.abs() >= action_clip * 0.999).float().mean().detach().cpu()),
        f"{prefix}/proposal_diversity": _proposal_diversity(action_seq),
    }


def _mse_to_replay(proposals: torch.Tensor, replay: torch.Tensor) -> Tuple[float, float]:
    """Returns average MSE and oracle best-of-K MSE against replay actions."""
    if proposals.ndim == 3:
        proposals = proposals[:, None]
    replay = replay[:, None]
    mse_per_proposal = torch.mean(torch.square(proposals - replay), dim=(-1, -2))
    return (
        float(mse_per_proposal.mean().detach().cpu()),
        float(mse_per_proposal.min(dim=1).values.mean().detach().cpu()),
    )


@torch.no_grad()
def _build_proposals(
    model: DiffusionMLP,
    diffusion: GaussianDiffusionActionPrior,
    batch: Dict[str, torch.Tensor],
    proposals_per_state: int,
    action_clip: float,
) -> Dict[str, torch.Tensor]:
    condition = batch["condition"]
    replay = batch["action_seq"]
    bsz, horizon, action_dim = replay.shape
    replay_mean = replay.mean(dim=(0, 1), keepdim=True)
    replay_std = replay.std(dim=(0, 1), keepdim=True).clamp_min(1e-4)

    random_uniform = torch.empty(
        (bsz, proposals_per_state, horizon, action_dim),
        device=replay.device,
        dtype=replay.dtype,
    ).uniform_(-action_clip, action_clip)

    random_gaussian = (
        torch.randn(
            (bsz, proposals_per_state, horizon, action_dim),
            device=replay.device,
            dtype=replay.dtype,
        )
        * replay_std[:, None]
        + replay_mean[:, None]
    ).clamp(-action_clip, action_clip)

    repeated_condition = condition[:, None, :].repeat(1, proposals_per_state, 1)
    repeated_condition = repeated_condition.reshape(bsz * proposals_per_state, -1)
    diffusion_samples = diffusion.sample(model, repeated_condition)
    diffusion_samples = diffusion_samples.reshape(bsz, proposals_per_state, horizon, action_dim)

    return {
        "replay_future": replay[:, None],
        "random_uniform": random_uniform,
        "random_gaussian": random_gaussian,
        "diffusion": diffusion_samples,
    }


def _append_metrics(
    all_metrics: Dict[str, List[float]],
    method: str,
    proposals: torch.Tensor,
    replay: torch.Tensor,
    action_clip: float,
) -> None:
    stats = _flat_action_stats(method, proposals, action_clip)
    mse, best_mse = _mse_to_replay(proposals, replay)
    stats[f"{method}/mse_to_replay"] = mse
    stats[f"{method}/best_of_k_mse_to_replay"] = best_mse
    for key, value in stats.items():
        all_metrics.setdefault(key, []).append(float(value))


def _mean_metrics(metrics: Dict[str, List[float]]) -> Dict[str, float]:
    return {key: float(np.mean(values)) for key, values in sorted(metrics.items())}


def _save_metrics(save_dir: pathlib.Path, metrics: Dict[str, float], stem: str) -> None:
    with open(save_dir / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(save_dir / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        for key, value in metrics.items():
            writer.writerow({"metric": key, "value": value})


def _plot_histogram(save_dir: pathlib.Path, samples: Dict[str, torch.Tensor]) -> None:
    plt.figure(figsize=(8, 4.5))
    for method, tensor in samples.items():
        values = tensor.detach().cpu().reshape(-1).numpy()
        plt.hist(values, bins=80, alpha=0.42, density=True, label=method)
    plt.xlabel("action value")
    plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "proposal_action_histogram.png", dpi=150)
    plt.close()


def _plot_smoothness(save_dir: pathlib.Path, metrics: Dict[str, float]) -> None:
    methods = sorted({key.split("/")[0] for key in metrics if key.endswith("/smoothness")})
    values = [metrics[f"{method}/smoothness"] for method in methods]
    plt.figure(figsize=(7, 4))
    plt.bar(methods, values)
    plt.ylabel("mean squared action delta")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(save_dir / "proposal_smoothness.png", dpi=150)
    plt.close()


def _resolve_env_and_robot(env_name: str):
    _install_lift_utils_types_shim()
    from brax.envs.g1_lowdim_joystick import G1LowDimJoystick
    from brax.envs.t1_lowdim_real_joystick import T1LowDimRealJoystick
    from brax.envs.t1_lowdim_sim_joystick import T1LowDimSimJoystick
    from brax.robots.booster.utils_real import BoosterUtils as T1RealUtils
    from brax.robots.booster.utils_sim import BoosterUtils as T1SimUtils
    from brax.robots.g1.utils import g1Utils
    from lift_configs import finetune_sac_config

    env_dict = {
        "G1LowDimJoystickFlatTerrain": G1LowDimJoystick,
        "G1LowDimJoystickRoughTerrain": G1LowDimJoystick,
        "T1LowDimSimFinetuneJoystickFlatTerrain": T1LowDimSimJoystick,
        "T1LowDimSimFinetuneJoystickRoughTerrain": T1LowDimSimJoystick,
        "T1LowDimRealFinetuneJoystickFlatTerrain": T1LowDimRealJoystick,
        "T1LowDimRealFinetuneJoystickRoughTerrain": T1LowDimRealJoystick,
    }
    robot_config_dict = {
        "G1LowDimJoystickFlatTerrain": g1Utils,
        "G1LowDimJoystickRoughTerrain": g1Utils,
        "T1LowDimSimFinetuneJoystickFlatTerrain": T1SimUtils,
        "T1LowDimSimFinetuneJoystickRoughTerrain": T1SimUtils,
        "T1LowDimRealFinetuneJoystickFlatTerrain": T1RealUtils,
        "T1LowDimRealFinetuneJoystickRoughTerrain": T1RealUtils,
    }
    if env_name not in env_dict:
        raise ValueError(f"Unsupported env_name={env_name}")

    cfg = finetune_sac_config(env_name)
    env_kwargs = cfg.finetune_env_config.to_dict()
    env = env_dict[env_name](backend="generalized", **env_kwargs)
    return env, robot_config_dict[env_name], cfg


def _install_lift_utils_types_shim() -> None:
    """Installs enough of ``lift_utils.types`` for py3.11 dill/JAX tooling.

    The original module defines Flax dataclasses with JAX array defaults that
    fail under this Python 3.11 environment. The replay and WM checkpoints only
    need names and simple containers during this offline evaluation.
    """
    if sys.version_info < (3, 11):
        import lift_utils.types  # noqa: F401
        return
    if "lift_utils.types" in sys.modules:
        return
    import collections
    import types as pytypes
    from typing import Any, Callable, Dict

    mod = pytypes.ModuleType("lift_utils.types")
    mod.PRNGKey = Any
    mod.Params = Any
    mod.Observation = Any
    mod.Action = Any
    mod.Reward = Any
    mod.Extra = Dict[str, Any]
    mod.Metrics = Dict[str, Any]
    mod.Policy = Callable[..., Any]
    mod.PolicyParams = Any
    mod.NetworkFactory = Callable[..., Any]
    mod.PreprocessObservationFn = Callable[..., Any]
    mod.ObservationSize = Any
    mod.Nest = Any
    mod.NestedArray = Any
    mod.identity_observation_preprocessor = lambda obs, params=None: obs
    mod.UInt64 = collections.namedtuple("UInt64", ["hi", "lo"])
    mod.SACTransition = collections.namedtuple(
        "SACTransition",
        ["observation", "action", "reward", "discount", "next_observation", "extras"],
    )
    sys.modules["lift_utils.types"] = mod


def _load_wm_model(env_name: str, wm_checkpoint: pathlib.Path):
    _install_lift_utils_types_shim()
    import jax
    import jax.numpy as jp
    from world_model import wm_base, wm_networks

    env, robot_config, cfg = _resolve_env_and_robot(env_name)
    with open(wm_checkpoint, "rb") as f:
        wm_training_state = dill.load(f)

    wm_obs_size = int(env.observation_size["wm_state"] * cfg.wm_config.wm_obs_history_length)
    wm_obs_size_per_step = wm_obs_size
    output_dim = (
        int(env.observation_size["privileged_state"])
        if cfg.dynamics_fn == "mbpo"
        else int(env.sys.qd_size())
    )
    dynamics_fn = env.make_ssrl_dynamics_fn(cfg.dynamics_fn)
    model_network = wm_networks.make_model_network(
        obs_size=wm_obs_size,
        output_dim=output_dim,
        hidden_size=cfg.world_model_config.hidden_size,
        ensemble_size=cfg.world_model_config.ensemble_size,
        num_elites=cfg.world_model_config.num_elites,
        probabilistic=cfg.world_model_config.model_probabilistic,
    )
    make_model = wm_networks.make_inference_fn(
        ensemble_model=model_network,
        preprocess_fn=wm_base.Scaler.transform,
        wm_obs_size=wm_obs_size,
        wm_obs_size_per_step=wm_obs_size_per_step,
        torque_dim=int(env.sys.qd_size()),
        wm_noise_to_actor_noise_fn=robot_config.wm_noise_to_actor_noise,
        dynamics_fn=dynamics_fn,
        reward_fn=env.compute_reward,
        plot_model_rollouts=True,
        robot_config=robot_config,
    )
    model = make_model((wm_training_state.scaler_params, wm_training_state.model_params))

    action_dim = int(env.action_size)
    qd_size = int(env.sys.qd_size())

    def zero_rew_info():
        return {
            "last_last_actions": jp.zeros((action_dim,)),
            "last_actions": jp.zeros((action_dim,)),
            "actions": jp.zeros((action_dim,)),
            "rigid_state_pos": jp.zeros((qd_size - 6 + 1, 3)),
            "rigid_state_lin_vel": jp.zeros((qd_size - 6 + 1, 3)),
            "rigid_state_ang_vel": jp.zeros((qd_size - 6 + 1, 3)),
            "rigid_state_rot": jp.zeros((qd_size - 6 + 1, 4)),
            "rigid_state_qdd": jp.zeros((qd_size,)),
            "ref_step": jp.zeros(()),
            "ref_motion_init_step": jp.zeros(()),
        }

    def rollout_one(wm_state0, action_seq, key):
        rew_info0 = zero_rew_info()

        def step_fn(carry, action_t):
            wm_state, rew_info, key = carry
            key, step_key = jax.random.split(key)
            next_wm, reward, next_rew_info, torque, sub_reward, next_obs, next_priv_obs = model(
                wm_state, action_t, rew_info, step_key
            )
            del torque, next_obs, next_priv_obs
            model_std = sub_reward.get("model_output_std", jp.zeros((1,)))
            return (next_wm, next_rew_info, key), (reward, jp.mean(model_std))

        (_, _, _), (rewards, model_stds) = jax.lax.scan(step_fn, (wm_state0, rew_info0, key), action_seq)
        return jp.sum(rewards), jp.mean(rewards), jp.mean(model_stds)

    return jax.jit(jax.vmap(rollout_one)), int(wm_obs_size)


def _load_actor_wm_rollout(
    env_name: str,
    wm_checkpoint: pathlib.Path,
    sac_checkpoint: pathlib.Path,
    horizon: int,
    actor_noise_std: float,
):
    import jax
    import jax.numpy as jp
    from policy_pretrain import sac_networks

    wm_rollout, _ = _load_wm_model(env_name, wm_checkpoint)
    del wm_rollout

    env, robot_config, cfg = _resolve_env_and_robot(env_name)
    with open(wm_checkpoint, "rb") as f:
        wm_training_state = dill.load(f)
    with open(sac_checkpoint, "rb") as f:
        sac_training_state = dill.load(f)

    from world_model import wm_base, wm_networks

    wm_obs_size = int(env.observation_size["wm_state"] * cfg.wm_config.wm_obs_history_length)
    wm_obs_size_per_step = wm_obs_size
    output_dim = (
        int(env.observation_size["privileged_state"])
        if cfg.dynamics_fn == "mbpo"
        else int(env.sys.qd_size())
    )
    dynamics_fn = env.make_ssrl_dynamics_fn(cfg.dynamics_fn)
    model_network = wm_networks.make_model_network(
        obs_size=wm_obs_size,
        output_dim=output_dim,
        hidden_size=cfg.world_model_config.hidden_size,
        ensemble_size=cfg.world_model_config.ensemble_size,
        num_elites=cfg.world_model_config.num_elites,
        probabilistic=cfg.world_model_config.model_probabilistic,
    )
    make_model = wm_networks.make_inference_fn(
        ensemble_model=model_network,
        preprocess_fn=wm_base.Scaler.transform,
        wm_obs_size=wm_obs_size,
        wm_obs_size_per_step=wm_obs_size_per_step,
        torque_dim=int(env.sys.qd_size()),
        wm_noise_to_actor_noise_fn=robot_config.wm_noise_to_actor_noise,
        dynamics_fn=dynamics_fn,
        reward_fn=env.compute_reward,
        plot_model_rollouts=True,
        robot_config=robot_config,
    )
    model = make_model((wm_training_state.scaler_params, wm_training_state.model_params))

    policy_network_factory = sac_networks.make_sac_networks
    if hasattr(cfg.rl_config, "network_factory"):
        network_factory_cfg = cfg.rl_config.network_factory
        policy_network_factory = lambda **kwargs: sac_networks.make_sac_networks(
            **kwargs,
            policy_hidden_layer_sizes=network_factory_cfg.policy_hidden_layer_sizes,
            q_hidden_layer_sizes=network_factory_cfg.q_hidden_layer_sizes,
            activation=network_factory_cfg.activation,
            compute_dtype=jp.float32 if cfg.rl_config.float32_compute_dtype else jp.float64,
            param_dtype=jp.float32 if cfg.rl_config.float32_param_dtype else jp.float64,
            last_layer_in_fp32=cfg.rl_config.last_layer_in_fp32,
        )
    sac_network = policy_network_factory(
        observation_size={
            "state": env.observation_size["state"] * cfg.wm_config.obs_history_length,
            "privileged_state": env.observation_size["privileged_state"] * cfg.wm_config.priv_obs_history_length,
            "wm_state": env.observation_size["wm_state"] * cfg.wm_config.wm_obs_history_length,
        },
        action_size=env.action_size,
    )
    make_policy = sac_networks.make_inference_fn(sac_network)
    policy = make_policy(
        (sac_training_state.normalizer_params, sac_training_state.policy_params),
        output_info=True,
        deterministic=False,
        robot_config=robot_config,
    )

    action_dim = int(env.action_size)
    qd_size = int(env.sys.qd_size())
    action_limit = jp.asarray(robot_config.policy_output_scale)

    def zero_rew_info():
        return {
            "last_last_actions": jp.zeros((action_dim,)),
            "last_actions": jp.zeros((action_dim,)),
            "actions": jp.zeros((action_dim,)),
            "rigid_state_pos": jp.zeros((qd_size - 6 + 1, 3)),
            "rigid_state_lin_vel": jp.zeros((qd_size - 6 + 1, 3)),
            "rigid_state_ang_vel": jp.zeros((qd_size - 6 + 1, 3)),
            "rigid_state_rot": jp.zeros((qd_size - 6 + 1, 4)),
            "rigid_state_qdd": jp.zeros((qd_size,)),
            "ref_step": jp.zeros(()),
            "ref_motion_init_step": jp.zeros(()),
        }

    def rollout_actor_one(actor_state0, wm_state0, key, add_noise: bool):
        obs = {
            "state": actor_state0,
            "wm_state": wm_state0,
            "privileged_state": jp.zeros((int(env.observation_size["privileged_state"]),)),
        }
        rew_info0 = zero_rew_info()

        def step_fn(carry, unused_t):
            obs, rew_info, key = carry
            key, policy_key, noise_key, model_key = jax.random.split(key, 4)
            action, policy_extras = policy(obs, policy_key)
            if add_noise:
                action = action + actor_noise_std * jax.random.normal(noise_key, action.shape)
                action = jp.clip(action, -action_limit, action_limit)
            next_wm, reward, next_rew_info, torque, sub_reward, next_obs, next_priv_obs = model(
                obs["wm_state"], action, rew_info, model_key
            )
            del torque, next_priv_obs
            model_std = sub_reward.get("model_output_std", jp.zeros((1,)))
            next_obs_dict = {
                "state": next_obs,
                "wm_state": next_wm,
                "privileged_state": obs["privileged_state"],
            }
            return (next_obs_dict, next_rew_info, key), (
                action,
                reward,
                jp.mean(model_std),
                policy_extras.get("std", jp.zeros((action_dim,))).mean(),
            )

        (_, _, _), (actions, rewards, model_stds, policy_stds) = jax.lax.scan(
            step_fn, (obs, rew_info0, key), jp.arange(horizon)
        )
        return actions, jp.sum(rewards), jp.mean(rewards), jp.mean(model_stds), jp.mean(policy_stds)

    actor_rollout = jax.jit(jax.vmap(lambda s, w, k: rollout_actor_one(s, w, k, False)))
    actor_noise_rollout = jax.jit(jax.vmap(lambda s, w, k: rollout_actor_one(s, w, k, True)))
    return actor_rollout, actor_noise_rollout


def _score_with_wm(
    wm_rollout,
    wm_states: torch.Tensor,
    proposals: Dict[str, torch.Tensor],
    seed: int,
) -> Dict[str, float]:
    import jax
    import jax.numpy as jp

    metrics: Dict[str, float] = {}
    wm_states_np = wm_states.detach().cpu().numpy().astype(np.float32)

    for method, action_seq in proposals.items():
        actions = action_seq
        if actions.ndim == 3:
            actions = actions[:, None]
        bsz, proposal_count, horizon, action_dim = actions.shape
        flat_actions = actions.reshape(bsz * proposal_count, horizon, action_dim)
        flat_states = wm_states_np[:, None, :].repeat(proposal_count, axis=1).reshape(
            bsz * proposal_count, wm_states_np.shape[-1]
        )
        keys = jax.random.split(jax.random.PRNGKey(seed + abs(hash(method)) % 10000), flat_actions.shape[0])
        returns, mean_rewards, model_stds = wm_rollout(
            jp.asarray(flat_states), jp.asarray(flat_actions.detach().cpu().numpy()), keys
        )
        returns_np = np.asarray(returns).reshape(bsz, proposal_count)
        mean_rewards_np = np.asarray(mean_rewards).reshape(bsz, proposal_count)
        model_stds_np = np.asarray(model_stds).reshape(bsz, proposal_count)

        metrics[f"{method}/wm_return_mean"] = float(np.mean(returns_np))
        metrics[f"{method}/wm_return_top1_mean"] = float(np.mean(np.max(returns_np, axis=1)))
        metrics[f"{method}/wm_return_std"] = float(np.std(returns_np))
        metrics[f"{method}/wm_step_reward_mean"] = float(np.mean(mean_rewards_np))
        metrics[f"{method}/wm_model_std_mean"] = float(np.mean(model_stds_np))

    return metrics


def _score_actor_with_wm(
    actor_rollout,
    actor_noise_rollout,
    actor_states: torch.Tensor,
    wm_states: torch.Tensor,
    replay_actions: torch.Tensor,
    proposals_per_state: int,
    action_clip: float,
    seed: int,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
    import jax
    import jax.numpy as jp

    actor_states_np = actor_states.detach().cpu().numpy().astype(np.float32)
    wm_states_np = wm_states.detach().cpu().numpy().astype(np.float32)
    bsz = actor_states_np.shape[0]
    repeated_actor_states = actor_states_np[:, None, :].repeat(proposals_per_state, axis=1).reshape(
        bsz * proposals_per_state, actor_states_np.shape[-1]
    )
    repeated_wm_states = wm_states_np[:, None, :].repeat(proposals_per_state, axis=1).reshape(
        bsz * proposals_per_state, wm_states_np.shape[-1]
    )

    outputs = {}
    metrics: Dict[str, float] = {}
    for method, rollout_fn, offset in (
        ("actor_wm", actor_rollout, 123),
        ("actor_noise_wm", actor_noise_rollout, 456),
    ):
        keys = jax.random.split(jax.random.PRNGKey(seed + offset), bsz * proposals_per_state)
        actions, returns, mean_rewards, model_stds, policy_stds = rollout_fn(
            jp.asarray(repeated_actor_states), jp.asarray(repeated_wm_states), keys
        )
        actions_t = torch.from_numpy(np.asarray(actions).copy()).to(dtype=torch.float32)
        actions_t = actions_t.reshape(bsz, proposals_per_state, actions_t.shape[-2], actions_t.shape[-1])
        outputs[method] = actions_t

        returns_np = np.asarray(returns).reshape(bsz, proposals_per_state)
        mean_rewards_np = np.asarray(mean_rewards).reshape(bsz, proposals_per_state)
        model_stds_np = np.asarray(model_stds).reshape(bsz, proposals_per_state)
        policy_stds_np = np.asarray(policy_stds).reshape(bsz, proposals_per_state)

        stats = _flat_action_stats(method, actions_t, action_clip)
        mse, best_mse = _mse_to_replay(actions_t, replay_actions.detach().cpu())
        stats[f"{method}/mse_to_replay"] = mse
        stats[f"{method}/best_of_k_mse_to_replay"] = best_mse
        stats[f"{method}/wm_return_mean"] = float(np.mean(returns_np))
        stats[f"{method}/wm_return_top1_mean"] = float(np.mean(np.max(returns_np, axis=1)))
        stats[f"{method}/wm_return_std"] = float(np.std(returns_np))
        stats[f"{method}/wm_step_reward_mean"] = float(np.mean(mean_rewards_np))
        stats[f"{method}/wm_model_std_mean"] = float(np.mean(model_stds_np))
        stats[f"{method}/policy_std_mean"] = float(np.mean(policy_stds_np))
        metrics.update(stats)

    return metrics, outputs


def main() -> None:
    args = _build_argparser().parse_args()
    _install_lift_utils_types_shim()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    save_dir = pathlib.Path(args.save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)

    model, diffusion, cfg, checkpoint = _load_diffusion(
        pathlib.Path(args.diffusion_checkpoint).expanduser().resolve(), device
    )
    data_path = args.data_path or cfg["data_path"]
    env_name = args.env_name or cfg["env_name"]
    horizon = int(args.horizon or checkpoint.get("horizon", cfg["horizon"]))

    state_dataset = ActionSequenceDataset(
        data_path=data_path,
        env_name=env_name,
        horizon=horizon,
        condition_key=args.condition_key,
        max_shards=args.max_shards,
        max_transitions_per_shard=args.max_transitions_per_shard,
    )
    wm_dataset = ActionSequenceDataset(
        data_path=data_path,
        env_name=env_name,
        horizon=horizon,
        condition_key="wm_state",
        max_shards=args.max_shards,
        max_transitions_per_shard=args.max_transitions_per_shard,
    )
    if len(state_dataset) != len(wm_dataset):
        raise RuntimeError("state and wm_state datasets produced different lengths")

    loader = DataLoader(state_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    wm_loader = DataLoader(wm_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    metric_lists: Dict[str, List[float]] = {}
    representative_samples: Dict[str, torch.Tensor] = {}
    wm_metric_lists: Dict[str, List[float]] = {}
    wm_rollout = None
    actor_rollout = None
    actor_noise_rollout = None
    if args.wm_checkpoint and not args.skip_wm:
        wm_rollout, _ = _load_wm_model(env_name, pathlib.Path(args.wm_checkpoint).expanduser().resolve())
        if args.sac_checkpoint:
            actor_rollout, actor_noise_rollout = _load_actor_wm_rollout(
                env_name=env_name,
                wm_checkpoint=pathlib.Path(args.wm_checkpoint).expanduser().resolve(),
                sac_checkpoint=pathlib.Path(args.sac_checkpoint).expanduser().resolve(),
                horizon=horizon,
                actor_noise_std=args.actor_noise_std,
            )

    for batch_idx, (batch, wm_batch) in enumerate(
        tqdm(zip(loader, wm_loader), total=min(args.num_batches, len(loader)), desc="proposal eval")
    ):
        if batch_idx >= args.num_batches:
            break
        batch = _move_batch(batch, device)
        proposals = _build_proposals(
            model,
            diffusion,
            batch,
            proposals_per_state=args.proposals_per_state,
            action_clip=args.action_clip,
        )
        for method, proposal in proposals.items():
            _append_metrics(metric_lists, method, proposal, batch["action_seq"], args.action_clip)
            if method not in representative_samples:
                representative_samples[method] = proposal[: min(64, proposal.shape[0])].detach().cpu()

        if wm_rollout is not None and batch_idx < args.wm_batches:
            wm_metrics = _score_with_wm(wm_rollout, wm_batch["condition"], proposals, args.seed + batch_idx * 997)
            for key, value in wm_metrics.items():
                wm_metric_lists.setdefault(key, []).append(value)

        if actor_rollout is not None and actor_noise_rollout is not None and batch_idx < args.wm_batches:
            actor_metrics, actor_samples = _score_actor_with_wm(
                actor_rollout=actor_rollout,
                actor_noise_rollout=actor_noise_rollout,
                actor_states=batch["condition"],
                wm_states=wm_batch["condition"],
                replay_actions=batch["action_seq"],
                proposals_per_state=args.proposals_per_state,
                action_clip=args.action_clip,
                seed=args.seed + batch_idx * 997,
            )
            for key, value in actor_metrics.items():
                wm_metric_lists.setdefault(key, []).append(value)
            for method, sample in actor_samples.items():
                if method not in representative_samples:
                    representative_samples[method] = sample[: min(64, sample.shape[0])].detach().cpu()

    metrics = _mean_metrics(metric_lists)
    if wm_metric_lists:
        metrics.update(_mean_metrics(wm_metric_lists))

    metrics.update(
        {
            "config/horizon": float(horizon),
            "config/proposals_per_state": float(args.proposals_per_state),
            "config/batches": float(min(args.num_batches, len(loader))),
            "config/wm_batches": float(min(args.wm_batches, len(loader)) if wm_metric_lists else 0),
        }
    )
    _save_metrics(save_dir, metrics, "proposal_metrics")
    torch.save(representative_samples, save_dir / "proposal_samples.pt")
    _plot_histogram(save_dir, representative_samples)
    _plot_smoothness(save_dir, metrics)

    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(f"Saved proposal evaluation to {save_dir}")
    for key in sorted(metrics):
        if "/" in key and not key.startswith("config/"):
            print(f"{key}: {metrics[key]:.6f}")


if __name__ == "__main__":
    main()
