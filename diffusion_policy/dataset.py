"""Dataset loader for diffusion action-prior training.

Step-1 implementation from ``DIFFUSION_LIFT_PLAN.md``:
- Load stage-1 replay shards from ``buffer_data/*.pkl``.
- Extract observation/action/next_observation transitions.
- Sample contiguous action sequences for offline diffusion training.
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import pathlib
import sys
import types as pytypes
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import dill
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
from jax import flatten_util
import numpy as np
import torch
from torch.utils.data import Dataset

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _install_lightweight_lift_utils_types() -> None:
    """Installs a minimal lift_utils.types shim for dill unpickling on py3.11."""
    if "lift_utils.types" in sys.modules:
        return
    mod = pytypes.ModuleType("lift_utils.types")
    mod.PRNGKey = np.ndarray
    sys.modules["lift_utils.types"] = mod


# Stage-1 SAC replay for current LIFT humanoid tasks uses 12-DoF actions and
# [state, privileged_state, wm_state] = [47, 55, 57] single-step vectors.
_ENV_SPECS: Dict[str, Dict[str, int]] = {
    "G1LowDimJoystickFlatTerrain": {"state": 47, "privileged_state": 55, "wm_state": 57, "action": 12},
    "G1LowDimJoystickRoughTerrain": {"state": 47, "privileged_state": 55, "wm_state": 57, "action": 12},
    "T1LowDimSimFinetuneJoystickFlatTerrain": {"state": 47, "privileged_state": 55, "wm_state": 57, "action": 12},
    "T1LowDimSimFinetuneJoystickRoughTerrain": {"state": 47, "privileged_state": 55, "wm_state": 57, "action": 12},
    "T1LowDimRealFinetuneJoystickFlatTerrain": {"state": 47, "privileged_state": 55, "wm_state": 57, "action": 12},
    "T1LowDimRealFinetuneJoystickRoughTerrain": {"state": 47, "privileged_state": 55, "wm_state": 57, "action": 12},
}


def _resolve_buffer_dir(data_path: str) -> str:
    """Accepts either a log dir containing ``buffer_data`` or buffer dir itself."""
    data_path = os.path.abspath(os.path.expanduser(data_path))
    if os.path.isdir(os.path.join(data_path, "buffer_data")):
        return os.path.join(data_path, "buffer_data")
    if os.path.isdir(data_path):
        return data_path
    raise FileNotFoundError(f"Invalid data_path: {data_path}")


def _build_unflatten_fn(env_name: str):
    """Builds replay-buffer ``_unflatten_fn`` matching stage-1 SAC shards."""
    if env_name not in _ENV_SPECS:
        raise ValueError(
            f"Unsupported env_name={env_name}. Expected one of {sorted(_ENV_SPECS.keys())}."
        )
    spec = _ENV_SPECS[env_name]
    state_dim = int(spec["state"])
    priv_state_dim = int(spec["privileged_state"])
    wm_state_dim = int(spec["wm_state"])
    action_size = int(spec["action"])

    dummy_obs = {
        "state": np.zeros((state_dim,), dtype=np.float32),
        "privileged_state": np.zeros((priv_state_dim,), dtype=np.float32),
        "wm_state": np.zeros((wm_state_dim,), dtype=np.float32),
    }
    dummy_action = np.zeros((action_size,), dtype=np.float32)
    dummy_extras = {
        "state_extras": {"truncation": np.array(0.0, dtype=np.float32)},
        "policy_extras": {
            "mean": np.zeros((action_size,), dtype=np.float32),
            "std": np.ones((action_size,), dtype=np.float32),
        },
    }

    dummy_transition = SACTransition(
        observation=dummy_obs,
        action=dummy_action,
        reward=np.array(0.0, dtype=np.float32),
        discount=np.array(0.0, dtype=np.float32),
        next_observation=dummy_obs,
        extras=dummy_extras,
    )
    _, unflatten_fn = flatten_util.ravel_pytree(dummy_transition)
    return jax.vmap(unflatten_fn), {
        "state_dim": state_dim,
        "wm_state_dim": wm_state_dim,
        "action_dim": int(action_size),
    }


def _to_numpy_tree(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


SACTransition = collections.namedtuple(
    "SACTransition",
    ["observation", "action", "reward", "discount", "next_observation", "extras"],
)


@dataclass
class _ShardData:
    conditions: np.ndarray
    actions: np.ndarray
    next_conditions: np.ndarray


class ActionSequenceDataset(Dataset):
    """Loads stage-1 replay shards and returns (condition, action_sequence).

    Each item:
      - ``condition``: current observation vector.
      - ``action_seq``: contiguous future action sequence with length ``horizon``.
      - ``next_condition``: one-step next observation vector (for diagnostics).
    """

    def __init__(
        self,
        data_path: str,
        env_name: str,
        horizon: int = 8,
        condition_key: str = "state",
        stride: int = 1,
        max_shards: Optional[int] = None,
        max_transitions_per_shard: Optional[int] = None,
        dtype: np.dtype = np.float32,
    ):
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        self.buffer_dir = _resolve_buffer_dir(data_path)
        self.horizon = int(horizon)
        self.condition_key = condition_key
        self.stride = int(stride)
        self.dtype = dtype

        self._unflatten_fn, self.feature_dims = _build_unflatten_fn(env_name)
        self._shards: List[_ShardData] = []
        self._sample_index: List[Tuple[int, int]] = []

        shard_paths = sorted(glob.glob(os.path.join(self.buffer_dir, "*_*.pkl")))
        if not shard_paths:
            raise FileNotFoundError(f"No shard files found under {self.buffer_dir}")
        if max_shards is not None:
            shard_paths = shard_paths[:max_shards]

        for shard_id, shard_path in enumerate(shard_paths):
            shard = self._load_single_shard(
                shard_path=shard_path,
                max_transitions=max_transitions_per_shard,
            )
            self._shards.append(shard)

            num_transitions = shard.actions.shape[0]
            num_sequences = (num_transitions - self.horizon) // self.stride + 1
            if num_sequences <= 0:
                continue
            for i in range(num_sequences):
                start = i * self.stride
                self._sample_index.append((shard_id, start))

        if not self._sample_index:
            raise ValueError(
                "No valid action sequences were built. "
                "Try smaller horizon or larger max_transitions_per_shard."
            )

    def _load_single_shard(self, shard_path: str, max_transitions: Optional[int]) -> _ShardData:
        _install_lightweight_lift_utils_types()
        with open(shard_path, "rb") as f:
            buffer_state = dill.load(f)

        data = np.asarray(buffer_state.data)
        insert_position = np.asarray(buffer_state.insert_position)
        sample_position = np.asarray(buffer_state.sample_position)

        # Keep one local-device replica when stage-1 replay was saved from pmap.
        if data.ndim == 3:
            data = data[0]
            insert_position = insert_position[0]
            sample_position = sample_position[0]

        insert_position = int(np.asarray(insert_position).item())
        sample_position = int(np.asarray(sample_position).item())
        buffer_capacity = int(data.shape[0])

        # Matches replay_buffers.QueueBase.size semantics while guarding bounds.
        buffer_size = max(0, min(buffer_capacity, insert_position - sample_position))
        if max_transitions is not None:
            buffer_size = min(buffer_size, int(max_transitions))
        if buffer_size == 0:
            raise ValueError(f"Shard has no readable transitions: {shard_path}")

        flat_data = np.asarray(data[:buffer_size])
        transitions = self._unflatten_fn(flat_data)
        transitions = _to_numpy_tree(transitions)

        conditions = np.asarray(transitions.observation[self.condition_key], dtype=self.dtype)
        actions = np.asarray(transitions.action, dtype=self.dtype)
        next_conditions = np.asarray(
            transitions.next_observation[self.condition_key], dtype=self.dtype
        )

        if conditions.ndim != 2:
            conditions = conditions.reshape((conditions.shape[0], -1))
        if next_conditions.ndim != 2:
            next_conditions = next_conditions.reshape((next_conditions.shape[0], -1))
        if actions.ndim != 2:
            actions = actions.reshape((actions.shape[0], -1))

        return _ShardData(
            conditions=conditions,
            actions=actions,
            next_conditions=next_conditions,
        )

    def __len__(self) -> int:
        return len(self._sample_index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        shard_id, start = self._sample_index[idx]
        shard = self._shards[shard_id]

        condition = shard.conditions[start]
        action_seq = shard.actions[start : start + self.horizon]
        next_condition = shard.next_conditions[start]

        return {
            "condition": torch.from_numpy(condition.copy()),
            "action_seq": torch.from_numpy(action_seq.copy()),
            "next_condition": torch.from_numpy(next_condition.copy()),
        }

    @property
    def action_dim(self) -> int:
        return int(self._shards[0].actions.shape[-1])

    @property
    def condition_dim(self) -> int:
        return int(self._shards[0].conditions.shape[-1])


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quick sanity check for ActionSequenceDataset")
    parser.add_argument("--data_path", type=str, required=True, help="Log dir or buffer_data dir")
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--condition_key", type=str, default="state")
    parser.add_argument("--max_shards", type=int, default=1)
    parser.add_argument("--max_transitions_per_shard", type=int, default=4096)
    return parser


def main():
    args = _build_argparser().parse_args()
    dataset = ActionSequenceDataset(
        data_path=args.data_path,
        env_name=args.env_name,
        horizon=args.horizon,
        condition_key=args.condition_key,
        max_shards=args.max_shards,
        max_transitions_per_shard=args.max_transitions_per_shard,
    )

    sample = dataset[0]
    print(f"Loaded samples: {len(dataset)}")
    print(f"condition_dim: {dataset.condition_dim}, action_dim: {dataset.action_dim}")
    print(f"condition shape: {tuple(sample['condition'].shape)}")
    print(f"action_seq shape: {tuple(sample['action_seq'].shape)}")


if __name__ == "__main__":
    main()
