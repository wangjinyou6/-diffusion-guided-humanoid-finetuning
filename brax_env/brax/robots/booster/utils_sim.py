from ml_collections import config_dict
from jax import numpy as jp
import jax
from .utils import BoosterUtils as _BoosterUtils


class BoosterUtils(_BoosterUtils):
    """Simulation-specific Booster utils."""

    TRACKING_SIGMA = 0.1


    @staticmethod
    def reward_config() -> config_dict.ConfigDict:
        # Reward profile for sim fine-tuning.
        #
        # The original profile strongly shaped foot geometry while leaving most
        # smoothness/safety costs disabled.  This profile keeps command tracking
        # as the dominant objective, adds light regularization for smoother
        # motions, and relaxes foot-shape penalties so the policy can adapt its
        # gait during model-based fine-tuning.
        return config_dict.create(
            scales=config_dict.create(
                survival=0.25,
                tracking_lin_vel=0.0,  # 1.2
                tracking_lin_vel_x=1.0,
                tracking_lin_vel_y=1.0,
                tracking_ang_vel=2.0,  # original 0.5
                base_height=0.2,
                orientation=-5.0,
                torques=-1.0e-5,
                torque_tiredness=-5.0e-4,
                power=-1.0e-4,
                lin_vel_z=-0.05,
                ang_vel_xy=-0.02,
                dof_vel=-1.0e-5,
                dof_acc=-1.0e-8,
                root_acc=-1.0e-5,
                action_rate=-0.05,
                dof_pos_limits=-0.25,
                collision=-0.5,
                feet_slip=-0.1,
                feet_vel_z=0.0,  # -1.0 (disabled in Isaac config)
                feet_yaw_diff=-0.5,
                feet_yaw_mean=-0.5,
                feet_roll=-0.5,
                feet_distance=-5.0,
                feet_swing=3.0,
            ),
            tracking_sigma=BoosterUtils.TRACKING_SIGMA,
            base_height_target=0.65,
            swing_period=0.2,
            foot_collision_radius=0.1115,  # radius of the foot geom
        )

    def wm_noise_to_actor_noise(wm_noise: jp.ndarray, actor_state: jp.ndarray, key: jp.ndarray) -> jp.ndarray:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        actor_noise = jp.zeros_like(actor_state)
        actor_noise = actor_noise.at[BoosterUtils.actor_gravity_idxs].set(wm_noise[BoosterUtils.wm_gravity_idxs]    * jax.random.normal(k1, (3)))
        actor_noise = actor_noise.at[BoosterUtils.actor_base_ang_vel_idxs].set(wm_noise[BoosterUtils.wm_base_ang_vel_idxs]    * jax.random.normal(k2, (3)))
        actor_noise = actor_noise.at[BoosterUtils.actor_q_idxs].set(wm_noise[BoosterUtils.wm_q_idxs]  * jax.random.normal(k3, (BoosterUtils.action_size)))
        actor_noise = actor_noise.at[BoosterUtils.actor_qd_idxs].set(wm_noise[BoosterUtils.wm_qd_idxs]  * jax.random.normal(k4, (BoosterUtils.action_size)))
        return actor_noise


__all__ = ["BoosterUtils"]
