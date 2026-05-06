# Copyright (c) 2022-2026
# SPDX-License-Identifier: BSD-3-Clause

"""
Quadrotor Hover Environment — Isaac Lab (Direct RL)

Key design choices vs stock QuadcopterEnv:
  - Actions  : 4 normalized per-motor thrusts in [-1, 1]
                mapped to [0, F_max] individually, then mixed into
                net force (Z) and torques (roll, pitch, yaw) via
                the standard X-frame mixer matrix.
  - Obs (13) : linear velocity (3), angular velocity (3),
                projected gravity (3), position error in body frame (3),
                last action smoothness scalar (1)
  - Reward   : distance-to-hover (tanh) + alive bonus
                - lin_vel penalty - ang_vel penalty
                - tilt penalty - action-rate penalty
  - Goal     : fixed hover point at [env_origin + (0,0,1)] m
                (pure hover, not random position tracking)
"""

from __future__ import annotations

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip


# ---------------------------------------------------------------------------
# Crazyflie geometry constants (X-frame)
# ---------------------------------------------------------------------------
# arm length (centre to motor)  ~0.0397 m
# Motor layout (top view, CCW positive):
#
#       M0(CCW)  M1(CW)
#           \  /
#           /  \
#       M2(CW)  M3(CCW)
#
# Mixer matrix B (4x4): rows = [Fz, Tx, Ty, Tz], cols = motor 0-3
#
#   B = | 1      1      1      1   |   (total thrust)
#       | l/√2  -l/√2  -l/√2   l/√2|  (roll torque)
#       | l/√2   l/√2  -l/√2  -l/√2|  (pitch torque)
#       | kd    -kd     kd    -kd   |  (yaw torque, drag coeff ratio)

ARM = 0.0397
KD  = 0.005
L   = ARM / (2 ** 0.5)

# (4 outputs, 4 motors) — moved to device at runtime
MIXER = torch.tensor([
    [ 1.0,   1.0,   1.0,   1.0 ],   # Fz
    [ L,    -L,    -L,     L   ],   # Tx (roll)
    [ L,     L,    -L,    -L   ],   # Ty (pitch)
    [ KD,   -KD,    KD,   -KD  ],   # Tz (yaw)
], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@configclass
class QuadHoverEnvCfg(DirectRLEnvCfg):
    # timing
    episode_length_s: float = 12.0
    decimation: int = 2            # control at 50 Hz (sim at 100 Hz)

    # spaces
    action_space: int = 4          # 4 motor commands
    observation_space: int = 13
    state_space: int = 0

    debug_vis: bool = False

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    # robot
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    # max thrust per motor = thrust_to_weight * weight / 4
    thrust_to_weight: float = 1.9

    # reward scales
    distance_reward_scale: float     =  15.0
    alive_reward_scale: float        =   1.0
    lin_vel_penalty_scale: float     =  -0.05
    ang_vel_penalty_scale: float     =  -0.5
    tilt_penalty_scale: float        =  -0.5
    action_rate_penalty_scale: float =  -0.02


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class QuadHoverEnv(DirectRLEnv):
    cfg: QuadHoverEnvCfg

    def __init__(self, cfg: QuadHoverEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        n, d = self.num_envs, self.device

        self._actions      = torch.zeros(n, 4, device=d)
        self._prev_actions = torch.zeros(n, 4, device=d)
        self._thrust       = torch.zeros(n, 1, 3, device=d)
        self._moment       = torch.zeros(n, 1, 3, device=d)
        self._desired_pos_w = torch.zeros(n, 3, device=d)

        # mixer on device
        self._mixer = MIXER.to(d)   # (4,4)

        # physical props
        self._body_id      = self._robot.find_bodies("body")[0]
        self._robot_mass   = self._robot.root_physx_view.get_masses()[0].sum()
        gravity_mag        = torch.tensor(self.sim.cfg.gravity, device=d).norm()
        self._robot_weight = (self._robot_mass * gravity_mag).item()
        self._max_motor_f  = self.cfg.thrust_to_weight * self._robot_weight / 4.0

        # logging
        self._episode_sums = {
            k: torch.zeros(n, dtype=torch.float, device=d)
            for k in ["distance", "lin_vel", "ang_vel", "tilt", "action_rate", "alive", "yaw_rate"]
        }

    # ------------------------------------------------------------------
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self.cfg.terrain.num_envs    = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(
                global_prim_paths=[self.cfg.terrain.prim_path]
            )
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor):
        """
        Convert 4 normalised motor commands → wrench on body.

        actions in [-1,1]^4  →  motor_f in [0, F_max]
        mixed = MIXER @ motor_f  →  [Fz, Tx, Ty, Tz]
        """
        self._prev_actions = self._actions.clone()
        self._actions      = actions.clone().clamp(-1.0, 1.0)

        # [-1,1] → [0, F_max]
        motor_f = (self._actions + 1.0) * 0.5 * self._max_motor_f   # (N,4)

        # mix: (N,4) @ (4,4).T → (N,4) = [Fz, Tx, Ty, Tz]
        mixed = motor_f @ self._mixer.T

        self._thrust[:, 0, 2] = mixed[:, 0]    # Fz
        self._moment[:, 0, :] = mixed[:, 1:]   # Tx, Ty, Tz

    def _apply_action(self):
        self._robot.permanent_wrench_composer.set_forces_and_torques(
            body_ids=self._body_id,
            forces=self._thrust,
            torques=self._moment,
        )

    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        """
        13-dim observation:
          [0:3]  linear velocity (body frame)
          [3:6]  angular velocity (body frame)
          [6:9]  projected gravity (body frame)
          [9:12] position error (body frame)
          [12]   mean |delta_action| (smoothness signal)
        """
        pos_err_b, _ = subtract_frame_transforms(
            self._robot.data.root_pos_w,
            self._robot.data.root_quat_w,
            self._desired_pos_w,
        )
        action_rate = torch.mean(
            torch.abs(self._actions - self._prev_actions), dim=1, keepdim=True
        )
        obs = torch.cat([
            self._robot.data.root_lin_vel_b,        # 3
            self._robot.data.root_ang_vel_b,        # 3
            self._robot.data.projected_gravity_b,   # 3
            pos_err_b,                              # 3
            action_rate,                            # 1
        ], dim=-1)   # (N, 13)

        return {"policy": obs}

    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        dist = torch.linalg.norm(
            self._desired_pos_w - self._robot.data.root_pos_w, dim=1
        )
        dist_r = 1.0 - torch.tanh(dist / 0.8)

        lin_vel_sq = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1)
        ang_vel_sq = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)

        # tilt: proj_gravity[2] = -1 when upright, approaches 0 when horizontal
        tilt = 1.0 + self._robot.data.projected_gravity_b[:, 2]

        action_rate = torch.mean(
            torch.abs(self._actions - self._prev_actions), dim=1
        )

        dt = self.step_dt
        rewards = {
            "distance":    dist_r      * self.cfg.distance_reward_scale     * dt,
            "alive":       torch.ones(self.num_envs, device=self.device)
                                       * self.cfg.alive_reward_scale        * dt,
            "lin_vel":     lin_vel_sq  * self.cfg.lin_vel_penalty_scale     * dt,
            "ang_vel":     ang_vel_sq  * self.cfg.ang_vel_penalty_scale     * dt,
            "tilt":        tilt        * self.cfg.tilt_penalty_scale        * dt,
            "action_rate": action_rate * self.cfg.action_rate_penalty_scale * dt,
            "yaw_rate": torch.square(self._robot.data.root_ang_vel_b[:, 2]) * -0.5 * dt,
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        for k, v in rewards.items():
            if k in self._episode_sums:
                self._episode_sums[k] += v

        return reward

    # ------------------------------------------------------------------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        z       = self._robot.data.root_pos_w[:, 2]
        died    = (z < 0.1) | (z > 3.0)
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return died, timeout

    # ------------------------------------------------------------------
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        # logging
        extras = {}
        for k in self._episode_sums:
            avg = torch.mean(self._episode_sums[k][env_ids])
            extras[f"Episode_Reward/{k}"] = avg / self.max_episode_length_s
            self._episode_sums[k][env_ids] = 0.0
        extras["Episode_Termination/died"]    = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/timeout"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        self.extras["log"] = extras

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        if len(env_ids) == self.num_envs:
            self.episode_length_buf = torch.randint_like(
                self.episode_length_buf, high=int(self.max_episode_length)
            )

        # fixed hover target: env origin + [0, 0, 1.0]
        self._desired_pos_w[env_ids] = self._terrain.env_origins[env_ids].clone()
        self._desired_pos_w[env_ids, 2] += 1.0

        # reset actions
        self._actions[env_ids]      = 0.0
        self._prev_actions[env_ids] = 0.0

        # reset robot state
        joint_pos  = self._robot.data.default_joint_pos[env_ids]
        joint_vel  = self._robot.data.default_joint_vel[env_ids]
        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
