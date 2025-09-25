# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
import pdb
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectMARLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

from .shadow_hand_marl_env_cfg import ShadowHandMarlEnvCfg


class ShadowHandMarlEnv(DirectMARLEnv):
    cfg: ShadowHandMarlEnvCfg

    def __init__(self, cfg: ShadowHandMarlEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        #状态缓存
        self.arm_joint_pos = self.arm.data.joint_pos
        self.arm_joint_vel = self.arm.data.joint_vel
        self.hand_joint_pos = self.hand.data.joint_pos
        self.hand_joint_vel = self.hand.data.joint_vel
        # pdb.set_trace()
    def _setup_scene(self):
        self.arm = Articulation(self.cfg.arm_cfg)
        self.hand = Articulation(self.cfg.hand_cfg)

        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        # add articulation to scene
        self.scene.articulations["arm"] = self.arm
        self.scene.articulations["hand"] = self.hand
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        self.actions = actions

    def _apply_action(self) -> None:
        # TODO(步骤2实现): 采用新控制方案
        # - Arm: 7维关节角增量，使用 cfg.arm_action_scale
        # - Hand: 1维抓取标量，通过 hand_open_pose/hand_close_pose 线性插值到20维关节
        # 本步骤暂时不做动作应用，避免旧API调用导致报错
        pass

    def _get_observations(self) -> dict[str, torch.Tensor]:
        # 修改(步骤1): 删除旧的 cart/pole/pendulum 索引与拼接逻辑，直接返回关节角
        # 与配置 observation_spaces 对齐：arm=7维，hand=20维
        observations = {
            "arm": self.arm.data.joint_pos,
            "hand": self.hand.data.joint_pos,
        }
        return observations

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        # 修改(步骤1): 暂时提供“存活奖励”占位，后续步骤3再加入速度/动作等权重项
        alive = torch.ones(self.num_envs, device=self.device)
        rew_alive = self.cfg.rew_scale_alive * alive
        return {"arm": rew_alive, "hand": rew_alive}

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        # 修改(步骤1): 仅基于 episode 长度进行超时终止；任务相关的越界终止后续步骤4再加入
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = {agent: torch.zeros_like(time_out, dtype=torch.bool) for agent in self.cfg.possible_agents}
        time_outs = {agent: time_out for agent in self.cfg.possible_agents}
        return terminated, time_outs

    def _reset_idx(self, env_ids: Sequence[int] | None):
        # 修改(步骤1): 重置逻辑改用 arm/hand 的默认/开掌姿态；移除 self.robot 与旧的初始角度扰动
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int64)
        super()._reset_idx(env_ids)



@torch.jit.script
def normalize_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@torch.jit.script
def compute_rewards(
    rew_scale_alive: float,
    rew_scale_terminated: float,
    rew_scale_cart_pos: float,
    rew_scale_cart_vel: float,
    rew_scale_pole_pos: float,
    rew_scale_pole_vel: float,
    rew_scale_pendulum_pos: float,
    rew_scale_pendulum_vel: float,
    cart_pos: torch.Tensor,
    cart_vel: torch.Tensor,
    pole_pos: torch.Tensor,
    pole_vel: torch.Tensor,
    pendulum_pos: torch.Tensor,
    pendulum_vel: torch.Tensor,
    reset_terminated: torch.Tensor,
):
    rew_alive = rew_scale_alive * (1.0 - reset_terminated.float())
    rew_termination = rew_scale_terminated * reset_terminated.float()
    rew_pole_pos = rew_scale_pole_pos * torch.sum(torch.square(pole_pos), dim=-1)
    rew_pendulum_pos = rew_scale_pendulum_pos * torch.sum(
        torch.square(pole_pos + pendulum_pos), dim=-1
    )
    rew_cart_vel = rew_scale_cart_vel * torch.sum(torch.abs(cart_vel), dim=-1)
    rew_pole_vel = rew_scale_pole_vel * torch.sum(torch.abs(pole_vel), dim=-1)
    rew_pendulum_vel = rew_scale_pendulum_vel * torch.sum(torch.abs(pendulum_vel), dim=-1)

    total_reward = {
        "arm": rew_alive + rew_termination + rew_pole_pos + rew_cart_vel + rew_pole_vel,
        "hand": rew_alive + rew_termination + rew_pendulum_pos + rew_pendulum_vel,
    }
    return total_reward