# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import numpy as np
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform

from .smallball_env_cfg import SmallballEnvCfg


class SmallballEnv(DirectRLEnv):
    cfg: SmallballEnvCfg

    def __init__(self, cfg: SmallballEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        # 存储目标位置
        self.target_position = torch.tensor(self.cfg.target_position, device=self.device).repeat(self.num_envs, 1)

    def _setup_scene(self):
        # 创建球体
        self.ball = RigidObject(self.cfg.ball_cfg)
        # 创建目标点
        self.target = RigidObject(self.cfg.target_cfg)
        # 添加地面
        ground_cfg = GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.5,
                dynamic_friction=0.5,
                restitution=0.5
            )
        )
        spawn_ground_plane(prim_path="/World/ground", cfg=ground_cfg)
        
        # 克隆环境
        self.scene.clone_environments(copy_from_source=False)
        
        # CPU模拟时需要过滤碰撞
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        
        # 添加到场景
        self.scene.rigid_objects["ball"] = self.ball
        self.scene.rigid_objects["target"] = self.target
        
        # 添加灯光
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
    
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        forces = self.actions * 5.0
        self.ball.set_external_force_and_torque(forces, torch.zeros_like(forces), body_ids=0)

    def _apply_action(self) -> None:
        pass
        
    def _get_observations(self) -> dict:
        ball_pos   = self.ball.data.root_pos_w          # [num_envs, 3]
        ball_vel   = self.ball.data.root_lin_vel_w
        target_pos = self.target.data.root_pos_w
        obs = torch.cat([ball_pos, ball_vel, target_pos - ball_pos], dim=-1)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        ball_pos = self.ball.data.root_pos_w
        ball_vel = self.ball.data.root_lin_vel_w
        target_pos = self.target.data.root_pos_w
        total_reward = compute_ball_rewards(
            self.cfg.rew_scale_distance,
            self.cfg.rew_scale_goal_reached,
            self.cfg.rew_scale_action,
            self.cfg.rew_scale_alive,
            self.cfg.rew_scale_velocity,
            self.cfg.goal_threshold,
            ball_pos,
            target_pos,
            ball_vel,
            self.actions,
            self.reset_terminated,
        )
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        ball_pos = self.ball.data.root_pos_w
        target_pos = self.target.data.root_pos_w
        # 计算到目标的距离
        distances = torch.norm(ball_pos - target_pos, dim=1)
        
        # 超时
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        
        # 到达目标
        goal_reached = distances < self.cfg.goal_threshold
        
        # 超出范围
        out_of_bounds = torch.any(torch.abs(ball_pos) > self.cfg.max_distance, dim=1)
        
        # 终止条件：到达目标或超出范围
        terminated = goal_reached | out_of_bounds
        
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.ball._ALL_INDICES
        
        super()._reset_idx(env_ids)
        # 重置球体位置
        ball_pos = self.ball.data.default_root_state[env_ids, :3].clone() + self.scene.env_origins[env_ids,:3]
        # 确保采样后的形状正确
        ball_pos[:, 0] += sample_uniform(
            self.cfg.initial_position_range[0],
            self.cfg.initial_position_range[1],
            (len(env_ids),),
            ball_pos.device,
        )
        ball_pos[:, 1] += sample_uniform(  # Y位置随机
            self.cfg.initial_position_range[0],
            self.cfg.initial_position_range[1],
            (len(env_ids),),
            ball_pos.device,
        )
        
        # 重置球体速度为零
        ball_vel = torch.zeros_like(self.ball.data.default_root_state[env_ids, 7:10])
        
        # 设置球体状态
        self.ball.write_root_pose_to_sim(
            torch.cat([ball_pos, self.ball.data.default_root_state[env_ids, 3:7]], dim=1),
            env_ids
        )
        self.ball.write_root_velocity_to_sim(
            torch.cat([ball_vel, self.ball.data.default_root_state[env_ids, 10:13]], dim=1),
            env_ids
        )


@torch.jit.script
def compute_ball_rewards(
    rew_scale_distance: float,
    rew_scale_goal_reached: float,
    rew_scale_action: float,
    rew_scale_alive: float,
    rew_scale_velocity: float,
    goal_threshold: float,
    ball_pos: torch.Tensor,
    target_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    actions: torch.Tensor,
    reset_terminated: torch.Tensor,
):
    # 计算到目标的距离
     # 计算到目标的距离
    distances = torch.norm(ball_pos - target_pos, dim=1)
    
    # 距离奖励（负奖励，鼓励减少距离）
    rew_distance = rew_scale_distance * distances
    
    # 到达目标奖励
    goal_reached = distances < goal_threshold
    rew_goal = rew_scale_goal_reached * goal_reached.float()
    
    # 动作惩罚（鼓励使用较小的力）
    rew_action = rew_scale_action * torch.norm(actions, dim=1)
    
    # 存活奖励
    rew_alive = rew_scale_alive * (1.0 - reset_terminated.float())

    # 朝向目标的速度奖励
    direction_to_target = target_pos - ball_pos
    direction_normalized = direction_to_target / (torch.norm(direction_to_target, dim=-1, keepdim=True) + 1e-6)
    vel_dot_product = torch.sum(ball_vel * direction_normalized, dim=-1)
    rew_velocity = rew_scale_velocity * vel_dot_product
    
    # 总奖励
    total_reward = rew_distance + rew_goal + rew_action + rew_alive + rew_velocity
    
    return total_reward