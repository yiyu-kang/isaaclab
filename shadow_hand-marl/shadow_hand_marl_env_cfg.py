# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
from isaaclab_assets.robots.shadow_hand import SHADOW_HAND_CFG
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

@configclass
class ShadowHandMarlEnvCfg(DirectMARLEnvCfg):
    # env
    decimation = 2
    episode_length_s = 5.0
    # multi-agent specification and spaces definition
    possible_agents = ["arm", "hand"]
    action_spaces = {"arm": 7, "hand": 1}
    observation_spaces = {"arm": 9, "hand": 24}
    state_space = -1

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # robot(s)
    arm_cfg:ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="/World/envs/env_.*/Arm")
    hand_cfg: ArticulationCfg = SHADOW_HAND_CFG.replace(prim_path="/World/envs/env_.*/Hand")

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    # custom parameters/scales
    # - controllable joint
    arm_joint_names = ['panda_joint.*']
    hand_joint_names =[
        "robot0_WRJ.*",
        "robot0_FFJ.*",
        "robot0_MFJ.*",
        "robot0_RFJ.*",
        "robot0_LFJ.*",
        "robot0_THJ.*",
    ]
  
    # - action scale
    arm_action_scale = 0.05  
    hand_action_type = 'grip_scalar'  
    hand_action_smoothing = 0.2
    hand_pose_mapping = 'linear_interp'
    # - reward scales
    rew_scale_alive = 1.0
    rew_scale_terminated = -2.0
    rew_scale_arm_joint_vel = -0.01
    rew_scale_arm_action = -0.01
    rew_scale_hand_action = -0.01
    # - reset states/conditions
    arm_default_joint_pos = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    hand_default_joint_pos = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    hand_open_pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    hand_close_pose = [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
    # - termination conditions
    max_episode_length_s = 5.0  # deprecated, use episode_length_s above