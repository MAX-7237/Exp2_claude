from legged_gym import LEGGED_GYM_ROOT_DIR, envs
import time
from collections import deque
import numpy as np
import os
import random

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import Tensor
from typing import Tuple, Dict

from legged_gym.utils.terrain import Terrain
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.math import wrap_to_pi, quat_apply_yaw
from legged_gym.utils.isaacgym_utils import get_euler_xyz as get_euler_xyz_in_tensor
from legged_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg


class LeggedRobot(BaseTask):
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        """Parses the provided config file,
            calls create_sim() (which creates, simulation and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done = True

    def step(self, actions):
        """Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """

        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        # step physics and render each frame
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.cfg.env.test:
                elapsed_time = self.gym.get_elapsed_time(self.sim)
                sim_time = self.gym.get_sim_time(self.sim)
                if sim_time - elapsed_time > 0:
                    time.sleep(sim_time - elapsed_time)

            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.post_physics_step()

        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def post_physics_step(self):
        """check terminations, compute observations and rewards
        calls self._post_physics_step_callback() for common computations
        calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)
        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_pos[:] = self.root_states[:, 0:3]
        self.base_quat[:] = self.root_states[:, 3:7]
        self.rpy[:] = get_euler_xyz_in_tensor(self.base_quat[:])
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        if self.cfg.domain_rand.push_robots:
            self._push_robots()

        self.compute_observations()  # in some cases a simulation step might be required to refresh some obs (for example body positions)

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

    def check_termination(self):
        """Check if environments need to be reset"""
        self.reset_buf = torch.any(
            torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.0, dim=1
        )

        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"] and hasattr(self, "terrain"):
            distance = torch.norm(self.root_states[:, :2] - self.env_origins[:, :2], dim=1)
            # §4：走穿判定阈值 = L_terrain / 2（半块长度，对齐 ETH 开源 legged_gym 原版）。
            # 起点在地形块中心，走 L/2 即到达本块 X 边界，避免跨入相邻地形块。
            # 与 legged_robot_locomotion_control 保持一致（environment/legged_robot.py:192）。
            distance_threshold = self.terrain.env_length / 2
            self.reset_buf |= distance > distance_threshold

        self.reset_buf |= torch.logical_or(torch.abs(self.rpy[:, 1]) > 1.0, torch.abs(self.rpy[:, 0]) > 0.8)
        # 这里必须使用>=, 否则会跑的超过最大步数
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length  # no terminal reward for time-outs
        self.reset_buf |= self.time_out_buf

    def reset_idx(self, env_ids):
        """Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return

        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            )
            self.episode_sums[key][env_ids] = 0.0
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        # update curriculum
        # DR curriculum (friction/push ramp) is gated by cfg.terrain.curriculum,
        # because it mutates env physics parameters.
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["update_terrain"] = 1
            self._update_terrain_curriculum(env_ids)

        # Terrain-difficulty monitoring metrics (difficulty_level / promotions /
        # demotions / walk_through_count / walk_through_rate / terrain_mode)
        # must ALWAYS be emitted, regardless of curriculum on/off or plane/trimesh,
        # so the dashboard never loses data. Inside the function, the actual
        # promote/demote action is further gated by cfg.terrain.curriculum.
        self._update_terrain_difficulty_curriculum(env_ids)

        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length == 0):
            self.update_command_curriculum(env_ids)

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        self._resample_commands(env_ids)

        if self.cfg.domain_rand.randomize_gains:
            new_randomized_gains = self.compute_randomized_gains(len(env_ids))
            self.randomized_p_gains[env_ids] = new_randomized_gains[0]
            self.randomized_d_gains[env_ids] = new_randomized_gains[1]

        # reset buffers
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1

    def compute_reward(self):
        """Compute rewards
        Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
        adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.0
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_observations(self):
        """Computes observations"""
        obs_parts = [
            self.base_lin_vel * self.obs_scales.lin_vel,
            self.base_ang_vel * self.obs_scales.ang_vel,
            self.projected_gravity,
            self.commands[:, :3] * self.commands_scale,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel,
            self.actions,
        ]

        self.obs_buf = torch.cat(obs_parts, dim=-1)

        # 构造特权观测（critic 观测），仅当启用了 privileged_obs_buf 时生效
        # 参照 legged_robot_locomotion_control 实现，按 4+48+187+12+8=259 维拼接
        # 注意：拼接顺序决定最终布局，新 cat 项永远放在最前
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.cat(obs_parts, dim=-1)

            if self.cfg.terrain.measure_heights:
                heights = (
                    torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.0)
                    * self.obs_scales.height_measurements
                )
                self.privileged_obs_buf = torch.cat((self.privileged_obs_buf, heights), dim=-1)

            if self.cfg.domain_rand.randomize_friction:
                self.privileged_obs_buf = torch.cat((self.randomized_frictions, self.privileged_obs_buf), dim=-1)
            else:
                zero_friction = torch.zeros(self.num_envs, 1, device=self.device)
                self.privileged_obs_buf = torch.cat((zero_friction, self.privileged_obs_buf), dim=-1)

            if self.cfg.domain_rand.randomize_restitution:
                self.privileged_obs_buf = torch.cat((self.randomized_restitutions, self.privileged_obs_buf), dim=-1)
            else:
                zero_restitution = torch.zeros(self.num_envs, 1, device=self.device)
                self.privileged_obs_buf = torch.cat((zero_restitution, self.privileged_obs_buf), dim=-1)

            if self.cfg.domain_rand.randomize_base_mass:
                self.privileged_obs_buf = torch.cat((self.randomized_added_masses, self.privileged_obs_buf), dim=-1)
            else:
                zero_mass = torch.zeros(self.num_envs, 1, device=self.device)
                self.privileged_obs_buf = torch.cat((zero_mass, self.privileged_obs_buf), dim=-1)

            if self.cfg.domain_rand.randomize_com_pos:
                self.privileged_obs_buf = torch.cat((self.randomized_com_pos * 20, self.privileged_obs_buf), dim=-1)
            else:
                zero_com_pos = torch.zeros(self.num_envs, 1, device=self.device)
                self.privileged_obs_buf = torch.cat((zero_com_pos, self.privileged_obs_buf), dim=-1)

            # contact_force: 四足底部力传感器读数，共 4*3=12 维
            contact_force = self.sensor_forces.flatten(1) * 0.005
            self.privileged_obs_buf = torch.cat((contact_force, self.privileged_obs_buf), dim=-1)
            contact_flag = torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1
            self.privileged_obs_buf = torch.cat((contact_flag, self.privileged_obs_buf), dim=-1)

        # add noise if needed
        # 注意：noise_scale_vec 是按 obs_buf 的维度构造的，与 privileged_obs_buf 维度不一致，
        # 因此仅对 obs_buf 加噪；privileged_obs_buf 作为 critic 观测保留真值（asymmetric AC 常见做法）
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

    def create_sim(self):
        """Creates simulation, terrain and evironments"""
        self.up_axis_idx = 2  # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(
            self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params
        )
        # self._create_ground_plane()

        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ["heightfield", "trimesh"]:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type == "plane":
            self._create_ground_plane()
        elif mesh_type == "heightfield":
            self._create_heightfield()
        elif mesh_type == "trimesh":
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()

    def _create_heightfield(self):
        """Adds a heightfield terrain to the simulation, sets parameters based on the cfg."""
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.terrain.cfg.horizontal_scale
        hf_params.row_scale = self.terrain.cfg.horizontal_scale
        hf_params.vertical_scale = self.terrain.cfg.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows
        hf_params.transform.p.x = -self.terrain.cfg.border_size
        hf_params.transform.p.y = -self.terrain.cfg.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        print(self.terrain.heightsamples.shape, hf_params.nbRows, hf_params.nbColumns)

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples.T, hf_params)
        self.height_samples = (
            torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)
        )

    def _create_trimesh(self):
        """Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        #"""
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(
            self.sim, self.terrain.vertices.flatten(order="C"), self.terrain.triangles.flatten(order="C"), tm_params
        )
        self.height_samples = (
            torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)
        )

    def set_camera(self, position, lookat):
        """Set camera position and direction"""
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    # ------------- Callbacks --------------
    def _process_rigid_shape_props(self, props, env_id):
        """Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        if self.cfg.domain_rand.randomize_friction:
            if env_id == 0:
                # prepare friction randomization
                friction_range = self.cfg.domain_rand.friction_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(
                    friction_range[0], friction_range[1], (num_buckets, 1), device="cpu"
                )
                self.friction_coeffs = friction_buckets[bucket_ids]

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
                self.randomized_frictions[env_id] = self.friction_coeffs[env_id]

        if self.cfg.domain_rand.randomize_restitution:
            rng = self.cfg.domain_rand.restitution_range
            self.randomized_restitutions[env_id] = np.random.uniform(rng[0], rng[1])
            for s in range(len(props)):
                props[s].restitution = self.randomized_restitutions[env_id]
        return props

    def _process_dof_props(self, props, env_id):
        """Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id == 0:
            self.dof_pos_limits = torch.zeros(
                self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False
            )
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        return props

    def _process_rigid_body_props(self, props, env_id):
        # if env_id==0:
        #     sum = 0
        #     for i, p in enumerate(props):
        #         sum += p.mass
        #         print(f"Mass of body {i}: {p.mass} (before randomization)")
        #     print(f"Total mass {sum} (before randomization)")
        # randomize base mass
        if self.cfg.domain_rand.randomize_base_mass:
            rng = self.cfg.domain_rand.added_mass_range
            added_mass = np.random.uniform(rng[0], rng[1])
            self.randomized_added_masses[env_id] = added_mass
            props[0].mass += added_mass

        if self.cfg.domain_rand.randomize_com_pos:
            rng = self.cfg.domain_rand.com_pos_range
            com_pos = np.random.uniform(rng[0], rng[1])
            self.randomized_com_pos[env_id] = com_pos
            props[0].com += gymapi.Vec3(com_pos, 0, 0)

        if self.cfg.domain_rand.randomize_link_mass:
            rng = self.cfg.domain_rand.link_mass_range
            for i in range(1, len(props)):
                props[i].mass = props[i].mass * np.random.uniform(rng[0], rng[1])

        return props

    def _post_physics_step_callback(self):
        """Callback called before computing terminations, rewards, and observations
        Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        env_ids = (
            (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0)
            .nonzero(as_tuple=False)
            .flatten()
        )

        if len(env_ids) > 0 and (self.common_step_counter % int(self.resample_commands_interval) == 0):
            self._resample_commands(env_ids)

        if self.cfg.commands.heading_command:
            if hasattr(self.cfg.terrain, "terrain_proportions") and len(self.cfg.terrain.terrain_proportions) > 0:
                # terrain_proportions is length-5; plane proportion is the remainder (1 - sum).
                plane_ratio = max(0.0, 1.0 - sum(self.cfg.terrain.terrain_proportions))
                flat_idx = int(self.num_envs * (1 - plane_ratio) + 1)
            else:
                flat_idx = self.num_envs
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:flat_idx, 1], forward[:flat_idx, 0])
            self.commands[:flat_idx, 2] = torch.clip(0.5 * wrap_to_pi(self.commands[:flat_idx, 3] - heading), -1.0, 1.0)

        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()

    def _resample_commands(self, env_ids):
        """Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        self.commands[env_ids, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0],
            self.command_ranges["lin_vel_x"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.command_ranges["lin_vel_y"][0],
            self.command_ranges["lin_vel_y"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(
                self.command_ranges["heading"][0],
                self.command_ranges["heading"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(
                self.command_ranges["ang_vel_yaw"][0],
                self.command_ranges["ang_vel_yaw"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)

        if (
            hasattr(self.cfg.terrain, "terrain_proportions")
            and len(self.cfg.terrain.terrain_proportions) > 0
            and "flat_lin_vel_x" in self.command_ranges
            and "flat_lin_vel_y" in self.command_ranges
            and "flat_ang_vel_yaw" in self.command_ranges
        ):
            # terrain_proportions is length-5; plane proportion is the remainder (1 - sum).
            plane_ratio = max(0.0, 1.0 - sum(self.cfg.terrain.terrain_proportions))
            flat_idx = int(self.num_envs * (1 - plane_ratio) + 1)
            flat_env_ids = env_ids[torch.where(env_ids >= flat_idx)]
            if len(flat_env_ids) > 0:
                self.commands[flat_env_ids, 0] = torch_rand_float(
                    self.command_ranges["flat_lin_vel_x"][0],
                    self.command_ranges["flat_lin_vel_x"][1],
                    (len(flat_env_ids), 1),
                    device=self.device,
                ).squeeze(1)
                self.commands[flat_env_ids, 1] = torch_rand_float(
                    self.command_ranges["flat_lin_vel_y"][0],
                    self.command_ranges["flat_lin_vel_y"][1],
                    (len(flat_env_ids), 1),
                    device=self.device,
                ).squeeze(1)
                self.commands[flat_env_ids, 2] = torch_rand_float(
                    self.command_ranges["flat_ang_vel_yaw"][0],
                    self.command_ranges["flat_ang_vel_yaw"][1],
                    (len(flat_env_ids), 1),
                    device=self.device,
                ).squeeze(1)

        # set small commands to zero
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

    def _compute_torques(self, actions):
        """Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        # pd controller
        actions_scaled = actions * self.cfg.control.action_scale
        control_type = self.cfg.control.control_type

        if self.cfg.domain_rand.randomize_gains:
            p_gains = self.randomized_p_gains
            d_gains = self.randomized_d_gains
        else:
            p_gains = self.p_gains
            d_gains = self.d_gains

        if control_type == "P":
            torques = p_gains * (actions_scaled + self.default_dof_pos - self.dof_pos) - d_gains * self.dof_vel
        elif control_type == "V":
            torques = (
                p_gains * (actions_scaled - self.dof_vel)
                - d_gains * (self.dof_vel - self.last_dof_vel) / self.sim_params.dt
            )
        elif control_type == "T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reset_dofs(self, env_ids):
        """Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(
            0.5, 1.5, (len(env_ids), self.num_dof), device=self.device
        )
        self.dof_vel[env_ids] = 0.0

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32)
        )

    def _reset_root_states(self, env_ids):
        """Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            # 自适应起点扰动半径：默认 ±1m（legged_gym 原值，与 terrain_length=8 对应 ±12.5%）
            # 当 terrain_length < 8 时按比例缩小，保持"起点占地形长度的比例 ≤ 12.5%"，
            # 避免 terrain_length=4 时 ±1m 扰动占地形 ±25% 导致狗子出生就贴近地形边界
            # 以及 net_displacement=L_terrain 走穿判定口径偏离地形实际长度的问题。
            # 公式：radius = min(1.0, terrain_length * 0.125)
            #   terrain_length=8 -> 1.0m（行为不变）
            #   terrain_length=6 -> 0.75m
            #   terrain_length=4 -> 0.5m
            terrain_length = float(getattr(self.cfg.terrain, "terrain_length", 8.0))
            spawn_noise_radius = min(1.0, max(0.1, terrain_length * 0.125))
            self.root_states[env_ids, :2] += torch_rand_float(
                -spawn_noise_radius,
                spawn_noise_radius,
                (len(env_ids), 2),
                device=self.device,
            )  # xy position within spawn_noise_radius of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(
            -0.5, 0.5, (len(env_ids), 6), device=self.device
        )  # [7:10]: lin vel, [10:13]: ang vel
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _push_robots(self):
        """Random pushes the robots. Emulates an impulse by setting a randomized base velocity."""
        env_ids = torch.arange(self.num_envs, device=self.device)
        push_env_ids = env_ids[self.episode_length_buf[env_ids] % int(self.cfg.domain_rand.push_interval) == 0]
        if len(push_env_ids) == 0:
            return
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[push_env_ids, 7:9] = torch_rand_float(
            -max_vel, max_vel, (len(push_env_ids), 2), device=self.device
        )  # lin vel x/y

        env_ids_int32 = push_env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _update_terrain_curriculum(self, env_ids):
        """Terrain curriculum for domain randomisation.

        Progressively increase domain-randomisation intensity
        (push velocity, friction range) based on average survival ratio,
        so training starts easy and gets harder over time.

        Curriculum level ∈ [0, max_level]. Each level linearly scales:
          - max_push_vel_xy:  push_vel_start  → push_vel_end
          - friction_range:   [fric_high_start, fric_high_start] → [fric_low_end, fric_high_end]

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        if not self.init_done:
            return

        # --- lazy initialisation of curriculum state ---
        if not hasattr(self, "_terrain_curriculum_level"):
            self._terrain_curriculum_level = 0
            self._terrain_curriculum_max_level = getattr(self.cfg.terrain, "max_curriculum_level", 10)
            # sliding window for stable evaluation
            window_size = getattr(self.cfg.terrain, "curriculum_window_size", 50)
            self._tc_survival_window = deque(maxlen=window_size)
            # push velocity ramp
            self._tc_push_vel_start = 0.2
            self._tc_push_vel_end = getattr(self.cfg.domain_rand, "max_push_vel_xy", 1.0)
            # friction ramp — start from narrow range for smooth transition
            default_fric_start = [0.9, 1.1]
            self._tc_fric_start = list(getattr(self.cfg.terrain, "curriculum_friction_start", default_fric_start))
            # save original friction_range before curriculum modifies it
            self._tc_fric_end = list(getattr(self.cfg.domain_rand, "friction_range", [0.5, 1.25]))
            # thresholds
            self._tc_promote_threshold = getattr(self.cfg.terrain, "curriculum_promote_threshold", 0.8)
            self._tc_demote_threshold = getattr(self.cfg.terrain, "curriculum_demote_threshold", 0.3)
            # auto-enable randomize_friction when curriculum is active
            if not self.cfg.domain_rand.randomize_friction:
                self.cfg.domain_rand.randomize_friction = True
            self._tc_friction_enabled = True
            # ensure friction_coeffs exists (may be missing if
            # randomize_friction was False during env creation)
            if not hasattr(self, "friction_coeffs"):
                self.friction_coeffs = torch.ones(self.num_envs, 1, device=torch.device("cpu"))

        # --- accumulate survival ratios into sliding window ---
        survival_ratio = self.episode_length_buf[env_ids].float() / self.max_episode_length
        self._tc_survival_window.extend(survival_ratio.tolist())
        avg_survival = (
            sum(self._tc_survival_window) / len(self._tc_survival_window) if len(self._tc_survival_window) > 0 else 0.0
        )

        max_lvl = self._terrain_curriculum_max_level
        old_level = self._terrain_curriculum_level

        if avg_survival > self._tc_promote_threshold and old_level < max_lvl:
            self._terrain_curriculum_level = min(old_level + 1, max_lvl)
        elif avg_survival < self._tc_demote_threshold and old_level > 0:
            self._terrain_curriculum_level = max(old_level - 1, 0)

        # --- apply current level to domain-rand parameters ---
        t = self._terrain_curriculum_level / max(max_lvl, 1)

        cur_push_vel = self._tc_push_vel_start + t * (self._tc_push_vel_end - self._tc_push_vel_start)
        self.cfg.domain_rand.max_push_vel_xy = cur_push_vel

        ## 0.9 → 0.7（逐步降低下界）
        cur_fric_lo = self._tc_fric_start[0] + t * (self._tc_fric_end[0] - self._tc_fric_start[0])
        # 1.1 → 1.35（逐步提高上界）
        cur_fric_hi = self._tc_fric_start[1] + t * (self._tc_fric_end[1] - self._tc_fric_start[1])
        self.cfg.domain_rand.friction_range = [cur_fric_lo, cur_fric_hi]

        # --- resample friction & write back to physics engine ONLY when level changed ---
        # 性能优化：Isaac Gym 的 get/set_actor_rigid_shape_properties 是同步阻塞 GPU API，
        # 每次 reset 对所有 env 循环调用会频繁 flush PhysX pipeline，随 curriculum 升级后
        # reset 数量增多会导致单 step 耗时线性累积。
        # 由于 friction_range 仅在 level 变化时才改变，level 不变时写回完全是冗余操作，
        # 因此只在 level 真正升/降级时对全部 env 批量刷新一次 friction。
        level_changed = self._terrain_curriculum_level != old_level
        if self._tc_friction_enabled and level_changed:
            all_env_ids = range(self.num_envs)
            new_friction_all = torch_rand_float(cur_fric_lo, cur_fric_hi, (self.num_envs, 1), device="cpu")
            for eid in all_env_ids:
                self.friction_coeffs[eid] = new_friction_all[eid]
                env_handle = self.envs[eid]
                actor_handle = self.actor_handles[eid]
                props = self.gym.get_actor_rigid_shape_properties(env_handle, actor_handle)
                for s in range(len(props)):
                    props[s].friction = new_friction_all[eid].item()
                self.gym.set_actor_rigid_shape_properties(env_handle, actor_handle, props)

        # --- log to extras ---
        # 参照 legged_robot_locomotion_control：上报 terrain_level（每个 env 的地形难度等级）
        # 和 terrain_curriculum（DR curriculum 全局等级），方便在监控面板查看训练进度
        self.extras["episode"]["terrain_curriculum_level"] = self._terrain_curriculum_level
        self.extras["episode"]["terrain_curriculum"] = self._terrain_curriculum_level
        self.extras["episode"]["terrain_curriculum_t"] = t
        self.extras["episode"]["avg_survival"] = avg_survival
        self.extras["episode"]["cur_push_vel_xy"] = cur_push_vel
        self.extras["episode"]["cur_friction_range"] = [cur_fric_lo, cur_fric_hi]
        # 注意：terrain_level（每个 env 当前的地形难度等级）不在此处上报。
        # 它由 scoring 系统在 tools/isaac_env/envs/go2/go2_educational_env.py::collect_episode_data
        # 中通过 scores["terrain_level"] 采集，然后由 scoring/minute_reporter 上报到 kaiwu_terrain_level，
        # 避免与 workflow 侧重复上报导致监控面板出现两条线。

    def _update_terrain_difficulty_curriculum(self, env_ids):
        """Terrain difficulty curriculum for rough terrain.

        Each agent maintains its own terrain difficulty level (row index).
        At the end of each episode, agents are promoted/demoted based on
        their survival performance and whether they walked through the terrain.

        Promotion condition:
            walk_through == True  OR  survival_steps >= max_step * move_up_threshold (default 0.8)
        Demotion condition:
            (NOT walk_through) AND survival_steps < max_step * move_down_threshold (default 0.2)
        Level range: [0, num_rows - 1]

        Walk-through criterion (aligned with scoring side):
          Preferred: ``cumulative_forward_distance`` (累积正向 Δx) ``>= L_terrain``
          Fallback:  ``root_x - env_origin_x >= L_terrain`` (when subclass does not track
                     ``cumulative_forward_distance``, e.g. base class direct use).
        This ensures that an agent which quickly crosses the terrain is promoted even if
        episode_length_buf < max_step * move_up_threshold.

        Args:
            env_ids (List[int]): ids of environments being reset

        Note:
            In plane mode, there is no physical terrain to switch; however we still
            run this function to emit monitoring metrics (walk_through_count,
            terrain_difficulty_level/promotions/demotions) so the dashboard has data
            for local self-tests. The ``_update_env_terrain_origin`` call is
            internally a no-op under plane mode, so no side effect on simulation.
        """
        if not self.init_done:
            return
        # Plane mode is allowed to flow through so monitoring metrics are emitted.
        # _update_env_terrain_origin() is a no-op for plane internally.

        # --- lazy initialisation of terrain difficulty state ---
        if not hasattr(self, "_terrain_difficulty_levels"):
            # Initialize terrain difficulty levels for all environments
            max_init_level = getattr(self.cfg.terrain, "max_init_terrain_level", 5)
            num_rows = getattr(self.cfg.terrain, "num_rows", 10)

            # Randomly initialize difficulty levels within max_init_terrain_level
            self._terrain_difficulty_levels = torch.randint(0, max_init_level + 1, (self.num_envs,), device=self.device)

            # Set thresholds
            self._move_up_threshold = getattr(self.cfg.terrain, "move_up_threshold", 0.8)
            self._move_down_threshold = getattr(self.cfg.terrain, "move_down_threshold", 0.2)
            self._max_terrain_level = num_rows - 1  # 0-indexed levels

        # --- pre-compute walk-through mask for this reset batch (vectorised) ---
        # L_terrain: current terrain block X length. Fallback to cfg.terrain.terrain_length when unavailable.
        terrain_length = getattr(getattr(self, "terrain", None), "env_length", None)
        if terrain_length is None or terrain_length <= 0:
            terrain_length = float(getattr(self.cfg.terrain, "terrain_length", 8.0))
        terrain_length = float(terrain_length)
        # §4：走穿判定 = "净位移 x_current - x_init >= L_terrain / 2"（半块长度，对齐 ETH 开源 legged_gym 原版）
        walk_through_threshold = terrain_length / 2
        env_ids_tensor = (
            env_ids
            if isinstance(env_ids, torch.Tensor)
            else torch.as_tensor(list(env_ids), device=self.device, dtype=torch.long)
        )
        # §5：距离分用"累加正向位移"、任务完成/走穿判定用"净位移"，两者解耦。
        # 此处为走穿判定，严格用净位移 dx = x_current - x_init。
        # x_init 优先取 episode_start_pos_x（子类维护的实际起始位置），fallback 到 env_origins（地形块中心）。
        # episode_start_pos_x 由子类在 _reset_root_states 之后刷新，精确消除 ±1m 起始扰动误差。
        x_init = getattr(self, "episode_start_pos_x", None)
        if x_init is not None:
            forward_dist = self.root_states[env_ids_tensor, 0] - x_init[env_ids_tensor]
        else:
            forward_dist = self.root_states[env_ids_tensor, 0] - self.env_origins[env_ids_tensor, 0]
        walk_through_mask = forward_dist >= walk_through_threshold

        # --- update terrain difficulty for each environment ---
        # Actual promote/demote is gated by cfg.terrain.curriculum.
        # When curriculum=false, we still evaluate walk_through_mask / promotion_mask /
        # demotion_mask for monitoring, but do not mutate difficulty levels.
        curriculum_on = bool(getattr(self.cfg.terrain, "curriculum", False))
        for idx, env_id in enumerate(env_ids):
            env_id = int(env_id)
            current_level = self._terrain_difficulty_levels[env_id]
            survival_steps = self.episode_length_buf[env_id]
            max_steps = self.max_episode_length
            walked_through = bool(walk_through_mask[idx].item())

            # Promotion condition: walk-through OR survived long enough
            promote = walked_through or (survival_steps >= max_steps * self._move_up_threshold)
            # Demotion condition: did NOT walk through AND survived too short
            demote = (not walked_through) and (survival_steps < max_steps * self._move_down_threshold)

            if curriculum_on:
                if promote and current_level < self._max_terrain_level:
                    self._terrain_difficulty_levels[env_id] = min(current_level + 1, self._max_terrain_level)
                elif demote and current_level > 0:
                    self._terrain_difficulty_levels[env_id] = max(current_level - 1, 0)
                # Otherwise, keep current level

                # Update environment origin based on new difficulty level
                # (no-op under plane mode)
                self._update_env_terrain_origin(env_id)

        # --- log to extras ---
        avg_difficulty = torch.mean(self._terrain_difficulty_levels[env_ids].float())
        self.extras["episode"]["terrain_difficulty_level"] = avg_difficulty
        # Promotion count: walk-through OR long-survival, bounded by max level
        promotion_mask = (
            walk_through_mask | (self.episode_length_buf[env_ids] >= self.max_episode_length * self._move_up_threshold)
        ) & (self._terrain_difficulty_levels[env_ids] < self._max_terrain_level)
        self.extras["episode"]["terrain_difficulty_promotions"] = torch.sum(promotion_mask).item()
        # Demotion count: NOT walk-through AND short-survival, bounded by min level
        demotion_mask = (
            (~walk_through_mask)
            & (self.episode_length_buf[env_ids] < self.max_episode_length * self._move_down_threshold)
        ) & (self._terrain_difficulty_levels[env_ids] > 0)
        self.extras["episode"]["terrain_difficulty_demotions"] = torch.sum(demotion_mask).item()
        # Walk-through count for monitoring
        self.extras["episode"]["terrain_walk_through_count"] = torch.sum(walk_through_mask).item()
        # Walk-through rate = walk_through_count / batch_size (available in both plane/trimesh modes)
        batch_size = int(walk_through_mask.numel())
        if batch_size > 0:
            self.extras["episode"]["terrain_walk_through_rate"] = (
                float(torch.sum(walk_through_mask).item()) / batch_size
            )
        else:
            self.extras["episode"]["terrain_walk_through_rate"] = 0.0
        # Explicit flag to indicate monitoring data is emitted in plane mode too
        self.extras["episode"]["terrain_mode"] = (
            1.0 if self.cfg.terrain.mesh_type in ("heightfield", "trimesh") else 0.0
        )

    def _update_env_terrain_origin(self, env_id):
        """Update environment origin for rough terrain difficulty progression."""
        if self.cfg.terrain.mesh_type not in ["heightfield", "trimesh"]:
            return

        if not hasattr(self, "terrain_origins"):
            if not hasattr(self, "terrain") or not hasattr(self.terrain, "env_origins"):
                return
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)

        if not hasattr(self, "terrain_types"):
            num_cols = max(int(getattr(self.cfg.terrain, "num_cols", 1)), 1)
            envs_per_col = max(self.num_envs / num_cols, 1)
            self.terrain_types = torch.div(
                torch.arange(self.num_envs, device=self.device),
                envs_per_col,
                rounding_mode="floor",
            ).to(torch.long)

        if not hasattr(self, "terrain_levels"):
            if hasattr(self, "_terrain_difficulty_levels"):
                self.terrain_levels = self._terrain_difficulty_levels.clone().to(torch.long)
            else:
                max_init_level = max(int(getattr(self.cfg.terrain, "max_init_terrain_level", 0)), 0)
                self.terrain_levels = torch.fmod(
                    torch.arange(self.num_envs, device=self.device), max_init_level + 1
                ).to(torch.long)

        difficulty_level = int(self._terrain_difficulty_levels[env_id].item())
        max_level = self.terrain_origins.shape[0] - 1
        difficulty_level = max(0, min(difficulty_level, max_level))

        terrain_type = self.terrain_types[env_id]
        if torch.is_tensor(terrain_type):
            terrain_type = int(terrain_type.item())
        else:
            terrain_type = int(terrain_type)
        max_type = self.terrain_origins.shape[1] - 1
        terrain_type = max(0, min(terrain_type, max_type))

        self.custom_origins = True
        self.terrain_levels[env_id] = difficulty_level
        self.env_origins[env_id] = self.terrain_origins[difficulty_level, terrain_type]

    def update_command_curriculum(self, env_ids):
        """Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if (
            torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length
            > 0.8 * self.reward_scales["tracking_lin_vel"]
        ):
            self.command_ranges["lin_vel_x"][0] = np.clip(
                self.command_ranges["lin_vel_x"][0] - 0.5, -self.cfg.commands.max_curriculum, 0.0
            )
            self.command_ranges["lin_vel_x"][1] = np.clip(
                self.command_ranges["lin_vel_x"][1] + 0.5, 0.0, self.cfg.commands.max_curriculum
            )

    def _get_noise_scale_vec(self, cfg):
        """Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0.0  # commands
        noise_vec[12 : 12 + self.num_actions] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[12 + self.num_actions : 12 + 2 * self.num_actions] = (
            noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        )
        noise_vec[12 + 2 * self.num_actions : 12 + 3 * self.num_actions] = 0.0  # previous actions
        if self.cfg.terrain.measure_heights and self.num_height_points > 0:
            noise_vec[12 + 3 * self.num_actions : 12 + 3 * self.num_actions + self.num_height_points] = (
                noise_scales.height_measurements * noise_level * self.obs_scales.height_measurements
            )

        return noise_vec

    # ----------------------------------------
    def _init_buffers(self):
        """Initialize torch tensors which will contain simulation states and processed quantities"""
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]
        self.rpy = get_euler_xyz_in_tensor(self.base_quat)
        self.base_pos = self.root_states[: self.num_envs, 0:3]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(
            self.num_envs, -1, 3
        )  # shape: num_envs, num_bodies, xyz axis

        # force sensors on each foot (used in privileged_obs_buf as contact_force)
        # 四条腿足部力传感器，供 privileged_obs_buf 中的 contact_force 使用
        sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)
        force_sensor_readings = gymtorch.wrap_tensor(sensor_tensor)
        # shape: (num_envs, 4 feet, 3 xyz), 取前 3 维（力，舍去力矩）
        self.sensor_forces = force_sensor_readings.view(self.num_envs, 4, 6)[..., :3]

        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1.0, self.up_axis_idx), device=self.device).repeat(
            (self.num_envs, 1)
        )
        self.forward_vec = to_torch([1.0, 0.0, 0.0], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_actions = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(
            self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False
        )  # x vel, y vel, yaw vel, heading
        self.commands_scale = torch.tensor(
            [self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
            device=self.device,
            requires_grad=False,
        )  # TODO change this
        self.feet_air_time = torch.zeros(
            self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_contacts = torch.zeros(
            self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False
        )
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
            self.measured_heights = self._get_heights()
        else:
            self.height_points = None
            self.measured_heights = None

        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.0
                self.d_gains[i] = 0.0
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

        if self.cfg.domain_rand.randomize_gains:
            self.randomized_p_gains, self.randomized_d_gains = self.compute_randomized_gains(self.num_envs)

    def compute_randomized_gains(self, num_envs):
        p_mult = torch_rand_float(
            self.cfg.domain_rand.stiffness_multiplier_range[0],
            self.cfg.domain_rand.stiffness_multiplier_range[1],
            (num_envs, self.num_actions),
            device=self.device,
        )
        d_mult = torch_rand_float(
            self.cfg.domain_rand.damping_multiplier_range[0],
            self.cfg.domain_rand.damping_multiplier_range[1],
            (num_envs, self.num_actions),
            device=self.device,
        )
        return p_mult * self.p_gains, d_mult * self.d_gains

    def _prepare_reward_function(self):
        """Prepares a list of reward functions, whcih will be called to compute the total reward.
        Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            self.reward_names.append(name)
            name = "_reward_" + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in self.reward_scales.keys()
        }

    def _create_ground_plane(self):
        """Adds a ground plane to the simulation, sets friction and restitution based on the cfg."""
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(self):
        """Creates environments:
        1. loads the robot URDF/MJCF asset,
        2. For each environment
           2.1 creates the environment,
           2.2 calls DOF and Rigid shape properties callbacks,
           2.3 create actor with these properties and add them to the env
        3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        # 为每只足底注册 force sensor，供 privileged_obs_buf 构造 contact_force 使用
        # 必须在 create_actor 之前对 asset 调用，否则传感器不生效
        sensor_pose = gymapi.Transform()
        for name in feet_names:
            sensor_options = gymapi.ForceSensorProperties()
            sensor_options.enable_forward_dynamics_forces = False  # 例如不含重力
            sensor_options.enable_constraint_solver_forces = True  # 例如接触力
            sensor_options.use_world_frame = True  # 世界坐标系报告力
            index = self.gym.find_asset_rigid_body_index(robot_asset, name)
            self.gym.create_asset_force_sensor(robot_asset, index, sensor_pose, sensor_options)

        base_init_state_list = (
            self.cfg.init_state.pos
            + self.cfg.init_state.rot
            + self.cfg.init_state.lin_vel
            + self.cfg.init_state.ang_vel
        )
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self._get_env_origins()
        env_lower = gymapi.Vec3(0.0, 0.0, 0.0)
        env_upper = gymapi.Vec3(0.0, 0.0, 0.0)
        self.actor_handles = []
        self.envs = []
        self.randomized_frictions = torch.zeros(self.num_envs, 1, device=self.device, requires_grad=False)
        self.randomized_restitutions = torch.zeros(self.num_envs, 1, device=self.device, requires_grad=False)
        self.randomized_added_masses = torch.zeros(self.num_envs, 1, device=self.device, requires_grad=False)
        self.randomized_com_pos = torch.zeros(self.num_envs, 1, device=self.device, requires_grad=False)
        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1.0, 1.0, (2, 1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(
                env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0
            )
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], feet_names[i]
            )

        self.penalised_contact_indices = torch.zeros(
            len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], penalized_contact_names[i]
            )

        self.termination_contact_indices = torch.zeros(
            len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], termination_contact_names[i]
            )

    def _get_env_origins(self):
        """Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
        Otherwise create a grid.
        """
        is_eval = bool(getattr(self.cfg.terrain, "is_eval", False))
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"] and hasattr(self, "terrain"):
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)

            if not is_eval:
                self.custom_origins = True
                self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
                max_init_level = int(getattr(self.cfg.terrain, "max_init_terrain_level", 0))
                num_rows = max(int(getattr(self.cfg.terrain, "num_rows", self.terrain_origins.shape[0])), 1)
                if not self.cfg.terrain.curriculum:
                    max_init_level = num_rows - 1
                max_init_level = max(0, min(max_init_level, num_rows - 1))
                self.terrain_levels = torch.fmod(
                    torch.arange(self.num_envs, device=self.device), max_init_level + 1
                ).to(torch.long)
                num_cols = max(int(getattr(self.cfg.terrain, "num_cols", self.terrain_origins.shape[1])), 1)
                envs_per_col = max(self.num_envs / num_cols, 1)
                self.terrain_types = torch.div(
                    torch.arange(self.num_envs, device=self.device),
                    envs_per_col,
                    rounding_mode="floor",
                ).to(torch.long)
                self.max_terrain_level = num_rows
                self.terrain_levels = torch.clamp(self.terrain_levels, max=self.terrain_origins.shape[0] - 1)
                self.terrain_types = torch.clamp(self.terrain_types, max=self.terrain_origins.shape[1] - 1)
                self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
                self.last_terrain_levels = self.terrain_levels.clone()
                return

            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # terrain_levels in cfg is the ABSOLUTE difficulty list (e.g. [1,2,3,4,9]).
            # Physical row index = position in the list (0..len-1), because Terrain.env_origins
            # is built with num_rows == len(terrain_levels). Absolute difficulty is used only by
            # the terrain generator (via cfg.terrain_levels) to compute per-row difficulty scale.
            # cfg.terrain.terrain_levels 是"绝对难度列表"（如 [1,2,3,4,9]），
            # 物理行号 = 列表位置下标（0..len-1），因为 Terrain.env_origins 的 num_rows 已等于
            # len(terrain_levels)，绝对难度只作用于地形生成阶段计算难度系数。
            abs_levels = list(getattr(self.cfg.terrain, "terrain_levels", [0]))
            if len(abs_levels) == 0:
                abs_levels = [0]
            terrain_levels = list(range(len(abs_levels)))  # 物理行号
            # New semantics: terrain_types may be a string list (e.g. ["ripples","stairs_up"]);
            # base_env.reset() parses it to _terrain_type_indices (column-index sequence).
            # Prefer that field when present, fall back to raw terrain_types for backward compat.
            # 新语义：terrain_types 可能是字符串列表（如 ["ripples","stairs_up"]），
            # base_env.reset() 已解析为 _terrain_type_indices（列索引序列）。优先读取该字段，
            # 回退到原 terrain_types（仅当其为整数列表时使用），保证向后兼容。
            raw_type_indices = getattr(self.cfg.terrain, "_terrain_type_indices", None)
            if isinstance(raw_type_indices, (list, tuple)) and len(raw_type_indices) > 0:
                terrain_types = list(raw_type_indices)
            else:
                raw_types = getattr(self.cfg.terrain, "terrain_types", [0])
                if isinstance(raw_types, (list, tuple)) and raw_types and all(isinstance(x, int) for x in raw_types):
                    terrain_types = list(raw_types)
                else:
                    terrain_types = [0]
            combined = []
            for level in terrain_levels:
                for terrain_type in terrain_types:
                    combined.append((level, terrain_type))
            if len(combined) == 0:
                combined = [(0, 0)]
            while len(combined) < self.num_envs:
                combined.extend(combined)
            combined = combined[: self.num_envs]
            self.terrain_levels = torch.tensor([x[0] for x in combined], device=self.device, dtype=torch.long)
            self.terrain_types = torch.tensor([x[1] for x in combined], device=self.device, dtype=torch.long)
            self.terrain_levels = torch.clamp(self.terrain_levels, max=self.terrain_origins.shape[0] - 1)
            self.terrain_types = torch.clamp(self.terrain_types, max=self.terrain_origins.shape[1] - 1)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
            return

        self.custom_origins = False
        self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
        # create a grid of robots
        num_cols = np.floor(np.sqrt(self.num_envs))
        num_rows = np.ceil(self.num_envs / num_cols)
        xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
        spacing = self.cfg.env.env_spacing
        self.env_origins[:, 0] = spacing * xx.flatten()[: self.num_envs]
        self.env_origins[:, 1] = spacing * yy.flatten()[: self.num_envs]
        self.env_origins[:, 2] = 0.0

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)

        if self.cfg.terrain.mesh_type not in ["heightfield", "trimesh"]:
            self.cfg.terrain.curriculum = False

        if self.cfg.terrain.measure_heights:
            self.num_height_points = len(self.cfg.terrain.measured_points_x) * len(self.cfg.terrain.measured_points_y)
        else:
            self.num_height_points = 0

        # episode length (policy steps)
        # Prefer explicit step-based config if provided; otherwise fall back to seconds-based config.
        if hasattr(self.cfg.env, "max_step") and self.cfg.env.max_step is not None:
            self.max_episode_length = int(self.cfg.env.max_step)
            # keep seconds version consistent for logging/normalization
            self.max_episode_length_s = float(self.max_episode_length * self.dt)
        else:
            self.max_episode_length_s = float(self.cfg.env.episode_length_s)
            self.max_episode_length = int(np.ceil(self.max_episode_length_s / self.dt))

        if hasattr(self.cfg.domain_rand, "resample_commands_range") and self.dt > 0:
            start_resample_commands_range = max(int(self.cfg.domain_rand.resample_commands_range[0] / self.dt), 1)
            end_resample_commands_range = max(int(self.cfg.domain_rand.resample_commands_range[1] / self.dt), 1)
            if end_resample_commands_range < start_resample_commands_range:
                end_resample_commands_range = start_resample_commands_range
            self.resample_commands_interval = int(
                np.random.randint(start_resample_commands_range, end_resample_commands_range + 1)
            )
        else:
            self.resample_commands_interval = max(int(self.cfg.commands.resampling_time / self.dt), 1)

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _init_height_points(self):
        """Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _get_heights(self, env_ids=None):
        """Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: if terrain mesh type is none while height measurements are enabled.

        Returns:
            torch.Tensor: Sampled terrain heights.
        """
        if self.height_samples is None or self.height_points is None:
            if env_ids is not None:
                num_envs = len(env_ids)
            else:
                num_envs = self.num_envs
            return torch.zeros(num_envs, self.num_height_points, device=self.device, requires_grad=False)

        if self.cfg.terrain.mesh_type == "plane":
            if env_ids is not None:
                num_envs = len(env_ids)
            else:
                num_envs = self.num_envs
            return torch.zeros(num_envs, self.num_height_points, device=self.device, requires_grad=False)
        if self.cfg.terrain.mesh_type == "none":
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids is not None:
            points = quat_apply_yaw(
                self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]
            ) + self.root_states[env_ids, :3].unsqueeze(1)
            num_envs = len(env_ids)
        else:
            points = quat_apply_yaw(
                self.base_quat.repeat(1, self.num_height_points), self.height_points
            ) + self.root_states[:, :3].unsqueeze(1)
            num_envs = self.num_envs

        points += self.terrain.cfg.border_size
        points = (points / self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].reshape(-1)
        py = points[:, :, 1].reshape(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0] - 2)
        py = torch.clip(py, 0, self.height_samples.shape[1] - 2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px + 1, py]
        heights3 = self.height_samples[px, py + 1]
        heights = torch.min(torch.min(heights1, heights2), heights3)

        return heights.view(num_envs, -1) * self.terrain.cfg.vertical_scale

    # ------------ reward functions----------------
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = self.root_states[:, 2]
        return torch.square(base_height - self.cfg.rewards.base_height_target)

    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(
            1.0 * (torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1
        )

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.0)  # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.0)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum(
            (torch.abs(self.dof_vel) - self.dof_vel_limits * self.cfg.rewards.soft_dof_vel_limit).clip(
                min=0.0, max=1.0
            ),
            dim=1,
        )

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum(
            (torch.abs(self.torques) - self.torque_limits * self.cfg.rewards.soft_torque_limit).clip(min=0.0), dim=1
        )

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error / self.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / self.cfg.rewards.tracking_sigma)

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.0) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum(
            (self.feet_air_time - 0.5) * first_contact, dim=1
        )  # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1  # no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime

    def _reward_stumble(self):
        # Penalize feet hitting vertical surfaces
        return torch.any(
            torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2)
            > 5 * torch.abs(self.contact_forces[:, self.feet_indices, 2]),
            dim=1,
        )

    def _reward_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (
            torch.norm(self.commands[:, :2], dim=1) < 0.1
        )

    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum(
            (
                torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) - self.cfg.rewards.max_contact_force
            ).clip(min=0.0),
            dim=1,
        )

    # ------------ Extra rewards ----------------
    # The following rewards are appended purely at the end of the file
    # and only rely on buffers already created by legged_gym (reset_buf,
    # time_out_buf, projected_gravity, root_states, actions, last_actions,
    # dof_pos, default_dof_pos). No change to __init__/_init_buffers/post_physics_step.

    def _reward_check_termination(self):
        # Non-timeout termination event indicator (same as _reward_termination)
        # Kept as a separate name so the planning-doc scale can be wired without
        # overriding legged_gym's default `termination` reward.
        return self.reset_buf.float() * (~self.time_out_buf).float()

    def _reward_fail(self):
        # Strong penalty on hard failure: body too tilted (|gravity_xy| large)
        # or base collapsed below 40% of target height. Returns 0/1 per env.
        gravity_xy = torch.norm(self.projected_gravity[:, :2], dim=1)
        tilted = gravity_xy > 0.7  # roughly > 45 deg
        base_h = self.root_states[:, 2]
        target_h = self.cfg.rewards.base_height_target
        collapsed = base_h < 0.4 * target_h
        return (tilted | collapsed).float()

    def _reward_action_smoothness(self):
        # 2nd-order action difference: a_t - 2*a_{t-1} + a_{t-2}
        # Lazy-create last_last_actions on first call to avoid touching _init_buffers.
        if not hasattr(self, "_last_last_actions_buf"):
            self._last_last_actions_buf = torch.zeros_like(self.actions)
        diff = self.actions - 2.0 * self.last_actions + self._last_last_actions_buf
        # Update buffer for next step (mirrors last_actions update in post_physics_step)
        self._last_last_actions_buf = self.last_actions.clone()
        return torch.sum(torch.square(diff), dim=1)

    def _reward_similar_to_default(self):
        # Penalize joint deviation from default pose (L1 sum)
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)
