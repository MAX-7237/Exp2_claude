"""
Go2 复杂地形行走配置 — Claude 改造版

总体思路：
  原配置是"原地站桩"（lin_vel_x=[0,0]、关闭所有速度跟踪奖励），不可能跑完地形块、不可能拿到 distance / time 分。
  本配置改为 ETH Lee et al. 2020 "Learning Quadrupedal Locomotion over Challenging Terrain"
  的标准做法：速度跟踪 + 地形课程 + 域随机化 + foot air-time / clearance / slip 奖励 +
  非对称 actor-critic（critic 拿全特权观测）。

关键改动一览：
  1. lin_vel_x 命令打开（课程从 [-0.5, 1.0] 扩到 [-1.5, 1.5]）
  2. mesh_type=trimesh + curriculum=True，5 类地形：slope/rough/stairs_up/stairs_down/discrete
  3. domain_rand 全开：friction / restitution / base_mass / com / link_mass / gains / push
  4. rewards 重写：tracking + air_time + foot_clearance + slip + smoothness + symmetry + termination
  5. 终止条件适度放宽（复杂地形腿部蹭碰常见）
  6. PPO 超参：actor_hidden=[512,256,128], critic_hidden=[512,256,128], 5 epochs × 4 minibatches,
     adaptive LR, entropy=0.005，num_steps_per_env=24
  7. max_iterations 提升到 8000（约 22h，4090/A100），save_interval=100
"""

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class GO2TerrainWalkCfg(LeggedRobotCfg):
    """Go2 复杂地形行走（速度跟踪 + 走穿地形块），Claude 优化版"""

    class env(LeggedRobotCfg.env):
        num_envs = 4096
        episode_length_s = 20.0  # 1000 步 × 0.02s = 20s，给走穿大地形块留时间
        task = "terrain_walk"
        enable_scoring = True
        enable_monitoring = True
        max_step = 1000

        # 本体观测维度（actor 输入）：
        #   3(base_lin_vel) + 3(base_ang_vel) + 3(projected_gravity) + 3(commands)
        #   + 12(dof_pos - default) + 12(dof_vel) + 12(actions) = 48
        num_observations = 48

        # 特权观测维度（critic 输入，非对称 AC）：
        #   48(本体) + 187(高度图) + 4(接触标志) + 12(接触力) + 8(摩擦/质量/com/restitution 等) = 259
        num_privileged_obs = 259

        num_actions = 12
        send_timeouts = True

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "trimesh"
        horizontal_scale = 0.1
        vertical_scale = 0.005
        border_size = 25.0
        curriculum = True  # 关键改动：打开地形课程
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.0

        measure_heights = True
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0,
                             0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False
        terrain_kwargs = None
        max_init_terrain_level = 3
        terrain_length = 8.0
        terrain_width = 8.0
        num_rows = 10
        num_cols = 20
        terrain_proportions = [0.15, 0.20, 0.25, 0.25, 0.15]
        slope_treshold = 0.75

    class commands(LeggedRobotCfg.commands):
        curriculum = True
        max_curriculum = 1.5
        num_commands = 4
        resampling_time = 10.0
        heading_command = True

        class ranges:
            lin_vel_x = [-0.5, 1.0]
            lin_vel_y = [-0.5, 0.5]
            ang_vel_yaw = [-1.0, 1.0]
            heading = [-3.14, 3.14]

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.42]
        rot = [0.0, 0.0, 0.0, 1.0]
        lin_vel = [0.0, 0.0, 0.0]
        ang_vel = [0.0, 0.0, 0.0]
        default_joint_angles = {
            "FL_hip_joint": 0.1, "RL_hip_joint": 0.1,
            "FR_hip_joint": -0.1, "RR_hip_joint": -0.1,
            "FL_thigh_joint": 0.8, "RL_thigh_joint": 1.0,
            "FR_thigh_joint": 0.8, "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5, "RL_calf_joint": -1.5,
            "FR_calf_joint": -1.5, "RR_calf_joint": -1.5,
        }

    class control(LeggedRobotCfg.control):
        control_type = "P"
        stiffness = {"joint": 25.0}
        damping = {"joint": 0.5}
        action_scale = 0.25
        decimation = 4

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf"
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1
        flip_visual_attachments = False

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.3, 1.6]
        randomize_restitution = True
        restitution_range = [0.0, 0.4]
        randomize_base_mass = True
        added_mass_range = [-1.5, 2.5]
        randomize_com_pos = True
        com_pos_range = [-0.05, 0.05]
        randomize_link_mass = True
        link_mass_range = [0.85, 1.15]
        randomize_gains = True
        stiffness_multiplier_range = [0.85, 1.15]
        damping_multiplier_range = [0.85, 1.15]
        push_robots = True
        push_interval_s = 8.0
        max_push_vel_xy = 1.0

    class rewards(LeggedRobotCfg.rewards):
        only_positive_rewards = False
        base_height_target = 0.34
        tracking_sigma = 0.25
        soft_dof_pos_limit = 0.9
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.9
        max_contact_force = 100.0

        class scales(LeggedRobotCfg.rewards.scales):
            tracking_lin_vel = 1.5
            tracking_ang_vel = 0.75
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            orientation = -1.0
            base_height = -1.0
            torques = -0.0002
            dof_vel = -0.0
            dof_acc = -2.5e-7
            action_rate = -0.01
            action_smoothness = -0.01
            collision = -1.0
            feet_air_time = 1.5
            feet_stumble = -1.0
            feet_clearance = -0.5
            feet_slip = -0.5
            feet_contact_forces = -0.01
            dof_pos_limits = -10.0
            dof_vel_limits = -0.0
            torque_limits = -0.0
            similar_to_default = -0.05
            termination = -50.0
            stand_still = 0.0

    class scoring:
        distance_weight = 0.4
        time_weight = 0.2
        energy_weight = 0.2
        posture_weight = 0.2
        tracking_sigma = 0.25
        posture_k = 5.0
        target_height = 0.34
        energy_k = 0.01
        time_min_score = 5.0
        completion_roll_threshold = 0.25
        completion_pitch_threshold = 0.30
        completion_height_threshold = 0.10
        completion_velocity_deviation_threshold = 0.30
        completion_pose_score_threshold = 50.0

    class monitoring:
        enabled = True
        interval_seconds = 60
        enabled_fields = [
            "episode_cnt", "total_cost_time",
            "total_score_avg", "distance_score_avg", "time_score_avg",
            "energy_score_avg", "pose_score_avg",
            "actual_roll_avg", "actual_pitch_avg", "actual_height_avg",
            "posture_deviation_avg", "mechanical_power_avg",
            "forward_distance_avg",
            "grade_a_cnt", "grade_b_cnt", "grade_c_cnt", "grade_d_cnt",
        ]

    class termination:
        base_contact_bodies = ["base"]
        joint_contact_bodies = ["thigh", "calf"]
        foot_contact_bodies = ["foot"]
        base_contact_threshold = 1.0
        joint_contact_threshold = 1.0
        max_roll_stand = 1.0
        max_pitch_stand = 1.0
        enable_joint_termination = False
        contact_detection_mode = "loose"
        termination_grace_period = 0

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0

        class noise_scales(LeggedRobotCfg.noise.noise_scales):
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1


class GO2TerrainWalkCfgPPO(LeggedRobotCfgPPO):
    """PPO 超参 — 教师阶段（非对称 AC，critic 拿特权观测）。"""

    class policy:
        init_noise_std = 0.8
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = "elu"
        asymmetric = True

    class algorithm:
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.005
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1.0e-3
        schedule = "adaptive"
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.0

    class runner:
        policy_class_name = "ActorCritic"
        algorithm_class_name = "PPO"
        num_steps_per_env = 24
        max_iterations = 8000
        save_interval = 100
        experiment_name = "go2_terrain_walk"
        run_name = ""
        resume = False
        load_run = -1
        checkpoint = -1
        resume_path = None
