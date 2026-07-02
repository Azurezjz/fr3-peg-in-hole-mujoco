from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "assets" / "scene" / "fr3_peg_in_hole_sanity.xml"


@dataclass(frozen=True)
class CartesianPegInHoleConfig:
    model_path: Path = DEFAULT_MODEL_PATH
    max_episode_steps: int = 400
    control_steps: int = 10
    cartesian_delta_scale: float = 0.010
    rotation_delta_scale: float = 0.045
    ik_damping: float = 0.06
    max_joint_delta: float = 0.060
    hole_xy_range: float = 0.05
    peg_mount_xy_range: float = 0.0025
    position_noise_std: float = 0.002
    qpos_noise_std: float = 0.001
    qvel_noise_std: float = 0.005
    success_xy_tolerance: float = 0.010
    success_insert_depth: float = 0.022
    kp: float = 24.0
    kd: float = 1.8
    disable_hole_contacts: bool = True
    orientation_gain: float = 0.10


def make_curriculum_config(stage: int) -> CartesianPegInHoleConfig:
    """Return progressively harder randomization settings."""
    if stage <= 0:
        return CartesianPegInHoleConfig(
            hole_xy_range=0.0,
            peg_mount_xy_range=0.0,
            position_noise_std=0.0,
        )
    if stage == 1:
        return CartesianPegInHoleConfig(
            hole_xy_range=0.01,
            peg_mount_xy_range=0.0,
            position_noise_std=0.0005,
        )
    if stage == 2:
        return CartesianPegInHoleConfig(
            hole_xy_range=0.025,
            peg_mount_xy_range=0.0010,
            position_noise_std=0.001,
        )
    if stage == 3:
        return CartesianPegInHoleConfig(
            hole_xy_range=0.05,
            peg_mount_xy_range=0.0015,
            position_noise_std=0.0015,
        )
    return CartesianPegInHoleConfig(
        hole_xy_range=0.05,
        peg_mount_xy_range=0.0025,
        position_noise_std=0.002,
    )


def with_hole_contacts(config: CartesianPegInHoleConfig) -> CartesianPegInHoleConfig:
    return replace(config, disable_hole_contacts=False)


class FR3PegInHoleCartesianEnv(gym.Env[np.ndarray, np.ndarray]):
    """Cartesian/IK v1 environment for peg-in-hole RL.

    The policy controls small end-effector Cartesian deltas. The environment
    converts those deltas to joint targets with damped least-squares Jacobian IK.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: CartesianPegInHoleConfig | None = None) -> None:
        super().__init__()
        self.config = config or CartesianPegInHoleConfig()
        self.model = mujoco.MjModel.from_xml_path(str(self.config.model_path))
        self.data = mujoco.MjData(self.model)

        self.hole_body_id = self.model.body("hole_fixture").id
        self.peg_mount_body_id = self.model.body("peg_mount").id
        self.flange_site_id = self.model.site("flange_site").id
        self.peg_tip_site_id = self.model.site("peg_tip").id
        self.hole_site_id = self.model.site("hole_center").id
        self.peg_mount_body_id = self.model.body("peg_mount").id
        self.home_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if self.config.disable_hole_contacts:
            for geom_name in ("hole_north", "hole_south", "hole_east", "hole_west"):
                geom_id = self.model.geom(geom_name).id
                self.model.geom_contype[geom_id] = 0
                self.model.geom_conaffinity[geom_id] = 0

        self.base_hole_pos = self.model.body_pos[self.hole_body_id].copy()
        self.base_peg_mount_pos = self.model.body_pos[self.peg_mount_body_id].copy()
        self.joint_low = self.model.jnt_range[: self.model.nq, 0].copy()
        self.joint_high = self.model.jnt_range[: self.model.nq, 1].copy()
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # dx, dy, dz, droll, dpitch. Yaw is intentionally omitted because peg
        # and hole are cylindrical.
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        obs_dim = self.model.nq + self.model.nv + 3 + 3 + 3 + 5
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.target_qpos = np.zeros(self.model.nq, dtype=np.float64)
        self.prev_action = np.zeros(5, dtype=np.float32)
        self.step_count = 0
        self.last_xy_dist = 0.0
        self.last_insert_depth = 0.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options

        self._randomize_task()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.target_qpos[:] = self.data.qpos[: self.model.nq]
        self.prev_action[:] = 0.0
        self.step_count = 0
        mujoco.mj_forward(self.model, self.data)
        self.last_xy_dist = self._xy_dist()
        self.last_insert_depth = self._insert_depth()
        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.prev_action = action.copy()

        dq = self._ik_delta(action)
        self.target_qpos += dq
        self.target_qpos = np.clip(self.target_qpos, self.joint_low, self.joint_high)

        for _ in range(self.config.control_steps):
            qpos = self.data.qpos[: self.model.nq]
            qvel = self.data.qvel[: self.model.nv]
            ctrl = self.config.kp * (self.target_qpos - qpos) - self.config.kd * qvel
            self.data.ctrl[:] = np.clip(ctrl, self.ctrl_low, self.ctrl_high)
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs = self._get_obs()
        reward = self._compute_reward(action)
        info = self._get_info()
        terminated = bool(info["success"])
        truncated = bool(self.step_count >= self.config.max_episode_steps)
        return obs, reward, terminated, truncated, info

    def expert_action(self) -> np.ndarray:
        """Scripted controller used for diagnostics and possible demonstrations."""
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        hole = self.data.site_xpos[self.hole_site_id]
        delta = hole - peg_tip
        xy_dist = np.linalg.norm(delta[:2])

        action = np.zeros(5, dtype=np.float32)
        insert_depth = hole[2] - peg_tip[2]
        if xy_dist > 0.010 and insert_depth < -0.002:
            action[0] = np.clip(delta[0] / self.config.cartesian_delta_scale, -1.0, 1.0)
            action[1] = np.clip(delta[1] / self.config.cartesian_delta_scale, -1.0, 1.0)
            target_z = hole[2] + 0.020
            action[2] = np.clip((target_z - peg_tip[2]) / self.config.cartesian_delta_scale, -1.0, 1.0)
        else:
            action[0] = np.clip(delta[0] / 0.006, -0.65, 0.65)
            action[1] = np.clip(delta[1] / 0.006, -0.65, 0.65)
            action[2] = -1.0
        return action

    def _randomize_task(self) -> None:
        hole_xy = self.np_random.uniform(
            low=-self.config.hole_xy_range,
            high=self.config.hole_xy_range,
            size=2,
        )
        peg_xy = self.np_random.uniform(
            low=-self.config.peg_mount_xy_range,
            high=self.config.peg_mount_xy_range,
            size=2,
        )

        self.model.body_pos[self.hole_body_id] = self.base_hole_pos
        self.model.body_pos[self.peg_mount_body_id] = self.base_peg_mount_pos
        self.model.body_pos[self.hole_body_id, 0] += hole_xy[0]
        self.model.body_pos[self.hole_body_id, 1] += hole_xy[1]
        self.model.body_pos[self.peg_mount_body_id, 0] += peg_xy[0]
        self.model.body_pos[self.peg_mount_body_id, 1] += peg_xy[1]

    def _ik_delta(self, action: np.ndarray) -> np.ndarray:
        jacp_tip = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr_tip = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp_tip, jacr_tip, self.peg_tip_site_id)

        peg_xmat = self.data.xmat[self.peg_mount_body_id].reshape(3, 3)
        insertion_axis = -peg_xmat[:, 2]
        desired_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        axis_error = np.cross(insertion_axis, desired_axis)

        desired = np.array(
            [
                action[0] * self.config.cartesian_delta_scale,
                action[1] * self.config.cartesian_delta_scale,
                action[2] * self.config.cartesian_delta_scale,
                self.config.orientation_gain * axis_error[0] + action[3] * self.config.rotation_delta_scale,
                self.config.orientation_gain * axis_error[1] + action[4] * self.config.rotation_delta_scale,
                self.config.orientation_gain * axis_error[2],
            ],
            dtype=np.float64,
        )
        jacobian = np.vstack([jacp_tip, jacr_tip])
        damping = self.config.ik_damping
        lhs = jacobian @ jacobian.T + (damping * damping) * np.eye(jacobian.shape[0])
        dq = jacobian.T @ np.linalg.solve(lhs, desired)
        return np.clip(dq[: self.model.nq], -self.config.max_joint_delta, self.config.max_joint_delta)

    def _get_obs(self) -> np.ndarray:
        qpos = self.data.qpos[: self.model.nq].copy()
        qvel = self.data.qvel[: self.model.nv].copy()
        qpos += self.np_random.normal(0.0, self.config.qpos_noise_std, size=qpos.shape)
        qvel += self.np_random.normal(0.0, self.config.qvel_noise_std, size=qvel.shape)

        flange = self.data.site_xpos[self.flange_site_id].copy()
        peg_tip = self.data.site_xpos[self.peg_tip_site_id].copy()
        hole = self.data.site_xpos[self.hole_site_id].copy()

        noisy_hole = hole + self.np_random.normal(0.0, self.config.position_noise_std, size=3)
        noisy_peg_tip = peg_tip + self.np_random.normal(0.0, self.config.position_noise_std, size=3)
        noisy_flange = flange + self.np_random.normal(0.0, self.config.position_noise_std, size=3)

        obs = np.concatenate(
            [
                qpos,
                qvel,
                noisy_hole - noisy_flange,
                noisy_peg_tip - noisy_hole,
                noisy_peg_tip - noisy_flange,
                self.prev_action.astype(np.float64),
            ]
        )
        return obs.astype(np.float32)

    def _compute_reward(self, action: np.ndarray) -> float:
        xy_dist = self._xy_dist()
        insert_depth = self._insert_depth()
        xy_progress = self.last_xy_dist - xy_dist
        insert_progress = insert_depth - self.last_insert_depth
        self.last_xy_dist = xy_dist
        self.last_insert_depth = insert_depth

        reward = 40.0 * xy_progress
        reward += 20.0 * max(insert_progress, -0.003)
        reward += -8.0 * xy_dist
        reward += 8.0 * np.clip(insert_depth, 0.0, 0.04)
        reward += -0.015 * float(np.linalg.norm(action))
        reward += -0.0004 * float(np.linalg.norm(self.data.qvel[: self.model.nv]))

        if xy_dist < 0.015:
            reward += 0.3
        if xy_dist < self.config.success_xy_tolerance and insert_depth > 0.005:
            reward += 1.0 + 20.0 * insert_depth
        if self._success():
            reward += 35.0
        return float(reward)

    def _get_info(self) -> dict[str, Any]:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id].copy()
        hole = self.data.site_xpos[self.hole_site_id].copy()
        return {
            "success": self._success(),
            "xy_dist_m": self._xy_dist(),
            "insert_depth_m": self._insert_depth(),
            "peg_tip_xyz_m": peg_tip.astype(float).tolist(),
            "hole_center_xyz_m": hole.astype(float).tolist(),
            "contacts": int(self.data.ncon),
            "step_count": int(self.step_count),
        }

    def _xy_dist(self) -> float:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        hole = self.data.site_xpos[self.hole_site_id]
        return float(np.linalg.norm(peg_tip[:2] - hole[:2]))

    def _insert_depth(self) -> float:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        hole = self.data.site_xpos[self.hole_site_id]
        return float(hole[2] - peg_tip[2])

    def _success(self) -> bool:
        return bool(
            self._xy_dist() <= self.config.success_xy_tolerance
            and self._insert_depth() >= self.config.success_insert_depth
        )
