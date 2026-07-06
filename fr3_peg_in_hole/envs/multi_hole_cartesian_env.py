from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from fr3_peg_in_hole.envs.peg_in_hole_cartesian_env import (
    CartesianPegInHoleConfig,
    make_curriculum_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MULTI_HOLE_MODEL_PATH = PROJECT_ROOT / "assets" / "scene" / "fr3_multi_hole_sanity.xml"
NUM_HOLES = 6


def make_multi_hole_config(stage: int) -> CartesianPegInHoleConfig:
    return replace(
        make_curriculum_config(stage),
        model_path=MULTI_HOLE_MODEL_PATH,
        success_xy_tolerance=0.0115,
        success_insert_depth=0.006,
        orientation_gain=0.04,
        max_joint_delta=0.080,
        ik_damping=0.04,
    )


def with_multi_hole_contacts(config: CartesianPegInHoleConfig) -> CartesianPegInHoleConfig:
    return replace(config, disable_hole_contacts=False)


class FR3MultiHoleCartesianEnv(gym.Env[np.ndarray, np.ndarray]):
    """FR3 peg-in-hole environment with a rigid 2 x 3 target-hole array."""

    metadata = {"render_modes": []}

    def __init__(self, config: CartesianPegInHoleConfig | None = None) -> None:
        super().__init__()
        self.config = config or make_multi_hole_config(4)
        self.model = mujoco.MjModel.from_xml_path(str(self.config.model_path))
        self.data = mujoco.MjData(self.model)

        self.hole_body_ids = [self.model.body(f"hole_{idx}").id for idx in range(NUM_HOLES)]
        self.hole_site_ids = [self.model.site(f"hole_{idx}_center").id for idx in range(NUM_HOLES)]
        self.peg_mount_body_id = self.model.body("peg_mount").id
        self.flange_site_id = self.model.site("flange_site").id
        self.peg_tip_site_id = self.model.site("peg_tip").id
        self.home_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")

        if self.config.disable_hole_contacts:
            for idx in range(NUM_HOLES):
                for suffix in ("north", "south", "east", "west"):
                    geom_id = self.model.geom(f"hole_{idx}_{suffix}").id
                    self.model.geom_contype[geom_id] = 0
                    self.model.geom_conaffinity[geom_id] = 0

        self.base_hole_pos = np.asarray([self.model.body_pos[body_id].copy() for body_id in self.hole_body_ids])
        self.base_peg_mount_pos = self.model.body_pos[self.peg_mount_body_id].copy()
        self.joint_low = self.model.jnt_range[: self.model.nq, 0].copy()
        self.joint_high = self.model.jnt_range[: self.model.nq, 1].copy()
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        obs_dim = self.model.nq + self.model.nv + NUM_HOLES * 3 + 3 + 3 + NUM_HOLES + 5
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.target_qpos = np.zeros(self.model.nq, dtype=np.float64)
        self.prev_action = np.zeros(5, dtype=np.float32)
        self.step_count = 0
        self.target_hole_id = 0
        self.last_xy_dist = 0.0
        self.last_insert_depth = 0.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        requested_target = options.get("target_hole_id")
        if requested_target is None:
            self.target_hole_id = int(self.np_random.integers(NUM_HOLES))
        else:
            self.target_hole_id = int(requested_target)
            if not 0 <= self.target_hole_id < NUM_HOLES:
                raise ValueError(f"target_hole_id must be in [0, {NUM_HOLES - 1}]")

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
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        target = self._target_hole_pos()
        delta = target - peg_tip
        xy_dist = np.linalg.norm(delta[:2])

        action = np.zeros(5, dtype=np.float32)
        insert_depth = target[2] - peg_tip[2]
        if xy_dist > 0.035:
            action[0] = np.clip(delta[0] / self.config.cartesian_delta_scale, -1.0, 1.0)
            action[1] = np.clip(delta[1] / self.config.cartesian_delta_scale, -1.0, 1.0)
            target_z = target[2] + 0.070
            action[2] = np.clip((target_z - peg_tip[2]) / self.config.cartesian_delta_scale, -1.0, 1.0)
        elif xy_dist > 0.014:
            action[0] = np.clip(delta[0] / self.config.cartesian_delta_scale, -1.0, 1.0)
            action[1] = np.clip(delta[1] / self.config.cartesian_delta_scale, -1.0, 1.0)
            target_z = target[2] + 0.030
            action[2] = np.clip((target_z - peg_tip[2]) / self.config.cartesian_delta_scale, -1.0, 1.0)
        else:
            action[0] = np.clip(delta[0] / 0.005, -0.85, 0.85)
            action[1] = np.clip(delta[1] / 0.005, -0.85, 0.85)
            action[2] = -0.8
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

        for idx, body_id in enumerate(self.hole_body_ids):
            self.model.body_pos[body_id] = self.base_hole_pos[idx]
            self.model.body_pos[body_id, 0] += hole_xy[0]
            self.model.body_pos[body_id, 1] += hole_xy[1]

        self.model.body_pos[self.peg_mount_body_id] = self.base_peg_mount_pos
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
        hole_positions = np.asarray([self.data.site_xpos[site_id].copy() for site_id in self.hole_site_ids])
        target = hole_positions[self.target_hole_id]

        noisy_flange = flange + self.np_random.normal(0.0, self.config.position_noise_std, size=3)
        noisy_peg_tip = peg_tip + self.np_random.normal(0.0, self.config.position_noise_std, size=3)
        noisy_holes = hole_positions + self.np_random.normal(0.0, self.config.position_noise_std, size=hole_positions.shape)
        noisy_target = noisy_holes[self.target_hole_id]
        target_one_hot = np.zeros(NUM_HOLES, dtype=np.float64)
        target_one_hot[self.target_hole_id] = 1.0

        obs = np.concatenate(
            [
                qpos,
                qvel,
                (noisy_holes - noisy_flange).reshape(-1),
                noisy_peg_tip - noisy_target,
                noisy_peg_tip - noisy_flange,
                target_one_hot,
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

        wrong_xy = self._nearest_wrong_hole_xy_dist()

        reward = 40.0 * xy_progress
        reward += 20.0 * max(insert_progress, -0.003)
        reward += -8.0 * xy_dist
        reward += 8.0 * np.clip(insert_depth, 0.0, 0.04)
        reward += -0.015 * float(np.linalg.norm(action))
        reward += -0.0004 * float(np.linalg.norm(self.data.qvel[: self.model.nv]))
        if wrong_xy < xy_dist and wrong_xy < 0.012 and insert_depth > 0.005:
            reward -= 2.0

        if xy_dist < 0.015:
            reward += 0.3
        if xy_dist < self.config.success_xy_tolerance and insert_depth > 0.005:
            reward += 1.0 + 20.0 * insert_depth
        if self._success():
            reward += 35.0
        return float(reward)

    def _get_info(self) -> dict[str, Any]:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id].copy()
        target = self._target_hole_pos().copy()
        return {
            "success": self._success(),
            "target_hole_id": int(self.target_hole_id),
            "xy_dist_m": self._xy_dist(),
            "insert_depth_m": self._insert_depth(),
            "nearest_wrong_hole_xy_m": self._nearest_wrong_hole_xy_dist(),
            "peg_tip_xyz_m": peg_tip.astype(float).tolist(),
            "target_hole_center_xyz_m": target.astype(float).tolist(),
            "contacts": int(self.data.ncon),
            "step_count": int(self.step_count),
        }

    def _target_hole_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.hole_site_ids[self.target_hole_id]]

    def _xy_dist(self) -> float:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        target = self._target_hole_pos()
        return float(np.linalg.norm(peg_tip[:2] - target[:2]))

    def _nearest_wrong_hole_xy_dist(self) -> float:
        peg_xy = self.data.site_xpos[self.peg_tip_site_id][:2]
        distances = [
            float(np.linalg.norm(peg_xy - self.data.site_xpos[site_id][:2]))
            for idx, site_id in enumerate(self.hole_site_ids)
            if idx != self.target_hole_id
        ]
        return min(distances)

    def _insert_depth(self) -> float:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        target = self._target_hole_pos()
        return float(target[2] - peg_tip[2])

    def _success(self) -> bool:
        return bool(
            self._xy_dist() <= self.config.success_xy_tolerance
            and self._insert_depth() >= self.config.success_insert_depth
        )
