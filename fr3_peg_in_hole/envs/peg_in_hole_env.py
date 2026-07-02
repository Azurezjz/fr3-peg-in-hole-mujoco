from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "assets" / "scene" / "fr3_peg_in_hole_sanity.xml"


@dataclass(frozen=True)
class PegInHoleConfig:
    model_path: Path = DEFAULT_MODEL_PATH
    max_episode_steps: int = 250
    control_steps: int = 10
    joint_delta_scale: float = 0.035
    hole_xy_range: float = 0.05
    peg_mount_xy_range: float = 0.0025
    position_noise_std: float = 0.002
    qpos_noise_std: float = 0.001
    qvel_noise_std: float = 0.005
    success_xy_tolerance: float = 0.008
    success_insert_depth: float = 0.025
    kp: float = 18.0
    kd: float = 1.2


class FR3PegInHoleEnv(gym.Env[np.ndarray, np.ndarray]):
    """MuJoCo Gymnasium environment for the FR3 peg-in-hole task."""

    metadata = {"render_modes": []}

    def __init__(self, config: PegInHoleConfig | None = None) -> None:
        super().__init__()
        self.config = config or PegInHoleConfig()
        self.model = mujoco.MjModel.from_xml_path(str(self.config.model_path))
        self.data = mujoco.MjData(self.model)

        self.hole_body_id = self.model.body("hole_fixture").id
        self.peg_mount_body_id = self.model.body("peg_mount").id
        self.flange_site_id = self.model.site("flange_site").id
        self.peg_tip_site_id = self.model.site("peg_tip").id
        self.hole_site_id = self.model.site("hole_center").id
        self.home_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")

        self.base_hole_pos = self.model.body_pos[self.hole_body_id].copy()
        self.base_peg_mount_pos = self.model.body_pos[self.peg_mount_body_id].copy()
        self.joint_low = self.model.jnt_range[: self.model.nq, 0].copy()
        self.joint_high = self.model.jnt_range[: self.model.nq, 1].copy()
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)
        obs_dim = self.model.nq + self.model.nv + 3 + 3 + self.model.nu
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.target_qpos = np.zeros(self.model.nq, dtype=np.float64)
        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)
        self.step_count = 0
        self.last_xy_dist = 0.0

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

        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.prev_action = action.copy()

        self.target_qpos += action.astype(np.float64) * self.config.joint_delta_scale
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
                self.prev_action.astype(np.float64),
            ]
        )
        return obs.astype(np.float32)

    def _compute_reward(self, action: np.ndarray) -> float:
        xy_dist = self._xy_dist()
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        hole = self.data.site_xpos[self.hole_site_id]
        insert_depth = float(hole[2] - peg_tip[2])
        progress = self.last_xy_dist - xy_dist
        self.last_xy_dist = xy_dist

        reward = 20.0 * progress
        reward += -6.0 * xy_dist
        reward += 3.0 * np.clip(insert_depth, 0.0, 0.04)
        reward += -0.01 * float(np.linalg.norm(action))
        reward += -0.0005 * float(np.linalg.norm(self.data.qvel[: self.model.nv]))
        if self._success():
            reward += 20.0
        return float(reward)

    def _get_info(self) -> dict[str, Any]:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id].copy()
        hole = self.data.site_xpos[self.hole_site_id].copy()
        xy_dist = float(np.linalg.norm(peg_tip[:2] - hole[:2]))
        insert_depth = float(hole[2] - peg_tip[2])
        return {
            "success": self._success(),
            "xy_dist_m": xy_dist,
            "insert_depth_m": insert_depth,
            "peg_tip_xyz_m": peg_tip.astype(float).tolist(),
            "hole_center_xyz_m": hole.astype(float).tolist(),
            "contacts": int(self.data.ncon),
            "step_count": int(self.step_count),
        }

    def _xy_dist(self) -> float:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        hole = self.data.site_xpos[self.hole_site_id]
        return float(np.linalg.norm(peg_tip[:2] - hole[:2]))

    def _success(self) -> bool:
        peg_tip = self.data.site_xpos[self.peg_tip_site_id]
        hole = self.data.site_xpos[self.hole_site_id]
        xy_dist = np.linalg.norm(peg_tip[:2] - hole[:2])
        insert_depth = hole[2] - peg_tip[2]
        return bool(
            xy_dist <= self.config.success_xy_tolerance
            and insert_depth >= self.config.success_insert_depth
        )
