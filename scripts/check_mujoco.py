from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "assets" / "scene" / "fr3_peg_in_hole_sanity.xml"


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(7)

    hole_body = model.body("hole_fixture").id
    peg_mount_body = model.body("peg_mount").id
    hole_site = model.site("hole_center").id
    peg_tip_site = model.site("peg_tip").id

    # Sanity-check randomization required by the task:
    # hole xy within a 10 cm x 10 cm reachable square; peg mounting offset within 0.5 cm x 0.5 cm.
    hole_xy_offset = rng.uniform(-0.05, 0.05, size=2)
    peg_xy_offset = rng.uniform(-0.0025, 0.0025, size=2)

    model.body_pos[hole_body, 0] = 0.42 + hole_xy_offset[0]
    model.body_pos[hole_body, 1] = 0.00 + hole_xy_offset[1]
    model.body_pos[peg_mount_body, 0] = peg_xy_offset[0]
    model.body_pos[peg_mount_body, 1] = peg_xy_offset[1]

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    for _ in range(1000):
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)

    peg_tip = data.site_xpos[peg_tip_site].copy()
    hole_center = data.site_xpos[hole_site].copy()
    xy_error = np.linalg.norm(peg_tip[:2] - hole_center[:2])

    print(f"mujoco_version={mujoco.__version__}")
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} nbody={model.nbody} ngeom={model.ngeom}")
    print(f"hole_xy_offset_m={hole_xy_offset.tolist()}")
    print(f"peg_mount_xy_offset_m={peg_xy_offset.tolist()}")
    print(f"peg_tip_xyz_m={peg_tip.tolist()}")
    print(f"hole_center_xyz_m={hole_center.tolist()}")
    print(f"peg_hole_xy_error_m={xy_error:.6f}")
    print("status=OK")


if __name__ == "__main__":
    main()
