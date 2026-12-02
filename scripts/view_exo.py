"""Watch the knee exoskeleton in the MuJoCo viewer.

    uv run python scripts/view_exo.py                     # oracle controller (always the right mode)
    uv run python scripts/view_exo.py --controller fixed  # level-walking controller only: see it fail on stairs
    uv run python scripts/view_exo.py --save-only         # just write models/knee_exo.xml

The script first simulates a short walk (level walking -> stair ascent -> level -> stair descent -> ramps -> stand)
with exo_sim.KneeExo, then replays it in real time, looping. Two legs are shown side by side:
  brown = the simulated leg driven by the exo motor,  green (transparent) = the knee angle the user needed.
It also saves the bare model as models/knee_exo.xml, which can be dragged into the MuJoCo viewer
(`uv run python -m mujoco.viewer`) or into simulate.exe.
"""
import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import exo_sim as X

ROOT = Path(__file__).resolve().parent.parent
NAMES = {1: "Level walking", 2: "Ramp ascent", 3: "Ramp descent", 4: "Stair ascent", 5: "Stair descent", 6: "Standing"}
WALK = [1, 1, 1, 4, 4, 4, 1, 1, 5, 5, 5, 1, 1, 2, 2, 2, 1, 3, 3, 3, 1, 1, 6, 6]

# Viewer-only model: the exo leg plus a transparent "target" leg 0.35 m behind it, moved by hand (no physics).
GHOST = """
    <body name="target_thigh" pos="0 0.35 1">
      <geom type="capsule" fromto="0 0 0 0 0 -0.45" size="0.06" rgba=".2 .8 .3 .35" contype="0" conaffinity="0"/>
      <body name="target_shank" pos="0 0 -0.45">
        <joint name="target_knee" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.43" size="0.045" rgba=".2 .8 .3 .35" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.05 0 -0.46" size="0.11 0.04 0.03" rgba=".2 .8 .3 .35" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["oracle", "fixed"], default="oracle")
    ap.add_argument("--save-only", action="store_true")
    a = ap.parse_args()

    out = ROOT / "models" / "knee_exo.xml"
    out.parent.mkdir(exist_ok=True)
    out.write_text(X.MJCF.strip() + "\n", encoding="utf-8")
    print("saved", out)
    if a.save_only:
        return

    ref, T = X.knee_reference()
    exo = X.KneeExo(ref, T)
    ctrl = WALK if a.controller == "oracle" else [1] * len(WALK)
    log = exo.run(WALK, ctrl)
    m = X.metrics(log)
    print(f"{a.controller} controller: knee RMSE {m['RMSE [deg]']:.1f} deg, max error {m['max error [deg]']:.1f} deg")

    model = mujoco.MjModel.from_xml_string(X.MJCF.replace("</worldbody>", GHOST, 1))
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.azimuth, v.cam.elevation, v.cam.distance = 90, -8, 2.4
        v.cam.lookat[:] = (0, 0.17, 0.6)
        while v.is_running():
            start = time.perf_counter()
            for i in range(0, len(log["t"]), 10):  # 100 frames per second
                if not v.is_running():
                    break
                data.qpos[0], data.qpos[1] = log["q"][i], log["q_true"][i]
                mujoco.mj_forward(model, data)
                k = int(log["stride"][i])
                err = np.rad2deg(log["q"][i] - log["q_true"][i])
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             f"User is doing:\nExo controller uses:\nKnee error:\nController: ",
                             f"{NAMES[WALK[k]]}\n{NAMES[ctrl[k]]}\n{err:+.0f} deg\n{a.controller}"))
                v.sync()
                time.sleep(max(0.0, start + log["t"][i] - time.perf_counter()))


if __name__ == "__main__":
    main()
