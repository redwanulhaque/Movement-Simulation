"""Generate an anthropometric MuJoCo humanoid (humanoid.xml).

Segment lengths follow Winter's (2009) height fractions and segment masses
follow de Leva (1996, male), so the model scales with subject height and mass:

    python build_humanoid.py                      # 1.75 m, 70 kg -> humanoid.xml, then open viewer
    python build_humanoid.py --height 1.62 --mass 58 --out subject2.xml
    python build_humanoid.py --no-view            # just write + check the XML

Frame convention (MuJoCo default): x forward, y left, z up.
Joint sign convention is clinical: positive = flexion / abduction /
internal rotation / dorsiflexion / inversion on both sides, so left and right
angles from a pose estimator can be fed in without mirroring.
"""

import argparse
from pathlib import Path

# --- Anthropometry -------------------------------------------------------
# Lengths as fractions of standing height H (Winter 2009).
LEN = {
    "ankle_h": 0.039,     # floor to ankle joint
    "shank": 0.246,       # ankle -> knee
    "thigh": 0.245,       # knee -> hip
    "hip_half": 0.050,    # half distance between hip joint centres
    "lumbar": 0.090,      # hip centre -> lumbar joint (approx. L3/L4)
    "shoulder_z": 0.198,  # lumbar -> shoulder joint
    "shoulder_half": 0.115,
    "neck_z": 0.225,      # lumbar -> neck joint (C7)
    "upper_arm": 0.186,
    "forearm": 0.146,
    "hand": 0.108,
    "foot_len": 0.152,
    "foot_wid": 0.055,
    "heel_back": 0.038,   # ankle joint -> back of heel
}

# Mass as fractions of body mass M (de Leva 1996, male). Sums to 1.0.
MASS = {
    "head": 0.0694,
    "upper_trunk": 0.1596,
    "middle_trunk": 0.1633,
    "lower_trunk": 0.1117,
    "upper_arm": 0.0271,
    "forearm": 0.0162,
    "hand": 0.0061,
    "thigh": 0.1416,
    "shank": 0.0433,
    "foot": 0.0137,
}

# PD gains (DeepMimic humanoid values, defined for a ~70 kg subject) and
# torque limits in N*m. Both scale linearly with body mass.
GAINS = {  # joint group: (kp, kv, max torque)
    "lumbar": (1000, 100, 250),
    "neck": (100, 10, 50),
    "hip": (500, 50, 250),
    "knee": (500, 50, 250),
    "ankle": (400, 40, 150),
    "shoulder": (400, 40, 100),
    "elbow": (300, 30, 80),
}

# name, axis for the right side (left side mirrors y-sign rules below), range (deg)
JOINTS = {
    "lumbar": [("flex", (0, 1, 0), (-30, 60)),
               ("bend", (1, 0, 0), (-30, 30)),
               ("rot", (0, 0, 1), (-40, 40))],
    "neck": [("flex", (0, 1, 0), (-50, 60)),
             ("bend", (1, 0, 0), (-40, 40)),
             ("rot", (0, 0, 1), (-70, 70))],
    "hip": [("flex", (0, -1, 0), (-30, 120)),
            ("abd", (-1, 0, 0), (-30, 45)),
            ("rot", (0, 0, 1), (-40, 40))],
    "knee": [("flex", (0, 1, 0), (0, 145))],
    "ankle": [("dorsi", (0, -1, 0), (-50, 30)),
              ("inv", (1, 0, 0), (-25, 35))],
    "shoulder": [("flex", (0, -1, 0), (-60, 180)),
                 ("abd", (-1, 0, 0), (-30, 180)),
                 ("rot", (0, 0, 1), (-90, 90))],
    "elbow": [("flex", (0, -1, 0), (0, 150))],
}

# Mirroring a rotation axis across the sagittal plane (y -> -y) for the left
# side keeps the clinical meaning: flex/extend axes (along y) stay, abduction
# and rotation axes (along x and z) flip sign.
def mirror(axis):
    x, y, z = axis
    return (-x, y, -z)


def f(*v):
    return " ".join(f"{x:.4g}" for x in v)


def build(H: float, M: float) -> str:
    L = {k: v * H for k, v in LEN.items()}
    m = {k: v * M for k, v in MASS.items()}
    g = M / 70.0
    hip_z = L["ankle_h"] + L["shank"] + L["thigh"]

    out = []
    w = out.append

    def joints(group, side, indent):
        for name, axis, rng in JOINTS[group]:
            if side == "left":
                axis = mirror(axis)
            jname = f"{side + '_' if side else ''}{group}_{name}"
            w(f'{indent}<joint name="{jname}" class="{group}" axis="{f(*axis)}" range="{f(*rng)}"/>')

    def leg(side):
        s = 1 if side == "left" else -1
        foot_c = L["foot_len"] / 2 - L["heel_back"]
        toe_x = L["foot_len"] - L["heel_back"]
        rt, rs = 0.034 * H, 0.025 * H
        w(f'      <body name="{side}_thigh" pos="0 {f(s * L["hip_half"])} 0">')
        joints("hip", side, "        ")
        w(f'        <geom name="{side}_thigh" type="capsule" size="{f(rt)}" fromto="0 0 {f(-rt)} 0 0 {f(-L["thigh"] + rt / 2)}" mass="{f(m["thigh"])}"/>')
        w(f'        <site name="{side}_hip" pos="0 0 0"/>')
        w(f'        <body name="{side}_shank" pos="0 0 {f(-L["thigh"])}">')
        joints("knee", side, "          ")
        w(f'          <geom name="{side}_shank" type="capsule" size="{f(rs)}" fromto="0 0 {f(-rs / 2)} 0 0 {f(-L["shank"] + rs)}" mass="{f(m["shank"])}"/>')
        w(f'          <site name="{side}_knee" pos="0 0 0"/>')
        w(f'          <body name="{side}_foot" pos="0 0 {f(-L["shank"])}">')
        joints("ankle", side, "            ")
        hz = L["ankle_h"] / 2
        w(f'            <geom name="{side}_foot" class="foot" type="box" size="{f(L["foot_len"] / 2, L["foot_wid"] / 2, hz)}" pos="{f(foot_c, 0, -hz)}" mass="{f(m["foot"])}"/>')
        w(f'            <site name="{side}_ankle" pos="0 0 0"/>')
        w(f'            <site name="{side}_heel" pos="{f(-L["heel_back"], 0, -L["ankle_h"])}"/>')
        w(f'            <site name="{side}_toe" pos="{f(toe_x, 0, -L["ankle_h"])}"/>')
        w(f'            <site name="{side}_sole" class="touch" type="box" size="{f(L["foot_len"] / 2, L["foot_wid"] / 2, 0.006)}" pos="{f(foot_c, 0, -L["ankle_h"])}"/>')
        w("          </body>")
        w("        </body>")
        w("      </body>")

    def arm(side):
        s = 1 if side == "left" else -1
        ru, rf, rh = 0.022 * H, 0.018 * H, 0.024 * H
        w(f'        <body name="{side}_upper_arm" pos="0 {f(s * L["shoulder_half"])} {f(L["shoulder_z"])}">')
        joints("shoulder", side, "          ")
        w(f'          <geom name="{side}_upper_arm" type="capsule" size="{f(ru)}" fromto="0 0 {f(-ru)} 0 0 {f(-L["upper_arm"] + ru / 2)}" mass="{f(m["upper_arm"])}"/>')
        w(f'          <site name="{side}_shoulder" pos="0 0 0"/>')
        w(f'          <body name="{side}_forearm" pos="0 0 {f(-L["upper_arm"])}">')
        joints("elbow", side, "            ")
        w(f'            <geom name="{side}_forearm" type="capsule" size="{f(rf)}" fromto="0 0 {f(-rf / 2)} 0 0 {f(-L["forearm"])}" mass="{f(m["forearm"])}"/>')
        w(f'            <geom name="{side}_hand" type="capsule" size="{f(rh)}" fromto="0 0 {f(-L["forearm"] - rh)} 0 0 {f(-L["forearm"] - L["hand"] + rh)}" mass="{f(m["hand"])}" rgba="0.88 0.72 0.6 1"/>')
        w(f'            <site name="{side}_elbow" pos="0 0 0"/>')
        w(f'            <site name="{side}_wrist" pos="0 0 {f(-L["forearm"])}"/>')
        w("          </body>")
        w("        </body>")

    w(f'<mujoco model="anthropometric_humanoid_{H:.2f}m_{M:.0f}kg">')
    w('  <!-- Generated by build_humanoid.py: edit the generator, not this file. -->')
    w('  <compiler angle="degree" inertiafromgeom="true" autolimits="true"/>')
    w('  <option timestep="0.002" integrator="implicitfast"/>')
    w("")
    w("  <default>")
    w('    <geom type="capsule" condim="3" friction="1.0 0.05 0.01" rgba="0.35 0.55 0.8 1"/>')
    w('    <joint type="hinge" damping="1" armature="0.02" limited="true" stiffness="0"/>')
    w('    <site size="0.015" group="3" rgba="1 0.3 0.3 1"/>')
    for grp, (kp, kv, tau) in GAINS.items():
        w(f'    <default class="{grp}">')
        w(f'      <position kp="{f(kp * g)}" kv="{f(kv * g)}" forcerange="{f(-tau * g, tau * g)}"/>')
        w("    </default>")
    w('    <default class="foot"><geom rgba="0.2 0.35 0.6 1"/></default>')
    w('    <default class="touch"><site group="4" rgba="0 1 0 0.3"/></default>')
    w("  </default>")
    w("")
    w("  <visual>")
    w('    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/>')
    w('    <global offwidth="1280" offheight="720"/>')
    w("  </visual>")
    w("")
    w("  <asset>")
    w('    <texture name="grid" type="2d" builtin="checker" rgb1="0.45 0.45 0.45" rgb2="0.55 0.55 0.55" width="512" height="512"/>')
    w('    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0"/>')
    w('    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="0.95 0.95 1" width="256" height="256"/>')
    w("  </asset>")
    w("")
    w("  <worldbody>")
    w('    <light pos="0 0 4" dir="0 0 -1" directional="true" diffuse="0.7 0.7 0.7"/>')
    w('    <geom name="floor" type="plane" size="0 0 0.05" material="grid" rgba="1 1 1 1" condim="3"/>')
    w(f'    <body name="pelvis" pos="0 0 {f(hip_z)}">')
    w('      <freejoint name="root"/>')
    w('      <camera name="side" mode="trackcom" pos="0 -3.5 0.1" xyaxes="1 0 0 0 0 1"/>')
    w('      <camera name="front" mode="trackcom" pos="3.5 0 0.1" xyaxes="0 1 0 0 0 1"/>')
    rp = 0.050 * H
    w(f'      <geom name="pelvis" fromto="0 {f(-0.04 * H)} {f(0.02 * H)} 0 {f(0.04 * H)} {f(0.02 * H)}" size="{f(rp)}" mass="{f(m["lower_trunk"])}"/>')
    w('      <site name="pelvis" pos="0 0 0"/>')
    w('      <site name="imu" pos="0 0 0" size="0.02"/>')
    leg("right")
    leg("left")
    w(f'      <body name="torso" pos="0 0 {f(L["lumbar"])}">')
    joints("lumbar", "", "        ")
    w(f'        <geom name="abdomen" fromto="0 {f(-0.04 * H)} {f(0.045 * H)} 0 {f(0.04 * H)} {f(0.045 * H)}" size="{f(0.045 * H)}" mass="{f(m["middle_trunk"])}"/>')
    w(f'        <geom name="chest" fromto="0 {f(-0.05 * H)} {f(0.155 * H)} 0 {f(0.05 * H)} {f(0.155 * H)}" size="{f(0.055 * H)}" mass="{f(m["upper_trunk"])}"/>')
    w('        <site name="lumbar" pos="0 0 0"/>')
    w(f'        <body name="head" pos="0 0 {f(L["neck_z"])}">')
    joints("neck", "", "          ")
    rh = 0.062 * H
    w(f'          <geom name="neck" fromto="0 0 0 0 0 {f(0.03 * H)}" size="{f(0.022 * H)}" mass="{f(0.1 * m["head"])}"/>')
    w(f'          <geom name="head" type="sphere" pos="{f(0.01 * H, 0, 0.075 * H)}" size="{f(rh)}" mass="{f(0.9 * m["head"])}" rgba="0.88 0.72 0.6 1"/>')
    w('          <site name="neck" pos="0 0 0"/>')
    w(f'          <site name="nose" pos="{f(0.01 * H + rh, 0, 0.075 * H)}"/>')
    w("        </body>")
    arm("right")
    arm("left")
    w("      </body>")
    w("    </body>")
    w("  </worldbody>")
    w("")

    # Actuators: one PD position servo per hinge, ctrlrange = joint range.
    w("  <actuator>")
    order = ([("", "lumbar"), ("", "neck")]
             + [(s, grp) for s in ("right", "left") for grp in ("hip", "knee", "ankle")]
             + [(s, grp) for s in ("right", "left") for grp in ("shoulder", "elbow")])
    for side, grp in order:
        for name, _, rng in JOINTS[grp]:
            jn = f"{side + '_' if side else ''}{grp}_{name}"
            w(f'    <position name="{jn}" class="{grp}" joint="{jn}" ctrlrange="{f(*rng)}"/>')
    w("  </actuator>")
    w("")
    w("  <sensor>")
    w('    <accelerometer name="imu_acc" site="imu"/>')
    w('    <gyro name="imu_gyro" site="imu"/>')
    w('    <velocimeter name="imu_vel" site="imu"/>')
    w('    <framequat name="pelvis_quat" objtype="site" objname="imu"/>')
    w('    <subtreecom name="com" body="pelvis"/>')
    w('    <touch name="right_foot_touch" site="right_sole"/>')
    w('    <touch name="left_foot_touch" site="left_sole"/>')
    w("  </sensor>")
    w("")
    nhinge = sum(len(JOINTS[g]) for g in ("lumbar", "neck")) + 2 * sum(
        len(JOINTS[g]) for g in ("hip", "knee", "ankle", "shoulder", "elbow"))
    w("  <keyframe>")
    w(f'    <key name="stand" qpos="0 0 {f(hip_z)} 1 0 0 0 {" ".join(["0"] * nhinge)}" ctrl="{" ".join(["0"] * nhinge)}"/>')
    w("  </keyframe>")
    w("</mujoco>")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--height", type=float, default=1.75, help="standing height in m")
    p.add_argument("--mass", type=float, default=70.0, help="body mass in kg")
    p.add_argument("--out", default="humanoid.xml")
    p.add_argument("--no-view", action="store_true", help="only write and check the XML, don't open the viewer")
    a = p.parse_args()
    Path(a.out).write_text(build(a.height, a.mass), encoding="utf-8")
    print(f"Wrote {a.out} ({a.height} m, {a.mass} kg)")

    import mujoco
    model = mujoco.MjModel.from_xml_path(a.out)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)  # "stand" pose, motors holding it
    mujoco.mj_forward(model, data)
    print(f"Loaded: {model.nbody} bodies, {model.njnt} joints, {model.nu} actuators, "
          f"{model.body_subtreemass[1]:.1f} kg")

    if not a.no_view:
        import mujoco.viewer
        mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
