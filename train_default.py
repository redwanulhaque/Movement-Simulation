"""Teach the MuJoCo humanoid to walk with a textbook (default) gait. No video needed.

Stage 1  Reference gait                     (textbook normal gait, video_to_gait.py)
Stage 2  Imitation by policy search         (CMA-ES evolution strategy)
         A gait controller tracks the reference joint angles with PD servos,
         plus SIMBICON-style balance feedback. CMA-ES tunes ~30 controller
         parameters to maximise survival + similarity to the reference.
         The longer it runs, the closer the match.
Stage 3  Neural-network policy              (behaviour cloning + DAgger)
         An MLP learns to reproduce the tuned controller from simulated
         experience (supervised learning), then is refined with DAgger.

To learn from walking videos instead, use train_video.py (it reuses this file).

    python train_default.py                              # textbook gait, ~2.5 min total
    python train_default.py --minutes 4
    python train_default.py --watch runs/latest          # replay a trained result
    python train_default.py --watch runs/latest --policy controller
"""

import argparse
import csv
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np

import video_to_gait as vg

HERE = Path(__file__).parent
MODEL = HERE / "humanoid.xml"
CTRL_DT = 0.01          # controller runs at 100 Hz
EPISODE_S = 12.0        # length of one CMA-ES trial (longer = less "just survive the trial")
PHI = np.arange(vg.N_PHASE) / vg.N_PHASE
BASIS = np.stack([np.ones_like(PHI), np.cos(2 * np.pi * PHI), np.sin(2 * np.pi * PHI),
                  np.cos(4 * np.pi * PHI), np.sin(4 * np.pi * PHI)], 1)  # (100, 5)

# ------------------------------------------------------------------ parameters
# CMA-ES searches in normalised units x; real value = default + scale * x.
PARAMS = []  # (name, default, scale)
for joint, scale in [("hip_flex", 0.12), ("knee_flex", 0.12), ("ankle_dorsi", 0.08)]:
    PARAMS += [(f"{joint}_f{k}", 0.0, scale) for k in range(5)]   # Fourier correction
PARAMS += [(f"hip_abd_f{k}", 0.0, 0.04) for k in range(3)]
PARAMS += [
    ("ankle_inv_offset", 0.0, 0.04),
    ("lumbar_flex_offset", 0.0, 0.08),
    ("arm_swing_scale", 0.0, 0.3),
    ("log_period_scale", 0.0, 0.08),
    ("bal_sag_pos", 0.4, 0.3),     # swing hip flex += c_d * d + c_v * (v - v_ref)
    ("bal_sag_vel", 0.3, 0.2),
    ("bal_cor_pos", 0.6, 0.3),     # swing hip abd, same for the frontal plane
    ("bal_cor_vel", 0.3, 0.2),
    ("torso_pitch_kp", 1.0, 0.5),  # stance hip keeps the pelvis upright
    ("torso_pitch_kd", 0.1, 0.08),
    ("torso_roll_kp", 1.0, 0.5),
    ("torso_roll_kd", 0.1, 0.08),
    ("yaw_kp", 1.0, 0.5),          # stance hip rotation keeps walking straight
    ("yaw_kd", 0.2, 0.1),
    ("trunk_upright", 0.5, 0.3),   # lumbar keeps the chest upright in the world
]
P_NAMES = [p[0] for p in PARAMS]
P_DEF = np.array([p[1] for p in PARAMS])
P_SCALE = np.array([p[2] for p in PARAMS])


def decode(x):
    return dict(zip(P_NAMES, P_DEF + P_SCALE * np.asarray(x)))


# ------------------------------------------------------------------ environment
class Walker:
    """Humanoid + phase clock. The phase advances with time and snaps to the
    next half-cycle when the swing foot touches down (as in SIMBICON)."""

    def __init__(self, ref_path):
        self.m = mujoco.MjModel.from_xml_path(str(MODEL))
        self.d = mujoco.MjData(self.m)
        m = self.m
        angles, self.period, self.speed, self.source = vg.load_reference(ref_path)
        self.act = [m.actuator(i).name for i in range(m.nu)]
        self.ref = np.zeros((vg.N_PHASE, m.nu))
        for i, n in enumerate(self.act):
            if n in angles:
                self.ref[:, i] = angles[n]
        lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        self.ref = np.clip(self.ref, lo, hi)
        self.lo, self.hi = lo, hi
        jid = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[jid]
        self.dadr = m.jnt_dofadr[jid]
        self.a = {n: i for i, n in enumerate(self.act)}
        self.ankle = [m.site("right_ankle").id, m.site("left_ankle").id]
        self.touch = [m.sensor_adr[m.sensor("right_foot_touch").id],
                      m.sensor_adr[m.sensor("left_foot_touch").id]]
        self.feet = [m.geom("right_foot").id, m.geom("left_foot").id]
        self.nsub = int(round(CTRL_DT / m.opt.timestep))
        self.hip_z = m.body("pelvis").pos[2]

    # -- helpers
    def ref_at(self, phi, table=None):
        t = self.ref if table is None else table
        i = phi * vg.N_PHASE
        k = int(i) % vg.N_PHASE
        w = i - int(i)
        return (1 - w) * t[k] + w * t[(k + 1) % vg.N_PHASE]

    def reset(self, phi=0.0, period=None):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        T = period or self.period
        d.qpos[self.qadr] = self.ref_at(phi)
        dq = (self.ref_at(phi + 0.01) - self.ref_at(phi)) / (0.01 * T)
        d.qvel[self.dadr] = dq
        d.qvel[0] = self.speed
        mujoco.mj_kinematics(m, d)
        # put the lowest foot corner on the floor
        low = min(d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
                  for g in self.feet)
        d.qpos[2] -= low - 0.002
        mujoco.mj_forward(m, d)
        self.phi, self.T = phi, T
        self.ctrl = d.qpos[self.qadr].copy()

    def heading_frame(self):
        R = self.d.xmat[1].reshape(3, 3)
        fx = R[:2, 0] / (np.linalg.norm(R[:2, 0]) + 1e-9)
        return fx, np.array([-fx[1], fx[0]]), R

    def state_info(self):
        """Quantities the controller's feedback uses (heading frame)."""
        d = self.d
        fx, fy, R = self.heading_frame()
        swing = 1 if self.phi % 1.0 < 0.5 else 0       # 0 = right, 1 = left
        stance = 1 - swing
        com = d.subtree_com[1]
        rel = com[:2] - d.site_xpos[self.ankle[stance]][:2]
        v = d.qvel[:2]
        z = R[:, 2]                                      # pelvis up axis
        pitch = np.arctan2(z[:2] @ fx, z[2])
        roll = np.arctan2(-(z[:2] @ fy), z[2])
        w = d.qvel[3:6]                                  # local angular velocity
        return dict(swing=swing, stance=stance, d_sag=rel @ fx, d_cor=rel @ fy,
                    v_sag=v @ fx, v_cor=v @ fy, pitch=pitch, roll=roll,
                    pitch_rate=w[1], roll_rate=w[0],
                    yaw=np.arctan2(fx[1], fx[0]), yaw_rate=w[2])

    def advance_phase(self):
        self.phi += CTRL_DT / self.T
        p = self.phi % 1.0
        # foot-strike: swing foot touching down late in its swing ends the half-cycle
        if p < 0.5 and p > 0.35 and self.d.sensordata[self.touch[1]] > 1.0:
            self.phi = np.floor(self.phi) + 0.5
        elif p >= 0.5 and p > 0.85 and self.d.sensordata[self.touch[0]] > 1.0:
            self.phi = np.floor(self.phi) + 1.0

    def fallen(self):
        d = self.d
        return d.qpos[2] < 0.65 * self.hip_z or d.xmat[1][8] < 0.5  # pelvis tilt > 60 deg

    def step(self, ctrl):
        self.ctrl = np.clip(ctrl, self.lo, self.hi)
        self.d.ctrl[:] = self.ctrl
        mujoco.mj_step(self.m, self.d, nstep=self.nsub)
        self.advance_phase()

    def obs(self):
        """Observation for the neural network policy."""
        d = self.d
        fx, fy, R = self.heading_frame()
        H = np.array([[fx[0], fx[1], 0], [fy[0], fy[1], 0], [0, 0, 1]])
        com = d.subtree_com[1]
        feet = [H @ (d.site_xpos[s] - com) for s in self.ankle]
        p = 2 * np.pi * self.phi
        return np.concatenate([
            [np.sin(p), np.cos(p), d.qpos[2]],
            d.qpos[self.qadr], 0.1 * d.qvel[self.dadr],
            R.T @ np.array([0, 0, 1.0]), 0.1 * d.qvel[3:6], H @ d.qvel[:3],
            feet[0], feet[1], np.tanh(d.sensordata[self.touch] / 200.0),
        ])


# ------------------------------------------------------------------ controller
class Controller:
    def __init__(self, env, x):
        self.env, self.p = env, decode(x)
        p, a = self.p, env.a
        self.T = env.period * np.exp(p["log_period_scale"])
        table = env.ref.copy()
        h = vg.N_PHASE // 2
        for joint, nf in [("hip_flex", 5), ("knee_flex", 5), ("ankle_dorsi", 5), ("hip_abd", 3)]:
            corr = BASIS[:, :nf] @ np.array([p[f"{joint}_f{k}"] for k in range(nf)])
            table[:, a[f"right_{joint}"]] += corr
            table[:, a[f"left_{joint}"]] += np.roll(corr, h)   # same gait, half a cycle later
        table[:, a["right_ankle_inv"]] += p["ankle_inv_offset"]
        table[:, a["left_ankle_inv"]] += p["ankle_inv_offset"]
        table[:, a["lumbar_flex"]] += p["lumbar_flex_offset"]
        for s in ("right", "left"):
            i = a[f"{s}_shoulder_flex"]
            table[:, i] = table[:, i].mean() + (1 + p["arm_swing_scale"]) * (table[:, i] - table[:, i].mean())
        self.table = table
        names = ("hip_flex", "hip_abd", "hip_rot")
        self.lumbar = a["lumbar_flex"]
        self.idx = [[a[f"{s}_{n}"] for n in names] for s in ("right", "left")]

    def __call__(self):
        env, p = self.env, self.p
        u = env.ref_at(env.phi, self.table)
        s = env.state_info()
        (sw_flex, sw_abd, _), (st_flex, st_abd, st_rot) = self.idx[s["swing"]], self.idx[s["stance"]]
        # SIMBICON foot placement: step further in the direction the body is falling
        u[sw_flex] += p["bal_sag_pos"] * s["d_sag"] + p["bal_sag_vel"] * (s["v_sag"] - env.speed)
        side = 1.0 if s["swing"] == 1 else -1.0          # abduction direction of swing leg
        u[sw_abd] += side * (p["bal_cor_pos"] * s["d_cor"] + p["bal_cor_vel"] * s["v_cor"])
        # stance hip keeps the pelvis upright
        u[st_flex] -= p["torso_pitch_kp"] * s["pitch"] + p["torso_pitch_kd"] * s["pitch_rate"]
        st_side = 1.0 if s["stance"] == 0 else -1.0
        u[st_abd] -= st_side * (p["torso_roll_kp"] * s["roll"] + p["torso_roll_kd"] * s["roll_rate"])
        # stance hip rotation turns the body back to the original heading
        u[st_rot] += st_side * (p["yaw_kp"] * s["yaw"] + p["yaw_kd"] * s["yaw_rate"])
        u[self.lumbar] -= p["trunk_upright"] * s["pitch"]
        return u


# ------------------------------------------------------------------ evaluation
def rollout(env, policy, seconds, T, push=False, noise=0.0, rng=None, record=None, expert=None):
    """Run one episode. Returns metrics; optionally records (obs, expert action)."""
    env.reset(0.0, T)
    n = int(seconds / CTRL_DT)
    err, alive = 0.0, 0
    x0 = env.d.qpos[0]
    for t in range(n):
        if record is not None:
            record.append((env.obs(), (expert or policy)()))
        u = policy()
        if noise:
            u = u + rng.normal(0, noise, u.shape)
        if push and t == n // 2:
            env.d.xfrc_applied[1, :2] = rng.normal(0, 150, 2)
        if push and t == n // 2 + 10:
            env.d.xfrc_applied[1, :2] = 0
        env.step(u)
        if env.fallen():
            break
        e = env.d.qpos[env.qadr] - env.ref_at(env.phi)
        err += np.mean(e ** 2)
        alive += 1
    tt = max(alive, 1) * CTRL_DT
    # env.phi counts gait cycles walked (it also jumps ahead at each foot strike),
    # so this is the stride period the walker really used
    stride = tt / max(env.phi, 0.25)
    return dict(alive=alive / n, track_deg=np.degrees(np.sqrt(err / max(alive, 1))),
                stride_s=stride, period_dev=abs(np.log(stride / env.period)),
                speed=(env.d.qpos[0] - x0) / tt, progress=(env.d.qpos[0] - x0) / seconds, lateral=abs(env.d.qpos[1]),
                heading=abs(np.arctan2(env.d.xmat[1][3], env.d.xmat[1][0])))


# Cost weights. Falling must stay the most expensive thing, but copying the
# reference has to matter enough that different references give different gaits.
FALL_W = 20.0     # per fraction of the trial not survived
TRACK_W = 0.3     # per degree RMS joint-angle error vs the reference (was 0.1)
PERIOD_W = 8.0    # per unit |log(stride period / reference period)|: keep the video's rhythm
SPEED_W = 5.0     # per m/s away from the reference walking speed


def cost(r, v_ref):
    return (FALL_W * (1 - r["alive"]) + TRACK_W * r["track_deg"] + SPEED_W * abs(r["progress"] - v_ref)
            + PERIOD_W * r["period_dev"] + 0.5 * r["lateral"] + 0.5 * r["heading"])


_ENV = None


def _init_worker(ref_path):
    global _ENV
    _ENV = Walker(ref_path)


TRAIN_NOISE = 0.02     # rad of random motor-command noise during search -> robust gaits


def _evaluate(args):
    """Average cost over 2 noisy trials. All candidates of a generation share the
    same noise seeds (common random numbers), so the comparison is fair."""
    x, seed, seconds = args
    c = Controller(_ENV, x)
    rs = [rollout(_ENV, c, seconds, c.T, noise=TRAIN_NOISE, rng=np.random.default_rng(seed + k))
          for k in range(2)]
    r = {k: float(np.mean([q[k] for q in rs])) for k in rs[0]}
    return cost(r, _ENV.speed), r


# ------------------------------------------------------------------ stage 2: CMA-ES
def train_controller(ref_path, minutes, out, workers, init=None):
    import cma
    env = Walker(ref_path)
    if init is not None and Path(init).exists():
        x0, sigma0 = np.load(init), 0.25        # warm start: adapt a gait that already walks
        print(f"  warm start from {init}")
    else:
        x0, sigma0 = np.zeros(len(PARAMS)), 0.5
    es = cma.CMAEvolutionStrategy(x0, sigma0,
                                  {"popsize": 2 * workers, "seed": 1, "verbose": -9})
    best_x, best_c, best_r = x0, np.inf, None
    log = []
    t0 = time.time()
    print(f"\n[Stage 2] CMA-ES policy search: {len(PARAMS)} parameters, "
          f"{2 * workers} trials/generation on {workers} cores, budget {minutes:g} min")
    print(f"   time  gen   best cost   walks for   reference match   speed   stride (ref {env.period:.2f} s)")
    with mp.Pool(workers, _init_worker, (str(ref_path),)) as pool:
        gen, next_print, finalists = 0, 0.0, []
        while time.time() - t0 < minutes * 60 and not es.stop():
            X = es.ask()
            res = pool.map(_evaluate, [(x, 1000 * gen, EPISODE_S) for x in X])
            es.tell(X, [c for c, _ in res])
            gen += 1
            i = int(np.argmin([c for c, _ in res]))
            if res[i][0] < best_c:
                best_c, best_r, best_x = res[i][0], res[i][1], np.array(X[i])
                finalists.append(best_x)
            el = time.time() - t0
            log.append(dict(time_s=round(el, 1), generation=gen, best_cost=best_c,
                            alive=best_r["alive"], track_deg=best_r["track_deg"],
                            speed=best_r["speed"], stride_s=best_r["stride_s"]))
            if el >= next_print:
                next_print += 5
                print(f"  {el:5.0f}s {gen:4d}   {best_c:8.3f}   {best_r['alive'] * EPISODE_S:5.1f} s"
                      f"      {best_r['track_deg']:5.1f} deg RMS  {best_r['speed']:.2f} m/s"
                      f"   {best_r['stride_s']:.2f} s")
        # final selection: the search mean and the last few record holders,
        # each judged on 4 noisy 20 s walks
        cands = [np.array(es.result.xfavorite)] + finalists[-5:]
        scores = []
        for x in cands:
            rs = pool.map(_evaluate, [(x, 10 ** 6 + 2 * k, 20.0) for k in range(2)])
            scores.append(np.mean([c for c, _ in rs]))
        best_x = cands[int(np.argmin(scores))]
    c = Controller(env, best_x)
    long = rollout(env, c, 20.0, c.T)
    print(f"  done: {gen} generations, {gen * 2 * workers} trials. 20 s test walk: "
          f"walked {long['alive'] * 20:.1f} s, joint error {long['track_deg']:.1f} deg RMS, "
          f"speed {long['speed']:.2f} m/s (reference {env.speed:.2f}), "
          f"stride {long['stride_s']:.2f} s (reference {env.period:.2f})")
    np.save(out / "controller_params.npy", best_x)
    with open(out / "cma_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, log[0].keys())
        w.writeheader()
        w.writerows(log)
    return best_x, log


# ------------------------------------------------------------------ stage 3: neural network
def train_network(ref_path, x, out, seconds_budget=60):
    import torch
    from torch import nn
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    env = Walker(ref_path)
    ctrl = Controller(env, x)
    rng = np.random.default_rng(0)
    print("\n[Stage 3] Neural network policy (behaviour cloning + DAgger)")

    # Behaviour cloning data: the controller drives with action noise (so the data
    # contains recoveries), each state is labelled with the clean controller action.
    data = []
    for ep in range(12):
        rollout(env, ctrl, 8.0, ctrl.T, noise=0.05, rng=rng, record=data, expert=ctrl)
    obs_dim, act_dim = len(data[0][0]), env.m.nu

    net = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                        nn.Linear(256, act_dim))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    stats = {}
    history = []

    def fit(epochs):
        O = np.array([o for o, _ in data], np.float32)
        A = np.array([a for _, a in data], np.float32)
        if not stats:
            stats.update(om=O.mean(0), os=O.std(0) + 1e-3, am=A.mean(0), as_=A.std(0) + 1e-3)
        On = torch.tensor((O - stats["om"]) / stats["os"])
        An = torch.tensor((A - stats["am"]) / stats["as_"])
        perm = torch.randperm(len(On))
        nval = len(On) // 10
        val, tr = perm[:nval], perm[nval:]
        for ep in range(epochs):
            net.train()
            for b in tr[torch.randperm(len(tr))].split(512):
                loss = ((net(On[b]) - An[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                tl = ((net(On[tr]) - An[tr]) ** 2).mean().item()
                vl = ((net(On[val]) - An[val]) ** 2).mean().item()
            history.append(dict(epoch=len(history) + 1, samples=len(On), train_loss=tl, val_loss=vl))
        return tl, vl

    def net_policy():
        o = (env.obs().astype(np.float32) - stats["om"]) / stats["os"]
        with torch.no_grad():
            a = net(torch.from_numpy(o)).numpy()
        return a * stats["as_"] + stats["am"]

    t0 = time.time()
    tl, vl = fit(40)
    r = rollout(env, net_policy, 20.0, ctrl.T)
    print(f"  behaviour cloning: {len(data)} samples, val loss {vl:.4f}, "
          f"network walks {r['alive'] * 20:.1f} / 20 s")
    # DAgger: let the network drive, ask the controller what it should have done
    import copy
    best = (r["alive"], -r["track_deg"]), copy.deepcopy(net.state_dict()), r
    rounds, streak = 0, 0
    while time.time() - t0 < seconds_budget and rounds < 15 and streak < 2:
        for ep in range(5):
            rollout(env, net_policy, 8.0, ctrl.T, record=data, expert=ctrl)
        tl, vl = fit(15)
        rounds += 1
        r = rollout(env, net_policy, 20.0, ctrl.T)
        streak = streak + 1 if r["alive"] == 1.0 else 0
        print(f"  DAgger round {rounds}: {len(data)} samples, val loss {vl:.4f}, "
              f"network walks {r['alive'] * 20:.1f} / 20 s, joint error {r['track_deg']:.1f} deg")
        if (r["alive"], -r["track_deg"]) > best[0]:
            best = (r["alive"], -r["track_deg"]), copy.deepcopy(net.state_dict()), r
    net.load_state_dict(best[1])
    r = best[2]
    print(f"  kept the best network: walks {r['alive'] * 20:.1f} / 20 s, joint error {r['track_deg']:.1f} deg")
    torch.save({"net": net.state_dict(), "stats": stats, "obs_dim": obs_dim, "act_dim": act_dim}, out / "policy.pt")
    with open(out / "bc_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, history[0].keys())
        w.writeheader()
        w.writerows(history)
    return history, r


def load_network(env, path):
    import torch
    from torch import nn
    ck = torch.load(path, weights_only=False)
    net = nn.Sequential(nn.Linear(ck["obs_dim"], 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                        nn.Linear(256, ck["act_dim"]))
    net.load_state_dict(ck["net"])
    net.eval()
    s = ck["stats"]

    def policy():
        o = (env.obs().astype(np.float32) - s["om"]) / s["os"]
        with torch.no_grad():
            return net(torch.from_numpy(o)).numpy() * s["as_"] + s["am"]
    return policy


def plot_curves(cma_log, bc_log, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    t = [r["time_s"] for r in cma_log]
    ax[0].plot(t, [r["alive"] * EPISODE_S for r in cma_log])
    ax[0].set(title="CMA-ES: time walked before falling", xlabel="training time (s)", ylabel="s")
    ax[1].plot(t, [r["track_deg"] for r in cma_log])
    ax[1].set(title="CMA-ES: joint-angle error vs reference", xlabel="training time (s)", ylabel="deg RMS")
    if bc_log:
        ax[2].plot([r["train_loss"] for r in bc_log], label="train")
        ax[2].plot([r["val_loss"] for r in bc_log], label="validation")
        ax[2].set(title="Neural network (BC + DAgger) loss", xlabel="epoch", ylabel="MSE (normalised)")
        ax[2].set_yscale("log")
        ax[2].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------ viewer
def watch(run, which):
    import mujoco.viewer
    ref = run / "gait_reference.npz"
    env = Walker(ref)
    ctrl = Controller(env, np.load(run / "controller_params.npy"))
    if which == "network" and (run / "policy.pt").exists():
        policy = load_network(env, run / "policy.pt")
    else:
        which, policy = "controller", ctrl
    print(f"Showing the {which} policy ({env.source}). Close the window to quit.")
    env.reset(0.0, ctrl.T)
    with mujoco.viewer.launch_passive(env.m, env.d) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.m.body("pelvis").id
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 4.0, 90.0, -10.0
        while v.is_running():
            t = time.time()
            env.step(policy())
            if env.fallen():
                time.sleep(1.0)
                env.reset(0.0, ctrl.T)
            v.sync()
            time.sleep(max(0.0, CTRL_DT - (time.time() - t)))


# ------------------------------------------------------------------ main
def common_args(description):
    """Command-line options shared by train_default.py and train_video.py."""
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", help="use an existing gait_reference.npz")
    p.add_argument("--minutes", type=float, default=2.0, help="CMA-ES time budget")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--no-network", action="store_true", help="skip stage 3")
    p.add_argument("--init", default=str(HERE / "controller_init.npy"),
                   help="controller to start the search from (warm start)")
    p.add_argument("--from-scratch", action="store_true", help="ignore --init")
    p.add_argument("--save-init", action="store_true",
                   help="save the result as the warm start for future runs")
    p.add_argument("--no-view", action="store_true")
    p.add_argument("--watch", help="replay a run folder instead of training")
    p.add_argument("--policy", choices=["network", "controller"], default="network")
    return p


def run(a, tag, make_reference, view=True):
    """Stage 1 via make_reference() -> (angles, period, speed, source), then stages 2-3.
    Returns the run folder."""
    out = HERE / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "_" + tag)
    out.mkdir(parents=True)
    ref = out / "gait_reference.npz"
    t0 = time.time()
    print("[Stage 1] Reference gait")
    if a.reference:
        shutil.copy(a.reference, ref)
        angles, *_ = vg.load_reference(ref)
    else:
        angles, period, speed, src = make_reference()
        vg.save_reference(ref, angles, period, speed, src)
    warnings = vg.check(angles)
    for w in warnings:
        print("  WARNING:", w)
    if warnings:
        print("  The reference does not look like normal walking. Check "
              f"{out / 'gait_reference.png'}; the walker will copy whatever is in it.")
    vg.plot(angles, out / "gait_reference.png", vg.load_reference(ref)[3])

    x, cma_log = train_controller(ref, a.minutes, out, a.workers,
                                  None if a.from_scratch else a.init)
    if a.save_init:
        np.save(a.init, x)
        print(f"  saved as warm start: {a.init}")
    bc_log = None
    if not a.no_network:
        bc_log, _ = train_network(ref, x, out)
    plot_curves(cma_log, bc_log, out)
    latest = HERE / "runs" / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out, latest)
    print(f"\nTotal time {time.time() - t0:.0f} s. Results in {out}")
    if view and not a.no_view:
        watch(out, "network" if not a.no_network else "controller")
    return out


def main():
    a = common_args(__doc__).parse_args()
    if a.watch:
        watch(Path(a.watch), a.policy)
        return
    run(a, "default", vg.default_reference)


if __name__ == "__main__":
    main()
