"""Put trained walkers side by side: the default (textbook) gait vs video gaits.

For every run folder it simulates a 20 s walk with the trained policy and
reports how far it walked, its speed and stride period, and how closely it
matches its own reference. It writes, into runs/compare_<time>/:

    comparison.png   hip / knee / ankle angle over the gait cycle, per run:
                     solid = what the simulated walker did,
                     dashed = the reference it was trained to copy
    summary.csv      the numbers printed in the table
    comparison.mp4   all walkers rendered next to each other (side view)

    python compare.py                       # newest default run vs newest video runs
    python compare.py runs/A runs/B ...     # these runs (newest default run added)
    python compare.py --no-video            # skip the video, just plot + table
    python compare.py --policy network      # use the neural network instead of the controller
"""

import argparse
import csv
import time
from pathlib import Path

import mujoco
import numpy as np

import train_default as td
import video_to_gait as vg

RUNS = td.HERE / "runs"
JOINTS = [("right_hip_flex", "Hip flexion"), ("right_knee_flex", "Knee flexion"),
          ("right_ankle_dorsi", "Ankle dorsiflexion")]
N_BINS = 25
SIM_S, SKIP_S = 20.0, 3.0      # simulate 20 s, ignore the first 3 s (start-up)


def trained(run):
    return (run / "controller_params.npy").exists() and (run / "gait_reference.npz").exists()


def newest(pattern):
    runs = sorted(r for r in RUNS.glob(pattern) if r.is_dir() and trained(r))
    return runs[-1] if runs else None


def pick_runs(paths):
    runs = [Path(p) for p in paths]
    for r in runs:
        if not trained(r):
            raise SystemExit(f"{r} is not a finished training run")
    if not any(r.name.endswith("_default") for r in runs):
        d = newest("*_default")
        if d:
            runs.insert(0, d)
    if len(runs) <= 1 and not paths:   # nothing given: newest run of each video
        latest = {}
        for r in sorted(RUNS.glob("*_video_*")):
            if trained(r):
                latest[r.name.split("_video_", 1)[1]] = r
        runs += list(latest.values())
    if not runs:
        raise SystemExit("No trained runs found in runs/. Train with train_default.py / train_video.py first.")
    return runs


def label(run):
    name = run.name.split("_", 1)[-1]          # drop the date and time
    return "default (textbook)" if name == "default" else name.replace("video_", "video ")


def make_policy(env, run, which):
    ctrl = td.Controller(env, np.load(run / "controller_params.npy"))
    if which == "network" and (run / "policy.pt").exists():
        return ctrl, td.load_network(env, run / "policy.pt")
    return ctrl, ctrl


def analyse(run, which):
    """Simulate a walk and summarise it."""
    env = td.Walker(run / "gait_reference.npz")
    ctrl, policy = make_policy(env, run, which)
    env.reset(0.0, ctrl.T)
    n, skip = int(SIM_S / td.CTRL_DT), int(SKIP_S / td.CTRL_DT)
    q, phase, err = [], [], []
    x0, phi0, steps = None, None, 0
    for t in range(n):
        env.step(policy())
        if env.fallen():
            break
        steps += 1
        if t == skip:
            x0, phi0 = env.d.qpos[0], env.phi
        if t >= skip:
            q.append(env.d.qpos[env.qadr].copy())
            phase.append(env.phi % 1.0)
            err.append(np.mean((env.d.qpos[env.qadr] - env.ref_at(env.phi)) ** 2))
    walked = steps * td.CTRL_DT
    res = dict(run=run.name, label=label(run), source=env.source, walked_s=round(walked, 1),
               ref_speed=round(env.speed, 2), ref_stride_s=round(env.period, 2))
    if len(q) > 100:
        dur = len(q) * td.CTRL_DT
        q, phase = np.array(q), np.array(phase)
        res.update(speed=round((env.d.qpos[0] - x0) / dur, 2),
                   stride_s=round(dur / max(env.phi - phi0, 1e-3), 2),
                   track_deg=round(float(np.degrees(np.sqrt(np.mean(err)))), 1))
        b = np.minimum((phase * N_BINS).astype(int), N_BINS - 1)
        curves = np.full((N_BINS, q.shape[1]), np.nan)
        for i in range(N_BINS):
            if (b == i).any():
                curves[i] = q[b == i].mean(0)
        ok = ~np.isnan(curves[:, 0])           # fill bins skipped at foot strikes
        x = np.arange(N_BINS)
        for j in range(q.shape[1]):
            curves[:, j] = np.interp(x, x[ok], curves[ok, j], period=N_BINS)
        res["curves"] = curves
    else:
        res.update(speed=np.nan, stride_s=np.nan, track_deg=np.nan, curves=None)
    res["ref"], res["a"] = env.ref, env.a
    return res


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(JOINTS), figsize=(15, 4.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    xs = (np.arange(N_BINS) + 0.5) * 100 / N_BINS
    xr = np.arange(vg.N_PHASE) * 100 / vg.N_PHASE
    for ax, (joint, title) in zip(axs, JOINTS):
        for k, r in enumerate(results):
            c, j = colors[k % len(colors)], r["a"][joint]
            ax.plot(xr, np.degrees(r["ref"][:, j]), "--", color=c, lw=1, alpha=0.7)
            if r["curves"] is not None:
                ax.plot(xs, np.degrees(r["curves"][:, j]), "-", color=c, lw=2, label=r["label"])
        ax.set(title=title, xlabel="% gait cycle (0 = right heel strike)", ylabel="deg")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8, title="solid: simulated\ndashed: reference", title_fontsize=8)
    fig.suptitle("Simulated walking: default gait vs video gaits")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def render_video(runs, which, path, seconds=10.0, fps=30, size=(480, 400)):
    import cv2
    w, h = size
    sims = []
    for run in runs:
        env = td.Walker(run / "gait_reference.npz")
        ctrl, policy = make_policy(env, run, which)
        env.reset(0.0, ctrl.T)
        rend = mujoco.Renderer(env.m, h, w)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = env.m.body("pelvis").id
        cam.distance, cam.azimuth, cam.elevation = 4.0, 90.0, -10.0
        sims.append(dict(env=env, ctrl=ctrl, policy=policy, rend=rend, cam=cam, label=label(run), falls=0))
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * len(sims), h))
    per_frame = max(1, int(round(1.0 / (fps * td.CTRL_DT))))
    for f in range(int(seconds * fps)):
        tiles = []
        for s in sims:
            env = s["env"]
            for _ in range(per_frame):
                env.step(s["policy"]())
                if env.fallen():
                    s["falls"] += 1
                    env.reset(0.0, s["ctrl"].T)
            s["rend"].update_scene(env.d, s["cam"])
            img = cv2.cvtColor(s["rend"].render(), cv2.COLOR_RGB2BGR)
            text = f"{s['label']}  {env.d.qpos[0]:.1f} m" + (f"  falls {s['falls']}" if s["falls"] else "")
            cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
            tiles.append(img)
        out.write(np.hstack(tiles))
    out.release()
    for s in sims:
        s["rend"].close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run folders (default: newest default + newest video runs)")
    p.add_argument("--policy", choices=["controller", "network"], default="controller")
    p.add_argument("--no-video", action="store_true", help="skip rendering comparison.mp4")
    p.add_argument("--seconds", type=float, default=10.0, help="length of comparison.mp4")
    a = p.parse_args()

    runs = pick_runs(a.runs)
    out = RUNS / ("compare_" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True)
    print(f"Comparing {len(runs)} runs ({a.policy} policy, {SIM_S:g} s walk each):")
    results = [analyse(r, a.policy) for r in runs]

    cols = ["label", "walked_s", "speed", "ref_speed", "stride_s", "ref_stride_s", "track_deg"]
    head = ["run", "walked (s)", "speed", "ref speed", "stride (s)", "ref stride", "error vs ref (deg)"]
    print("  " + " | ".join(f"{c:>12}" if i else f"{c:<22}" for i, c in enumerate(head)))
    for r in results:
        print("  " + " | ".join(f"{r[c]:>12}" if i else f"{r[c]:<22}" for i, c in enumerate(cols)))
    base = results[0] if results[0]["label"].startswith("default") else None
    if base is not None and base["curves"] is not None:
        print("\n  How different each walk is from the default walk (RMS over the gait cycle, deg):")
        for r in results[1:]:
            if r["curves"] is not None:
                d = [np.degrees(np.sqrt(np.mean((r["curves"][:, r["a"][j]] - base["curves"][:, base["a"][j]]) ** 2)))
                     for j, _ in JOINTS]
                print(f"    {r['label']:<22} " + "  ".join(f"{t.split()[0].lower()} {v:4.1f}"
                                                         for (_, t), v in zip(JOINTS, d)))

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["run", "source"] + cols[1:])
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in w.fieldnames})
    plot(results, out / "comparison.png")
    if not a.no_video:
        print(f"\n  rendering {a.seconds:g} s side-by-side video...")
        render_video(runs, a.policy, out / "comparison.mp4", a.seconds)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
