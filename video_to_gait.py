"""Turn a walking video into one averaged gait cycle of joint angles.

Pipeline:
  1. MediaPipe Pose Landmarker (a pretrained CNN) finds 33 body points in 3D
     ("world landmarks", metres, hip-centred) in every frame.
  2. Left/right leg swaps (common in side views) are fixed by temporal
     continuity, and the trajectories are low-pass filtered.
  3. Joint angles are computed in the humanoid's convention (see
     build_humanoid.py: positive = flexion/abduction/dorsiflexion).
  4. Gait cycles are cut at right heel strikes, resampled to 0..100 % and
     averaged; left and right are merged into one symmetric gait.

    python video_to_gait.py videos/walk.mp4          # -> gait_reference.npz + .png
    python video_to_gait.py --default                # textbook normal gait

The result is consumed by train_video.py (and train_default.py for --default).
"""

import argparse
import urllib.request
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, find_peaks

N_PHASE = 100
MODEL_DIR = Path(__file__).parent / "models"
MODEL_URLS = {
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

# MediaPipe landmark indices
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32
LEFT_LEG, RIGHT_LEG = [L_KN, L_AN, L_HEEL, L_TOE], [R_KN, R_AN, R_HEEL, R_TOE]

# Joints the video can tell us about; every other actuated joint stays at 0.
VIDEO_JOINTS = [
    "lumbar_flex", "lumbar_bend", "lumbar_rot",
    "right_hip_flex", "right_hip_abd", "right_knee_flex", "right_ankle_dorsi",
    "left_hip_flex", "left_hip_abd", "left_knee_flex", "left_ankle_dorsi",
    "right_shoulder_flex", "right_shoulder_abd", "right_elbow_flex",
    "left_shoulder_flex", "left_shoulder_abd", "left_elbow_flex",
]


# ---------------------------------------------------------------- reference
def save_reference(path, angles, period, speed, source):
    """angles: dict joint name -> (N_PHASE,) radians, phase 0 = right heel strike."""
    np.savez(path, period=period, speed=speed, source=source,
             names=np.array(list(angles)), table=np.stack(list(angles.values()), 1))


def load_reference(path):
    z = np.load(path)
    return ({str(n): z["table"][:, i] for i, n in enumerate(z["names"])},
            float(z["period"]), float(z["speed"]), str(z["source"]))


def default_reference():
    """Textbook healthy gait (shapes after Winter 2009), degrees -> radians."""
    keys = {  # phase %, angle in degrees, for the RIGHT side
        "right_hip_flex": [(0, 25), (15, 20), (50, -10), (60, -5), (75, 20), (87, 28)],
        "right_knee_flex": [(0, 4), (15, 18), (40, 4), (60, 38), (72, 62), (85, 35), (96, 4)],
        "right_ankle_dorsi": [(0, 0), (8, -6), (45, 10), (62, -16), (72, -4), (85, 1)],
        "right_hip_abd": [(0, -1), (20, -5), (50, 0), (65, 4), (85, 1)],
        "right_shoulder_flex": [(0, -14), (50, 14)],
        "right_shoulder_abd": [(0, 6), (50, 6)],
        "right_elbow_flex": [(0, 12), (50, 30)],
    }
    angles = {}
    phi = np.arange(N_PHASE) / N_PHASE
    for name, pts in keys.items():
        x = np.array([p for p, _ in pts] + [pts[0][0] + 100]) / 100
        y = np.radians([a for _, a in pts] + [pts[0][1]])
        if len(pts) == 2:  # simple sinusoid between two extremes
            angles[name] = y[0] + (y[1] - y[0]) * 0.5 * (1 - np.cos(2 * np.pi * phi))
        else:
            angles[name] = CubicSpline(x, y, bc_type="periodic")(phi)
    for name in list(angles):
        angles[name.replace("right_", "left_")] = np.roll(angles[name], N_PHASE // 2)
    angles["lumbar_flex"] = np.full(N_PHASE, np.radians(3.0))
    return angles, 1.08, 1.3, "default (textbook normal gait)"


# ---------------------------------------------------------------- video -> landmarks
def ensure_model(kind):
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"pose_landmarker_{kind}.task"
    if not path.exists():
        print(f"Downloading MediaPipe pose model ({kind}) ...")
        urllib.request.urlretrieve(MODEL_URLS[kind], path)
    return path


def extract_landmarks(video, kind="full"):
    """Return fps, world landmarks (T, 33, 3) and visibility (T, 33)."""
    import os
    os.environ.setdefault("GLOG_minloglevel", "2")       # quieter MediaPipe logs
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(kind))),
        running_mode=vision.RunningMode.VIDEO)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pts, vis = [], []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(i * 1000 / fps))
            if res.pose_world_landmarks:
                w = res.pose_world_landmarks[0]
                pts.append([[p.x, p.y, p.z] for p in w])
                vis.append([p.visibility or 0.0 for p in w])
            else:
                pts.append(np.full((33, 3), np.nan))
                vis.append(np.zeros(33))
            i += 1
            if i % 50 == 0:
                print(f"  pose: frame {i}/{total}", end="\r")
    cap.release()
    print(f"  pose: {i} frames at {fps:.1f} fps            ")
    return fps, np.array(pts, float), np.array(vis, float)


def clean_landmarks(P, fps):
    """Fill gaps, undo left/right leg swaps, low-pass filter (6 Hz)."""
    T = len(P)
    ok = ~np.isnan(P[:, 0, 0])
    if ok.sum() < 0.5 * T:
        raise SystemExit("The person was detected in fewer than half the frames.")
    t = np.arange(T)
    for j in range(33):
        for k in range(3):
            P[:, j, k] = np.interp(t, t[ok], P[ok, j, k])
    swaps = 0
    for i in range(1, T):
        keep = (np.linalg.norm(P[i, LEFT_LEG] - P[i - 1, LEFT_LEG], axis=1).sum()
                + np.linalg.norm(P[i, RIGHT_LEG] - P[i - 1, RIGHT_LEG], axis=1).sum())
        swap = (np.linalg.norm(P[i, RIGHT_LEG] - P[i - 1, LEFT_LEG], axis=1).sum()
                + np.linalg.norm(P[i, LEFT_LEG] - P[i - 1, RIGHT_LEG], axis=1).sum())
        if swap < 0.5 * keep:
            P[i, LEFT_LEG], P[i, RIGHT_LEG] = P[i, RIGHT_LEG].copy(), P[i, LEFT_LEG].copy()
            swaps += 1
    if fps > 15:
        b, a = butter(4, 6.0 / (fps / 2))
        P = filtfilt(b, a, P, axis=0)
    return P, swaps


# ---------------------------------------------------------------- landmarks -> angles
def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angle_between(a, b):
    return np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1))


def in_frame(R, v):
    """Express world vectors v (T,3) in frames R (T,3,3) whose columns are axes."""
    return np.einsum("tji,tj->ti", R, v)


def frame_from(x_hint_y, z):
    """Right-handed frame with z given and y as close as possible to x_hint_y."""
    z = unit(z)
    x = unit(np.cross(x_hint_y, z))
    y = np.cross(z, x)
    return np.stack([x, y, z], -1)


def joint_angles(P):
    """Per-frame joint angles (radians) in the humanoid's convention."""
    mid_hip = (P[:, L_HIP] + P[:, R_HIP]) / 2
    mid_sh = (P[:, L_SH] + P[:, R_SH]) / 2
    # "up" = average trunk direction, so a tilted camera does not matter
    up = unit((mid_sh - mid_hip).mean(0))
    up = np.broadcast_to(up, mid_hip.shape)
    pelvis = frame_from(P[:, L_HIP] - P[:, R_HIP], up)  # x fwd, y left, z up
    trunk = frame_from(P[:, L_SH] - P[:, R_SH], mid_sh - mid_hip)

    A = {}
    # lumbar: trunk relative to pelvis, intrinsic Y-X-Z (same order as the model)
    Rrel = np.einsum("tji,tjk->tik", pelvis, trunk)
    from scipy.spatial.transform import Rotation
    e = Rotation.from_matrix(Rrel).as_euler("YXZ")
    A["lumbar_flex"], A["lumbar_bend"], A["lumbar_rot"] = e[:, 0], e[:, 1], e[:, 2]

    def swing(d, side):
        # model: d = (cos a sin f, s*sin a, -cos a cos f), s=+1 left / -1 right
        s = 1 if side == "left" else -1
        return np.arctan2(d[:, 0], -d[:, 2]), np.arcsin(np.clip(s * d[:, 1], -1, 1))

    for side, hip, kn, an, heel, toe, sh, el, wr in [
        ("right", R_HIP, R_KN, R_AN, R_HEEL, R_TOE, R_SH, R_EL, R_WR),
        ("left", L_HIP, L_KN, L_AN, L_HEEL, L_TOE, L_SH, L_EL, L_WR),
    ]:
        thigh, shank = P[:, kn] - P[:, hip], P[:, an] - P[:, kn]
        A[f"{side}_hip_flex"], A[f"{side}_hip_abd"] = swing(unit(in_frame(pelvis, thigh)), side)
        A[f"{side}_knee_flex"] = angle_between(thigh, shank)
        A[f"{side}_ankle_dorsi"] = np.pi / 2 - angle_between(-shank, P[:, toe] - P[:, heel])
        upper, fore = P[:, el] - P[:, sh], P[:, wr] - P[:, el]
        A[f"{side}_shoulder_flex"], A[f"{side}_shoulder_abd"] = swing(unit(in_frame(trunk, upper)), side)
        A[f"{side}_elbow_flex"] = angle_between(upper, fore)

    # step signal: + when the right foot is ahead (peaks = right heel strikes)
    step = ((P[:, R_AN] - P[:, L_AN]) * pelvis[:, :, 0]).sum(-1)
    leg_len = np.median(np.linalg.norm(P[:, R_KN] - P[:, R_HIP], axis=1)
                        + np.linalg.norm(P[:, R_AN] - P[:, R_KN], axis=1))
    return A, step, leg_len


def average_cycle(A, step, fps):
    s = step - step.mean()
    ac = np.correlate(s, s, "full")[len(s) - 1:]
    lo, hi = int(0.6 * fps), min(int(2.0 * fps), len(ac) - 1)  # 0.6-2 s per stride
    if hi <= lo:
        raise SystemExit("Video too short: need at least ~2 full strides.")
    period_frames = lo + int(np.argmax(ac[lo:hi]))
    peaks, _ = find_peaks(s, distance=int(0.7 * period_frames), prominence=0.3 * s.std())
    cycles = [(a, b) for a, b in zip(peaks[:-1], peaks[1:])
              if 0.75 * period_frames < b - a < 1.25 * period_frames]
    if not cycles:
        raise SystemExit("No complete gait cycle found. Is the person walking "
                         "for at least 2 strides with the legs visible?")
    out = {}
    for name, sig in A.items():
        rs = [np.interp(np.linspace(a, b, N_PHASE, endpoint=False), np.arange(len(sig)), sig)
              for a, b in cycles]
        out[name] = np.median(rs, 0)
    period = np.median([b - a for a, b in cycles]) / fps
    stride = np.median([s[a] for a, _ in cycles]) - np.min(s)  # right + left step
    return out, period, stride, len(cycles)


def symmetrize(A):
    """Merge left and right into one symmetric gait (halves the noise)."""
    h = N_PHASE // 2
    for name in [n for n in A if n.startswith("right_")]:
        other = name.replace("right_", "left_")
        r = 0.5 * (A[name] + np.roll(A[other], -h))
        A[name], A[other] = r, np.roll(r, h)
    return A


def check(A):
    """Warn about curves that do not look like walking (e.g. leg mix-ups)."""
    d = {k: np.degrees(v) for k, v in A.items()}
    warn = []
    knee = d["right_knee_flex"]
    if not 40 < knee.max() < 80:
        warn.append(f"peak swing knee flexion {knee.max():.0f} deg (normal 55-70)")
    if np.argmax(knee) < 40:
        warn.append("knee peak is in the first 40 % of the cycle: legs may be mixed up")
    hip = d["right_hip_flex"]
    if not 25 < np.ptp(hip) < 65:
        warn.append(f"hip flexion range {np.ptp(hip):.0f} deg (normal 40-50)")
    return warn


def from_video(video, kind="full", symmetric=True):
    fps, P, vis = extract_landmarks(video, kind)
    P, swaps = clean_landmarks(P, fps)
    A, step, leg_len = joint_angles(P)
    A, period, stride, n = average_cycle(A, step, fps)
    if symmetric:
        A = symmetrize(A)
    # stride in model units: scale by leg length (model leg = 0.491 * height)
    import re
    xml = (Path(__file__).parent / "humanoid.xml").read_text()
    H = float(re.search(r"humanoid_([\d.]+)m", xml).group(1))
    speed = float(np.clip(stride * (0.491 * H / leg_len) / period, 0.4, 2.0))
    print(f"  {n} gait cycles, stride period {period:.2f} s, speed ~{speed:.2f} m/s, "
          f"{swaps} leg-swap frames fixed")
    return A, period, speed, f"video {Path(video).name}"


def plot(angles, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref, *_ = default_reference()
    names = ["right_hip_flex", "right_knee_flex", "right_ankle_dorsi",
             "right_hip_abd", "right_shoulder_flex", "right_elbow_flex"]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    x = np.arange(N_PHASE)
    for ax, n in zip(axs.flat, names):
        ax.plot(x, np.degrees(ref[n]), "k--", lw=1, label="textbook normal")
        if n in angles:
            ax.plot(x, np.degrees(angles[n]), lw=2, label="this reference")
        ax.set_title(n)
        ax.set_xlabel("% gait cycle")
        ax.set_ylabel("deg")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", nargs="?")
    p.add_argument("--default", action="store_true", help="use textbook normal gait instead")
    p.add_argument("--heavy", action="store_true", help="slower, more accurate pose model")
    p.add_argument("--out", default="gait_reference.npz")
    a = p.parse_args()
    if a.default or not a.video:
        angles, period, speed, src = default_reference()
    else:
        angles, period, speed, src = from_video(a.video, "heavy" if a.heavy else "full")
    for w in check(angles):
        print("  WARNING:", w)
    save_reference(a.out, angles, period, speed, src)
    plot(angles, Path(a.out).with_suffix(".png"), src)
    print(f"Wrote {a.out} and {Path(a.out).with_suffix('.png')}")


if __name__ == "__main__":
    main()
