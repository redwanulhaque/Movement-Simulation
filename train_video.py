"""Teach the MuJoCo humanoid to walk like the people in your videos.

Stage 1  Video -> reference gait            (MediaPipe CNN, video_to_gait.py)
         Each video is turned into one averaged gait cycle of joint angles.
         Results are cached in videos/.gait_cache, so each video is only
         processed once (delete the cache or pass --refresh to redo it).
Stage 2  Imitation by policy search         (CMA-ES, from train_default.py)
         Starts from the warm start (controller_init.npy, a gait that already
         walks) and gets 4 minutes by default, so it has time to reshape the
         gait to the video's joint angles and stride rhythm. --from-scratch
         ignores the warm start; that works for slow walks (video 1) but can
         fail to find any walking gait for fast ones.
Stage 3  Neural-network policy              (behaviour cloning + DAgger)

By default every video in videos/ gets its own training run, so each person's
style is kept. --merge averages all videos into one reference instead.
Afterwards compare.py puts the default and video results side by side.

    python train_video.py                               # one run per video in videos/
    python train_video.py --video videos/1.mp4          # just one video
    python train_video.py --merge                       # one run on the average of all videos
    python train_video.py --minutes 6                   # train longer
    python train_video.py --video videos/1.mp4 --from-scratch   # ignore the warm start
    python train_video.py --watch runs/latest           # replay a trained result
"""

from pathlib import Path

import numpy as np

import train_default as td
import video_to_gait as vg

VIDEO_DIR = td.HERE / "videos"
CACHE_DIR = VIDEO_DIR / ".gait_cache"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def find_videos(paths):
    if paths:
        vids = [Path(p) for p in paths]
        missing = [str(v) for v in vids if not v.is_file()]
        if missing:
            raise SystemExit(f"Video not found: {', '.join(missing)}")
        return vids
    vids = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in VIDEO_EXT)
    if not vids:
        raise SystemExit(f"No videos in {VIDEO_DIR}. Add walking videos or use train_default.py.")
    return vids


def gait_from_video(video, kind, refresh):
    """from_video() with a cache keyed on the file's size and modification time."""
    st = video.stat()
    cache = CACHE_DIR / f"{video.stem}_{kind}_{st.st_size}_{int(st.st_mtime)}.npz"
    if cache.exists() and not refresh:
        print(f"  {video.name}: using cached gait ({cache.name})")
        return vg.load_reference(cache)
    print(f"  {video.name}: extracting pose with MediaPipe ({kind} model)...")
    angles, period, speed, src = vg.from_video(video, kind)
    CACHE_DIR.mkdir(exist_ok=True)
    vg.save_reference(cache, angles, period, speed, src)
    return angles, period, speed, src


def combine(gaits):
    """Average several gait cycles (all phase-aligned at right heel strike)."""
    names = list(gaits[0][0])
    angles = {n: np.mean([g[0][n] for g in gaits], 0) for n in names}
    period = float(np.mean([g[1] for g in gaits]))
    speed = float(np.mean([g[2] for g in gaits]))
    src = "videos " + ", ".join(g[3].replace("video ", "") for g in gaits)
    return angles, period, speed, src


def reference_from_videos(videos, kind, refresh, keep_suspect):
    gaits = []
    for v in videos:
        try:
            g = gait_from_video(v, kind, refresh)
        except SystemExit as e:  # from_video raises this for unusable clips
            print(f"  {v.name}: skipped ({e})")
            continue
        warns = vg.check(g[0])
        for w in warns:
            print(f"  {v.name} WARNING: {w}")
        if warns and not keep_suspect:
            print(f"  {v.name}: skipped (does not look like normal walking; "
                  "--keep-suspect to use it anyway)")
            continue
        print(f"  {v.name}: stride period {g[1]:.2f} s, speed ~{g[2]:.2f} m/s")
        gaits.append(g)
    if not gaits:
        raise SystemExit("None of the videos gave a usable gait. Try --heavy, "
                         "a clearer side view, or train_default.py.")
    if len(gaits) > 1:
        print(f"  merging {len(gaits)} videos into one reference gait")
    return combine(gaits)


def main():
    p = td.common_args(__doc__)
    p.add_argument("--video", nargs="+", help="video file(s) to imitate (default: all in videos/)")
    p.add_argument("--merge", action="store_true",
                   help="average all videos into one reference (default: one run per video)")
    p.add_argument("--heavy", action="store_true", help="slower, more accurate pose model")
    p.add_argument("--refresh", action="store_true", help="re-extract, ignoring the cache")
    p.add_argument("--keep-suspect", action="store_true",
                   help="use videos even if their gait fails the sanity check")
    p.set_defaults(minutes=4.0)
    a = p.parse_args()
    if a.watch:
        td.watch(Path(a.watch), a.policy)
        return
    videos = find_videos(a.video)
    kind = "heavy" if a.heavy else "full"
    print("Videos:", ", ".join(v.name for v in videos))

    if a.merge or len(videos) == 1:
        groups = [videos]
    else:
        groups = [[v] for v in videos]
    outs = []
    for k, group in enumerate(groups):
        if len(groups) > 1:
            print(f"\n========== run {k + 1}/{len(groups)}: {group[0].name} ==========")
        tag = "video_" + "+".join(v.stem for v in group)
        try:
            out = td.run(a, tag, lambda g=group: reference_from_videos(g, kind, a.refresh, a.keep_suspect),
                         view=False)
        except SystemExit as e:
            print(f"  run skipped: {e}")
            continue
        outs.append(out)
    if not outs:
        raise SystemExit("No video produced a training run.")
    print("\nFinished runs:")
    for o in outs:
        print("  ", o)
    print("Compare with the default gait:  python compare.py " + " ".join(f'"{o}"' for o in outs))
    if not a.no_view:
        td.watch(outs[-1], "network" if not a.no_network else "controller")


if __name__ == "__main__":
    main()
