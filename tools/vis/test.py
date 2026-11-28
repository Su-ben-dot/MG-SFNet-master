import os
import random
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv", ".webm"}


def find_videos_in_class(data_root, class_name):
    class_dir = Path(data_root) / class_name

    if not class_dir.exists():
        raise RuntimeError(f"Class folder not found: {class_dir}")

    videos = []
    for p in class_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            videos.append(str(p))

    videos = sorted(videos)

    if len(videos) == 0:
        raise RuntimeError(f"No videos found in: {class_dir}")

    return videos


def get_video_frame_count(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0

    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise RuntimeError(f"No frames decoded from: {video_path}")

    return frames


def get_frames_by_indices(frames, inds):
    return [frames[int(i)] for i in inds]


def slowfast_uniform_slow_indices(
    num_frames,
    slow_len=8,
    speed_ratio=8,
    frame_interval=2,
    rng=None
):
    """
    SlowFast uniform sampling:

    Fast path:
        slow_len * speed_ratio frames

    Slow path:
        sample one frame every speed_ratio frames from Fast path

    Example:
        slow_len = 8
        speed_ratio = 8
        frame_interval = 2

        Fast path: 64 frames, interval = 2
        Slow path: 8 frames, equivalent interval = 16
    """
    if rng is None:
        rng = random.Random()

    fast_len = slow_len * speed_ratio
    clip_span = (fast_len - 1) * frame_interval + 1

    if num_frames < clip_span:
        raise ValueError(
            f"Video too short: num_frames={num_frames}, required={clip_span}"
        )

    start = rng.randint(0, num_frames - clip_span)

    fast_inds = start + np.arange(fast_len) * frame_interval
    slow_inds = fast_inds[::speed_ratio]

    return slow_inds.astype(np.int32), fast_inds.astype(np.int32), start, clip_span


def compute_motion_scores(frames, k=8, lam=0.7, resize_short=160):
    """
    Multi-scale RGB frame difference:
        score = lam * adjacent difference + (1 - lam) * interval difference
    """
    n = len(frames)

    gray = []
    for f in frames:
        h, w = f.shape[:2]

        if min(h, w) > resize_short:
            if h < w:
                new_h = resize_short
                new_w = int(w * resize_short / h)
            else:
                new_w = resize_short
                new_h = int(h * resize_short / w)

            f = cv2.resize(f, (new_w, new_h))

        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray.append(g)

    s1 = np.zeros(n, dtype=np.float32)
    s2 = np.zeros(n, dtype=np.float32)

    for t in range(1, n):
        s1[t] = np.mean(np.abs(gray[t] - gray[t - 1]))

    for t in range(k, n):
        s2[t] = np.mean(np.abs(gray[t] - gray[t - k]))

    scores = lam * s1 + (1.0 - lam) * s2
    return scores


def normalize_motion(scores, mu=0.5):
    scores = np.asarray(scores, dtype=np.float32)
    scores = np.maximum(scores, 0)

    if scores.sum() <= 1e-8:
        return np.ones_like(scores) / len(scores)

    prob = scores / scores.sum()
    prob = np.power(prob, mu)
    prob = prob / prob.sum()

    return prob


def mgas_slow_indices(frames, slow_len=8, k=8, lam=0.7, mu=0.5):
    """
    Motion-guided slow path sampling.
    """
    scores = compute_motion_scores(frames, k=k, lam=lam)
    prob = normalize_motion(scores, mu=mu)

    cdf = np.cumsum(prob)
    cdf[-1] = 1.0

    targets = (np.arange(slow_len) + 0.5) / slow_len
    inds = np.searchsorted(cdf, targets, side="left")
    inds = np.clip(inds, 0, len(frames) - 1)

    return np.sort(inds.astype(np.int32))


def draw_two_rows(frames, uniform_slow, mgas_slow, out_path, title):
    slow_len = len(uniform_slow)

    fig_w = max(16, slow_len * 2.2)
    fig = plt.figure(figsize=(fig_w, 5.0))
    gs = fig.add_gridspec(2, slow_len, height_ratios=[1, 1])

    rows = [
        ("SlowFast uniform\nSlow path", uniform_slow),
        ("Motion-guided\nSlow path", mgas_slow),
    ]

    for r, (row_name, inds) in enumerate(rows):
        sampled_frames = get_frames_by_indices(frames, inds)

        for c, (idx, img) in enumerate(zip(inds, sampled_frames)):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"t={int(idx) + 1}", fontsize=10)

            if c == 0:
                ax.set_ylabel(
                    row_name,
                    fontsize=11,
                    rotation=0,
                    labelpad=58,
                    va="center"
                )

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def safe_name(video_path, index):
    p = Path(video_path)
    cls = p.parent.name
    stem = p.stem
    return f"{index:02d}__{cls}__{stem}.png"


def process_one_video(video_path, out_dir, index, args, rng):
    frames = read_video(video_path)
    num_frames = len(frames)

    uniform_slow, uniform_fast, start, clip_span = slowfast_uniform_slow_indices(
        num_frames=num_frames,
        slow_len=args.slow_len,
        speed_ratio=args.speed_ratio,
        frame_interval=args.frame_interval,
        rng=rng
    )

    mgas_slow = mgas_slow_indices(
        frames=frames,
        slow_len=args.slow_len,
        k=args.k,
        lam=args.lam,
        mu=args.mu
    )

    out_path = os.path.join(out_dir, safe_name(video_path, index))
    title = f"{Path(video_path).parent.name}/{Path(video_path).name}"

    draw_two_rows(
        frames=frames,
        uniform_slow=uniform_slow,
        mgas_slow=mgas_slow,
        out_path=out_path,
        title=title
    )

    return {
        "video_path": video_path,
        "total_frames": num_frames,
        "clip_start_1based": start + 1,
        "clip_span": clip_span,
        "uniform_slow_1based": (uniform_slow + 1).tolist(),
        "mgas_slow_1based": (mgas_slow + 1).tolist(),
        "saved_to": out_path
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--class-name", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument("--num-videos", type=int, default=10)

    parser.add_argument("--slow-len", type=int, default=8)
    parser.add_argument("--speed-ratio", type=int, default=8)
    parser.add_argument("--frame-interval", type=int, default=2)

    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--lam", type=float, default=0.7)
    parser.add_argument("--mu", type=float, default=0.5)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    rng = random.Random(args.seed)

    fast_len = args.slow_len * args.speed_ratio
    required_clip_span = (fast_len - 1) * args.frame_interval + 1

    videos = find_videos_in_class(args.data_root, args.class_name)
    rng.shuffle(videos)

    selected = []
    for video_path in videos:
        n = get_video_frame_count(video_path)
        if n >= required_clip_span:
            selected.append(video_path)

        if len(selected) >= args.num_videos:
            break

    if len(selected) < args.num_videos:
        raise RuntimeError(
            f"Only found {len(selected)} valid videos in class '{args.class_name}'. "
            f"Need {args.num_videos}. Required frame length is {required_clip_span}."
        )

    summary_path = os.path.join(args.out_dir, "sampling_summary.txt")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Data root: {args.data_root}\n")
        f.write(f"Class name: {args.class_name}\n")
        f.write(f"Required clip span: {required_clip_span}\n")
        f.write("=" * 80 + "\n")

        for i, video_path in enumerate(selected, 1):
            result = process_one_video(
                video_path=video_path,
                out_dir=args.out_dir,
                index=i,
                args=args,
                rng=rng
            )

            print(f"[{i}/{args.num_videos}] {result['saved_to']}")

            f.write(f"Index: {i}\n")
            f.write(f"Video: {result['video_path']}\n")
            f.write(f"Total frames: {result['total_frames']}\n")
            f.write(f"Clip start, 1-based: {result['clip_start_1based']}\n")
            f.write(f"Clip span: {result['clip_span']}\n")
            f.write(f"Uniform Slow path frames, 1-based: {result['uniform_slow_1based']}\n")
            f.write(f"MGAS Slow path frames, 1-based: {result['mgas_slow_1based']}\n")
            f.write(f"Saved image: {result['saved_to']}\n")
            f.write("-" * 80 + "\n")

    print(f"Done. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()