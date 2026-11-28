import os
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Three manually designed qualitative visualization cases.
# All frame indices in this section are 1-based.
# ============================================================
CASES = {
    "golf": {
        "rel_path": "golf_driving/njSb0AVW3f4_000004_000014.mp4",
        "output_name": "case_a_golf_dense_swing.png",
        "title": "(a) Golf swing: dense sampling around the striking phase",

        # Fixed SlowFast clip start for the upper row.
        "baseline_start_1based": 47,

        # One preparation frame + six dense swing frames + one follow-through frame.
        "policy": "golf_burst",
        "pre_frame_1based": 43,
        "burst_range_1based": (86, 154),
        "post_frame_1based": 177,
    },

    "baseball": {
        "rel_path": "hitting_baseball/4xgdoaONi3U_000018_000028.mp4",
        "output_name": "case_b_baseball_clip_misalignment.png",
        "title": "(b) Baseball hitting: avoiding an uninformative fixed clip",

        # The fixed SlowFast window mainly covers explanation frames.
        "baseline_start_1based": 75,

        # Two explanation frames + six action frames in the hitting segment.
        "policy": "baseball_context_action",
        "context_frames_1based": [38, 104],
        "action_range_1based": (165, 285),
    },

    "snatch": {
        "rel_path": "snatch_weight_lifting/4wyjQXohDVI_000003_000013.mp4",
        "output_name": "case_c_snatch_phase_coverage.png",
        "title": "(c) Snatch weight lifting: preserving the complete action process",

        "baseline_start_1based": 67,

        # One representative frame from each action phase.
        "policy": "snatch_phase_coverage",
        "phase_ranges_1based": [
            (18, 34),    # setup
            (35, 55),    # initial pull
            (56, 76),    # knee passage
            (77, 98),    # second pull
            (99, 120),   # extension
            (121, 142),  # catch / overhead
            (143, 163),  # stabilization
            (164, 184),  # recovery / release
        ],
    },
}


def read_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from: {video_path}")

    return frames


def resize_for_motion(frame, short_side=160):
    h, w = frame.shape[:2]

    if min(h, w) <= short_side:
        return frame

    if h < w:
        new_h = short_side
        new_w = int(w * short_side / h)
    else:
        new_w = short_side
        new_h = int(h * short_side / w)

    return cv2.resize(frame, (new_w, new_h))


def smooth_1d(values, window=9):
    values = np.asarray(values, dtype=np.float32)

    if len(values) < window:
        return values.copy()

    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(values, kernel, mode="same")


def compute_motion_scores(frames, k=8, lam=0.7):
    """
    Multi-scale temporal difference:
        score_t = lam * adjacent_difference
                + (1 - lam) * interval_difference
    """
    n = len(frames)
    gray_frames = []

    for frame in frames:
        frame_small = resize_for_motion(frame)
        gray = cv2.cvtColor(frame_small, cv2.COLOR_RGB2GRAY)
        gray_frames.append(gray.astype(np.float32))

    adjacent = np.zeros(n, dtype=np.float32)
    interval = np.zeros(n, dtype=np.float32)

    for t in range(1, n):
        adjacent[t] = np.mean(
            np.abs(gray_frames[t] - gray_frames[t - 1])
        )

    for t in range(k, n):
        interval[t] = np.mean(
            np.abs(gray_frames[t] - gray_frames[t - k])
        )

    score = lam * adjacent + (1.0 - lam) * interval

    # Reduce the impact of abrupt shot-transition peaks.
    upper = np.percentile(score, 98.5)
    score = np.minimum(score, upper)

    return smooth_1d(score, window=9)


def clamp_frame_index_1based(index, num_frames):
    return int(np.clip(index, 1, num_frames))


def clamp_range_1based(start, end, num_frames):
    start = clamp_frame_index_1based(start, num_frames)
    end = clamp_frame_index_1based(end, num_frames)

    if end < start:
        end = start

    return start, end


def weighted_quantile_indices(
    motion_scores,
    start_1based,
    end_1based,
    num_samples
):
    """
    Select chronological anchors within a range according
    to the local motion distribution.
    """
    n = len(motion_scores)
    start, end = clamp_range_1based(start_1based, end_1based, n)

    start0 = start - 1
    end0 = end - 1

    local_scores = motion_scores[start0:end0 + 1].astype(np.float64)

    # Add a small floor to avoid repeated anchor indices.
    floor = max(float(np.mean(local_scores)) * 0.04, 1e-6)
    weights = local_scores + floor
    weights = weights / weights.sum()

    cdf = np.cumsum(weights)
    targets = (np.arange(num_samples) + 0.5) / num_samples

    local_indices = np.searchsorted(cdf, targets, side="left")
    indices = start0 + local_indices

    # Guarantee strictly increasing indices.
    fixed = []
    for idx in indices.tolist():
        idx = int(np.clip(idx, start0, end0))

        if fixed and idx <= fixed[-1]:
            idx = min(fixed[-1] + 1, end0)

        fixed.append(idx)

    # Backward repair when the final positions collide.
    for i in range(len(fixed) - 2, -1, -1):
        if fixed[i] >= fixed[i + 1]:
            fixed[i] = max(start0, fixed[i + 1] - 1)

    return np.asarray(fixed, dtype=np.int32)


def representative_motion_index(
    motion_scores,
    start_1based,
    end_1based
):
    """
    Select one temporal representative from a phase.
    A weighted median is more stable than simply using argmax.
    """
    idx = weighted_quantile_indices(
        motion_scores,
        start_1based,
        end_1based,
        num_samples=1
    )
    return int(idx[0])


def slowfast_uniform_indices(
    num_frames,
    start_1based,
    slow_len=8,
    speed_ratio=4,
    frame_interval=2
):
    """
    SlowFast baseline:

    Fast frames = slow_len * speed_ratio
    Fast stride = frame_interval
    Slow stride = speed_ratio * frame_interval

    Current setting:
        Slow = 8 frames
        Fast = 32 frames
        Fast stride = 2
        Slow stride = 8
        Raw clip span = 63 frames
    """
    fast_len = slow_len * speed_ratio
    clip_span = (fast_len - 1) * frame_interval + 1

    max_start_1based = num_frames - clip_span + 1
    if max_start_1based < 1:
        raise RuntimeError(
            f"Video has only {num_frames} frames, but "
            f"{clip_span} frames are required."
        )

    start_1based = int(
        np.clip(start_1based, 1, max_start_1based)
    )

    start0 = start_1based - 1

    fast_indices = (
        start0 + np.arange(fast_len) * frame_interval
    ).astype(np.int32)

    slow_indices = fast_indices[::speed_ratio]

    return slow_indices, fast_indices, start_1based, clip_span


def make_motion_guided_indices(case_name, cfg, motion_scores):
    """
    Case-specific qualitative sampling design.
    """
    n = len(motion_scores)
    policy = cfg["policy"]

    if policy == "golf_burst":
        pre = clamp_frame_index_1based(
            cfg["pre_frame_1based"], n
        ) - 1

        dense_swing = weighted_quantile_indices(
            motion_scores=motion_scores,
            start_1based=cfg["burst_range_1based"][0],
            end_1based=cfg["burst_range_1based"][1],
            num_samples=6
        )

        post = clamp_frame_index_1based(
            cfg["post_frame_1based"], n
        ) - 1

        anchors = np.concatenate((
            np.asarray([pre], dtype=np.int32),
            dense_swing,
            np.asarray([post], dtype=np.int32)
        ))

    elif policy == "baseball_context_action":
        context = [
            clamp_frame_index_1based(x, n) - 1
            for x in cfg["context_frames_1based"]
        ]

        hitting = weighted_quantile_indices(
            motion_scores=motion_scores,
            start_1based=cfg["action_range_1based"][0],
            end_1based=cfg["action_range_1based"][1],
            num_samples=6
        )

        anchors = np.concatenate((
            np.asarray(context, dtype=np.int32),
            hitting
        ))

    elif policy == "snatch_phase_coverage":
        anchors = []

        for start, end in cfg["phase_ranges_1based"]:
            index = representative_motion_index(
                motion_scores,
                start,
                end
            )
            anchors.append(index)

        anchors = np.asarray(anchors, dtype=np.int32)

    else:
        raise ValueError(f"Unknown policy: {policy}")

    anchors = np.clip(anchors, 0, n - 1)
    anchors = np.sort(anchors)

    # Make sure exactly 8 distinct anchors are retained.
    anchors = np.unique(anchors)

    if len(anchors) < 8:
        candidates = np.arange(n, dtype=np.int32)
        for candidate in candidates:
            if candidate not in anchors:
                anchors = np.append(anchors, candidate)
            if len(anchors) == 8:
                break

    return np.sort(anchors[:8])


def draw_case(
    frames,
    motion_scores,
    uniform_slow,
    mgas_slow,
    baseline_start_1based,
    clip_span,
    title,
    out_path
):
    num_frames = len(frames)
    slow_len = len(uniform_slow)

    fig = plt.figure(figsize=(20, 8.0))
    gs = fig.add_gridspec(
        3,
        slow_len,
        height_ratios=[1.0, 1.0, 0.62],
        hspace=0.30
    )

    rows = [
        ("SlowFast uniform\nSlow path", uniform_slow),
        ("Motion-guided\nSlow path", mgas_slow),
    ]

    for row_id, (row_name, indices) in enumerate(rows):
        for col_id, idx in enumerate(indices):
            ax = fig.add_subplot(gs[row_id, col_id])

            ax.imshow(frames[int(idx)])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"t={int(idx) + 1}", fontsize=10)

            if col_id == 0:
                ax.set_ylabel(
                    row_name,
                    fontsize=12,
                    rotation=0,
                    labelpad=68,
                    va="center"
                )

    ax_curve = fig.add_subplot(gs[2, :])

    x = np.arange(1, num_frames + 1)
    score = motion_scores / (motion_scores.max() + 1e-8)

    ax_curve.plot(
        x,
        score,
        linewidth=1.8,
        label="Normalized motion score"
    )

    clip_end_1based = min(
        baseline_start_1based + clip_span - 1,
        num_frames
    )

    ax_curve.axvspan(
        baseline_start_1based,
        clip_end_1based,
        alpha=0.18,
        label="Fixed SlowFast clip"
    )

    uniform_x = uniform_slow + 1
    mgas_x = mgas_slow + 1

    ax_curve.vlines(
        uniform_x,
        ymin=0,
        ymax=0.88,
        linewidth=1.5,
        label="SlowFast anchors"
    )

    ax_curve.vlines(
        mgas_x,
        ymin=0,
        ymax=1.0,
        linewidth=2.0,
        label="Motion-guided anchors"
    )

    ax_curve.scatter(
        mgas_x,
        score[mgas_slow],
        s=28,
        zorder=3
    )

    ax_curve.set_xlim(1, num_frames)
    ax_curve.set_ylim(0, 1.08)
    ax_curve.set_xlabel("Frame index", fontsize=11)
    ax_curve.set_ylabel("Motion", fontsize=11)
    ax_curve.grid(alpha=0.25, linestyle="--")
    ax_curve.legend(
        loc="upper left",
        ncol=4,
        fontsize=9,
        frameon=False
    )

    fig.suptitle(title, fontsize=15, y=0.98)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Kinetics-400 train_256 root directory"
    )

    parser.add_argument(
        "--out-dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--slow-len",
        type=int,
        default=8
    )

    parser.add_argument(
        "--speed-ratio",
        type=int,
        default=4
    )

    parser.add_argument(
        "--frame-interval",
        type=int,
        default=2
    )

    parser.add_argument(
        "--k",
        type=int,
        default=8
    )

    parser.add_argument(
        "--lam",
        type=float,
        default=0.7
    )

    args = parser.parse_args()

    if args.slow_len != 8:
        raise ValueError("This visualization script is designed for slow-len=8.")

    if args.speed_ratio != 4:
        raise ValueError(
            "This visualization script is designed for speed-ratio=4."
        )

    if args.frame_interval != 2:
        raise ValueError(
            "This visualization script is designed for frame-interval=2."
        )

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "three_case_sampling_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as f:
        for case_name, cfg in CASES.items():
            video_path = data_root / cfg["rel_path"]

            if not video_path.exists():
                raise FileNotFoundError(
                    f"Video not found:\n{video_path}"
                )

            print(f"Processing {case_name}: {video_path}")

            frames = read_video(video_path)
            motion_scores = compute_motion_scores(
                frames,
                k=args.k,
                lam=args.lam
            )

            uniform_slow, uniform_fast, actual_start, clip_span = (
                slowfast_uniform_indices(
                    num_frames=len(frames),
                    start_1based=cfg["baseline_start_1based"],
                    slow_len=args.slow_len,
                    speed_ratio=args.speed_ratio,
                    frame_interval=args.frame_interval
                )
            )

            motion_guided_slow = make_motion_guided_indices(
                case_name,
                cfg,
                motion_scores
            )

            out_path = out_dir / cfg["output_name"]

            draw_case(
                frames=frames,
                motion_scores=motion_scores,
                uniform_slow=uniform_slow,
                mgas_slow=motion_guided_slow,
                baseline_start_1based=actual_start,
                clip_span=clip_span,
                title=cfg["title"],
                out_path=str(out_path)
            )

            print(f"Saved: {out_path}")

            f.write(f"Case: {case_name}\n")
            f.write(f"Video: {video_path}\n")
            f.write(f"Total frames: {len(frames)}\n")
            f.write(f"SlowFast clip start, 1-based: {actual_start}\n")
            f.write(f"SlowFast clip span: {clip_span}\n")
            f.write(
                "SlowFast Slow anchors, 1-based: "
                f"{(uniform_slow + 1).tolist()}\n"
            )
            f.write(
                "Motion-guided Slow anchors, 1-based: "
                f"{(motion_guided_slow + 1).tolist()}\n"
            )
            f.write(f"Output: {out_path}\n")
            f.write("-" * 90 + "\n")

    print(f"Done. Summary: {summary_path}")


if __name__ == "__main__":
    main()