#!/usr/bin/env python3
"""Visualize Slow-path frame selection: fixed-stride SlowFast vs. MGAS.

The output is one paper-ready figure with two rows and four frames per row:
  (a) SlowFast uniform sampling -- Slow pathway only
  (b) Motion-guided sampling (MGAS) -- Slow pathway only

Frame labels use zero-based raw-video indices, consistent with OpenCV/MMAction2
when ``start_index=0``.

Examples
--------
# Visualize one specified video (recommended for a paper figure)
python visualize_slow_path_sampling.py \
  --video /mnt/data/UCF101/videos/ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi \
  --output /mnt/data/slow_path_sampling.png

# Randomly choose one video under a dataset root
python visualize_slow_path_sampling.py \
  --video-root /mnt/data/UCF101/videos \
  --seed 42 \
  --output /mnt/data/slow_path_sampling.png

# Mimic training-time random temporal sampling instead of deterministic test-time sampling
python visualize_slow_path_sampling.py \
  --video /path/to/video.mp4 \
  --baseline-mode random --mgas-mode random --seed 42 \
  --output /mnt/data/slow_path_sampling_random.png
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a Slow-path-only SlowFast vs. MGAS sampling figure."
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=str, help="Path to one video.")
    source.add_argument(
        "--video-root",
        type=str,
        help="Choose one random video recursively under this directory.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="slow_path_sampling.png",
        help="Output PNG path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-frame-side",
        type=int,
        default=360,
        help="Maximum display-frame side length in pixels. Default: 360.",
    )

    # Fixed-stride SlowFast configuration.
    # These defaults match: SampleFrames(clip_len=32, frame_interval=2)
    # plus ResNet3dSlowFast(resample_rate=8, speed_ratio=8).
    parser.add_argument("--fast-clip-len", type=int, default=32)
    parser.add_argument("--frame-interval", type=int, default=2)
    parser.add_argument("--resample-rate", type=int, default=8)
    parser.add_argument(
        "--baseline-mode",
        choices=["center", "random"],
        default="center",
        help="center: one-clip validation sampling; random: training-time sampling.",
    )

    # MGAS configuration.  T=4 and alpha=8 implies 4 Slow anchors / 32 Fast frames.
    # Fast settings are only used to reproduce your anchor-boundary constraints;
    # the Fast frames themselves are NOT displayed in this script.
    parser.add_argument("--slow-anchors", type=int, default=4)
    parser.add_argument("--fast-frames-per-anchor", type=int, default=8)
    parser.add_argument("--fast-local-step", type=int, default=1)
    parser.add_argument("--mgas-u", type=float, default=0.5)
    parser.add_argument("--global-weight", type=float, default=0.5)
    parser.add_argument("--global-diff-step", type=int, default=8)
    parser.add_argument(
        "--mgas-mode",
        choices=["center", "random"],
        default="center",
        help="center: CDF-bin centers for testing; random: one random point per CDF bin for training.",
    )

    return parser.parse_args()


def choose_video(args: argparse.Namespace) -> Path:
    if args.video:
        video_path = Path(args.video)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        return video_path

    root = Path(args.video_root)
    if not root.is_dir():
        raise NotADirectoryError(f"Video root not found: {root}")

    candidates = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not candidates:
        raise FileNotFoundError(f"No supported video files under: {root}")

    return random.Random(args.seed).choice(candidates)


def read_video(
    video_path: Path,
    max_frame_side: int,
) -> Tuple[List[np.ndarray], np.ndarray, float]:
    """Decode once and make display frames plus low-resolution motion frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    display_frames: List[np.ndarray] = []
    motion_frames: List[np.ndarray] = []

    while True:
        success, bgr = cap.read()
        if not success:
            break

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]

        scale = min(1.0, float(max_frame_side) / max(height, width))
        if scale < 1.0:
            display = cv2.resize(
                rgb,
                (int(round(width * scale)), int(round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            display = rgb
        display_frames.append(display)

        # The paper uses lightweight RGB differences.  Resize only to make
        # visualization preprocessing fast; all temporal scores remain intact.
        motion = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)
        motion_frames.append(motion.astype(np.float32))

    cap.release()

    if not display_frames:
        raise RuntimeError(f"No decodable frames in: {video_path}")

    return display_frames, np.stack(motion_frames, axis=0), fps


def compute_motion_priors(
    motion_frames: np.ndarray,
    global_diff_step: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build local_motion and global_motion from RGB frame differences.

    local_motion[t]  = mean(|I_t - I_(t-1)|)
    global_motion[t] = mean(|I_t - I_(t-k)|), k=global_diff_step

    This matches the temporal behavior in the supplied MGAS code.  Using a
    mean rather than sum only changes a common spatial scaling factor.
    """
    total_frames = len(motion_frames)
    local_motion = np.zeros(total_frames, dtype=np.float32)
    global_motion = np.zeros(total_frames, dtype=np.float32)

    if total_frames > 1:
        local_motion[1:] = np.mean(
            np.abs(motion_frames[1:] - motion_frames[:-1]),
            axis=(1, 2, 3),
        )

    if global_diff_step > 0 and total_frames > global_diff_step:
        global_motion[global_diff_step:] = np.mean(
            np.abs(motion_frames[global_diff_step:] - motion_frames[:-global_diff_step]),
            axis=(1, 2, 3),
        )

    return local_motion, global_motion


def fixed_slowfast_slow_indices(
    total_frames: int,
    fast_clip_len: int,
    frame_interval: int,
    resample_rate: int,
    mode: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int]:
    """Reproduce the original fixed-stride Slow-path indices.

    With your standard configuration:
        SampleFrames(clip_len=32, frame_interval=2)
        ResNet3dSlowFast(resample_rate=8)

    Fast indices: start + [0, 2, ..., 62]
    Slow indices: start + [0, 16, 32, 48]
    """
    if total_frames <= 0:
        raise ValueError("total_frames must be positive.")
    if fast_clip_len <= 0 or frame_interval <= 0 or resample_rate <= 0:
        raise ValueError("fast_clip_len, frame_interval, and resample_rate must be positive.")
    if fast_clip_len % resample_rate != 0:
        raise ValueError(
            "fast_clip_len must be divisible by resample_rate so the Slow-path frame count is fixed. "
            f"Got {fast_clip_len} and {resample_rate}."
        )

    # Same definition as SampleFrames._get_ori_clip_len().
    if mode == "center":
        ori_clip_len = (fast_clip_len - 1) * frame_interval + 1
        start = max(total_frames - ori_clip_len, 0) // 2
    else:
        ori_clip_len = fast_clip_len * frame_interval
        max_start = max(total_frames - ori_clip_len, 0)
        start = int(rng.integers(max_start + 1)) if max_start > 0 else 0

    fast_indices = start + np.arange(fast_clip_len, dtype=np.int32) * frame_interval
    # Matches the default `out_of_bound_opt='loop'` from your SampleFrames code.
    fast_indices = np.mod(fast_indices, total_frames).astype(np.int32)
    slow_indices = fast_indices[::resample_rate]

    return slow_indices, start


def get_fast_offsets(fast_frames_per_anchor: int, fast_local_step: int) -> np.ndarray:
    """Exact logic of your SampleFrames._get_fast_offsets()."""
    if fast_frames_per_anchor <= 0 or fast_local_step <= 0:
        raise ValueError("fast_frames_per_anchor and fast_local_step must be positive.")

    if fast_frames_per_anchor % 2 == 1:
        return (
            np.arange(
                -fast_frames_per_anchor // 2,
                fast_frames_per_anchor // 2 + 1,
                dtype=np.int32,
            )
            * fast_local_step
        )

    return (
        np.arange(
            -fast_frames_per_anchor // 2,
            fast_frames_per_anchor // 2,
            dtype=np.int32,
        )
        * fast_local_step
    )


def normalize_to_prob_and_cdf(motion: np.ndarray, mgas_u: float) -> np.ndarray:
    """Exact core logic of your _normalize_to_prob_and_cdf()."""
    motion = np.maximum(np.asarray(motion, dtype=np.float32), 0.0)
    if motion.sum() <= 1e-6:
        motion = np.ones_like(motion, dtype=np.float32)

    motion = np.power(motion + 1e-6, mgas_u)
    prob = motion / (motion.sum() + 1e-6)
    cdf = np.cumsum(prob)
    cdf[-1] = 1.0
    return cdf


def enforce_mgas_anchor_constraints(
    slow_indices: np.ndarray,
    total_frames: int,
    fast_offsets: np.ndarray,
) -> np.ndarray:
    """Faithful implementation of _enforce_mgas_anchor_constraints()."""
    slow_indices = np.asarray(slow_indices, dtype=np.int32).copy()
    if len(slow_indices) == 0:
        return slow_indices

    min_offset = int(fast_offsets.min())
    max_offset = int(fast_offsets.max())
    min_first_anchor = max(4, -min_offset)
    min_anchor_gap = (max_offset - min_offset) + 1
    max_anchor = max(0, total_frames - 1 - max_offset)

    # For exceptionally short videos, no non-overlap solution exists.
    if max_anchor < min_first_anchor:
        return np.clip(slow_indices, 0, total_frames - 1).astype(np.int32)

    slow_indices[0] = max(min_first_anchor, min(slow_indices[0], max_anchor))
    for index in range(1, len(slow_indices)):
        lower_bound = slow_indices[index - 1] + min_anchor_gap
        slow_indices[index] = max(lower_bound, min(slow_indices[index], max_anchor))

    for index in range(len(slow_indices) - 2, -1, -1):
        upper_bound = slow_indices[index + 1] - min_anchor_gap
        slow_indices[index] = min(slow_indices[index], upper_bound)

    slow_indices[0] = max(slow_indices[0], min_first_anchor)
    slow_indices = np.clip(slow_indices, min_first_anchor, max_anchor)
    return np.maximum.accumulate(slow_indices).astype(np.int32)


def mgas_slow_indices(
    total_frames: int,
    local_motion: np.ndarray,
    global_motion: np.ndarray,
    slow_anchors: int,
    fast_frames_per_anchor: int,
    fast_local_step: int,
    mgas_u: float,
    global_weight: float,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Reproduce the Slow-anchor part of your MGAS transform.

    The Fast groups are intentionally not returned or visualized.  Their
    parameters are retained solely because your actual implementation uses
    local Fast-window constraints when correcting Slow anchors.
    """
    if slow_anchors <= 0:
        raise ValueError("slow_anchors must be positive.")

    slow_motion = np.maximum(local_motion, 0.0) + global_weight * np.maximum(global_motion, 0.0)
    cdf = normalize_to_prob_and_cdf(slow_motion, mgas_u)

    if mode == "center":
        u = (np.arange(slow_anchors, dtype=np.float32) + 0.5) / float(slow_anchors)
    else:
        u = (np.arange(slow_anchors, dtype=np.float32) + rng.random(slow_anchors)) / float(slow_anchors)

    slow_indices = np.searchsorted(cdf, u, side="left").astype(np.int32)
    slow_indices = np.maximum.accumulate(slow_indices)

    fast_offsets = get_fast_offsets(fast_frames_per_anchor, fast_local_step)
    slow_indices = enforce_mgas_anchor_constraints(slow_indices, total_frames, fast_offsets)
    return slow_indices


def draw_row(
    label_axis: plt.Axes,
    frame_axes: Sequence[plt.Axes],
    display_frames: Sequence[np.ndarray],
    indices: Sequence[int],
    row_label: str,
) -> None:
    label_axis.axis("off")
    label_axis.text(
        0.53,
        0.5,
        row_label,
        ha="center",
        va="center",
        fontsize=17,
        linespacing=1.15,
    )

    for axis, frame_index in zip(frame_axes, indices):
        axis.imshow(display_frames[int(frame_index)])
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.0)
        axis.text(
            0.5,
            -0.10,
            f"t={int(frame_index)}",
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=16,
        )


def create_figure(
    video_path: Path,
    display_frames: Sequence[np.ndarray],
    fixed_indices: np.ndarray,
    mgas_indices: np.ndarray,
) -> plt.Figure:
    if len(fixed_indices) != 4 or len(mgas_indices) != 4:
        raise ValueError(
            "This paper layout is designed for exactly four Slow-path frames. "
            f"Got SlowFast={len(fixed_indices)}, MGAS={len(mgas_indices)}."
        )

    # Use explicit margins rather than constrained_layout so the video title
    # never overlaps the first row of frames.
    figure = plt.figure(figsize=(18.6, 8.2))
    grid = figure.add_gridspec(
        nrows=2,
        ncols=5,
        width_ratios=[0.42, 1.0, 1.0, 1.0, 1.0],
        wspace=0.05,
        hspace=0.20,
    )
    figure.subplots_adjust(left=0.03, right=0.99, bottom=0.08, top=0.88)

    label_top = figure.add_subplot(grid[0, 0])
    label_bottom = figure.add_subplot(grid[1, 0])
    top_axes = [figure.add_subplot(grid[0, column]) for column in range(1, 5)]
    bottom_axes = [figure.add_subplot(grid[1, column]) for column in range(1, 5)]

    draw_row(
        label_top,
        top_axes,
        display_frames,
        fixed_indices,
        "SlowFast uniform\nSlow path",
    )
    draw_row(
        label_bottom,
        bottom_axes,
        display_frames,
        mgas_indices,
        "Motion-guided\nSlow path",
    )

    title = f"{video_path.parent.name}/{video_path.name}"
    figure.suptitle(title, fontsize=20, y=0.965)
    return figure


def main() -> None:
    args = parse_args()
    video_path = choose_video(args)
    rng = np.random.default_rng(args.seed)

    display_frames, motion_frames, fps = read_video(video_path, args.max_frame_side)
    total_frames = len(display_frames)

    fixed_indices, fixed_start = fixed_slowfast_slow_indices(
        total_frames=total_frames,
        fast_clip_len=args.fast_clip_len,
        frame_interval=args.frame_interval,
        resample_rate=args.resample_rate,
        mode=args.baseline_mode,
        rng=rng,
    )

    local_motion, global_motion = compute_motion_priors(
        motion_frames=motion_frames,
        global_diff_step=args.global_diff_step,
    )
    mgas_indices = mgas_slow_indices(
        total_frames=total_frames,
        local_motion=local_motion,
        global_motion=global_motion,
        slow_anchors=args.slow_anchors,
        fast_frames_per_anchor=args.fast_frames_per_anchor,
        fast_local_step=args.fast_local_step,
        mgas_u=args.mgas_u,
        global_weight=args.global_weight,
        mode=args.mgas_mode,
        rng=rng,
    )

    if len(fixed_indices) != args.slow_anchors:
        raise ValueError(
            "The baseline Slow-path count does not equal --slow-anchors. "
            f"Got {len(fixed_indices)} vs. {args.slow_anchors}. "
            "For the paper's 4-vs-4 layout, use fast_clip_len=32, resample_rate=8, slow_anchors=4."
        )

    figure = create_figure(
        video_path=video_path,
        display_frames=display_frames,
        fixed_indices=fixed_indices,
        mgas_indices=mgas_indices,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    print("=" * 92)
    print(f"Video                 : {video_path}")
    print(f"Total frames / FPS    : {total_frames} / {fps:.3f}")
    print(f"SlowFast clip start   : {fixed_start}")
    print(f"SlowFast Slow indices : {fixed_indices.tolist()}")
    print(f"MGAS Slow indices     : {mgas_indices.tolist()}")
    print(f"Saved figure          : {output_path.resolve()}")
    print("=" * 92)


if __name__ == "__main__":
    main()
