"""Precompute frame-aligned RGB motion scores for MGAS (Eqs. 1-2)."""

import argparse
import json
import os
from collections import deque
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np

ANN_FILE = '/mnt/data/UCF101/ucf101_val_split_1_rawframes.txt'
FRAME_ROOT = '/mnt/data/UCF101/rawframes'
OUTPUT_JSON = 'img_diff_ucf101_val_multiscale_rgb.json'
NUM_WORKERS = 32
K_LIST = [1, 8]


def compute_motion(line, frame_root=FRAME_ROOT):
    """Read each frame once and store the difference at the later frame."""
    frame_dir, count, *_ = line.split()
    total_frames = int(count)
    if total_frames <= 0:
        raise ValueError(f'Invalid frame count for {frame_dir}: {count}')

    video_path = os.path.join(frame_root, frame_dir)
    scores = {f'step_{k}': [0] * total_frames for k in K_LIST}
    history = deque(maxlen=max(K_LIST))
    for t in range(total_frames):
        path = os.path.join(video_path, f'img_{t + 1:05d}.jpg')
        frame = cv2.imread(path, cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError(f'Cannot read frame: {path}')

        # Summing all three absolute differences is invariant to BGR order.
        for k in K_LIST:
            if t >= k:
                diff = cv2.absdiff(frame, history[-k])
                scores[f'step_{k}'][t] = int(np.sum(diff, dtype=np.int64))
        history.append(frame)
    return video_path, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ann-file', default=ANN_FILE)
    parser.add_argument('--frame-root', default=FRAME_ROOT)
    parser.add_argument('--output', default=OUTPUT_JSON)
    parser.add_argument('--workers', type=int, default=NUM_WORKERS)
    args = parser.parse_args()

    with open(args.ann_file, encoding='utf-8') as src:
        videos = [line for line in src if line.strip()]
    worker = partial(compute_motion, frame_root=args.frame_root)
    with Pool(args.workers) as pool:
        scores = dict(pool.imap_unordered(worker, videos))

    with open(args.output, 'w', encoding='utf-8') as dest:
        json.dump(scores, dest, separators=(',', ':'))
    print(f'Saved RGB motion scores for {len(scores)} videos to {args.output}')


if __name__ == '__main__':
    main()
