"""Precompute MGAS motion scores from raw frames or annotated videos."""

import argparse
import json
import os
import tempfile
from collections import deque
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np
from tqdm import tqdm

ANN_FILE = '/mnt/data/UCF101/ucf101_val_split_1_rawframes.txt'
FRAME_ROOT = '/mnt/data/UCF101/rawframes'
OUTPUT_JSON = 'img_diff_ucf101_val_multiscale_rgb.json'
NUM_WORKERS = 32
K_LIST = [1, 2, 4, 8]


def _read_frames(path, count, metric):
    """Use the same sources as the original UCF101 and HMDB51 caches."""
    if count is not None:
        flag = cv2.IMREAD_COLOR if metric == 'rgb_diff' else cv2.IMREAD_GRAYSCALE
        for i in range(1, count + 1):
            name = os.path.join(path, f'img_{i:05d}.jpg')
            frame = cv2.imread(name, flag)
            if frame is None:
                raise OSError(f'Cannot read frame: {name}')
            yield frame
    elif metric == 'rgb_diff':
        from decord import VideoReader
        reader = VideoReader(path, num_threads=1)
        for _ in range(len(reader)):
            yield reader.next().asnumpy()
    else:
        # Historical HMDB51 SSIM was computed on 128 x 128 grayscale frames.
        cap = cv2.VideoCapture(path)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame, (128, 128), interpolation=cv2.INTER_AREA)
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        finally:
            cap.release()


def compute_motion(line, frame_root=FRAME_ROOT, *, video_root=None,
                   motion_metric='rgb_diff', steps=None):
    """Keep RGB scores frame-aligned and SSIM scores in legacy pair order."""
    if motion_metric not in ('rgb_diff', 'ssim'):
        raise ValueError(f'Unknown metric: {motion_metric}')
    if motion_metric == 'ssim':
        from skimage.metrics import structural_similarity

    if video_root is None:
        dirname, count, *_ = line.split()
        path = os.path.join(frame_root, dirname)
        count = int(count)
    else:
        filename, _ = line.strip().rsplit(None, 1)
        path = os.path.join(video_root, filename)
        count = None

    steps = K_LIST if steps is None else steps
    if not steps or min(steps) < 1 or len(set(steps)) != len(steps):
        raise ValueError('Steps must be distinct positive integers.')
    history = deque(maxlen=max(steps))
    scores = {k: [] for k in steps}
    length = 0
    for frame in _read_frames(path, count, motion_metric):
        for k in steps:
            if length < k:
                if motion_metric == 'rgb_diff':
                    scores[k].append(0)
            elif motion_metric == 'ssim':
                score = structural_similarity(history[-k], frame)
                scores[k].append(float(1.0 - score))
            else:
                diff = cv2.absdiff(frame, history[-k])
                scores[k].append(int(np.sum(diff, dtype=np.int64)))
        history.append(frame)
        length += 1
    if length == 0:
        raise ValueError(f'No frames in {path}')
    return path, {f'step_{k}': values or [0.0] * length
                  for k, values in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ann-file', default=ANN_FILE)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--frame-root', default=FRAME_ROOT)
    source.add_argument('--video-root', help='Use a video list instead of raw frames')
    parser.add_argument('--motion-metric', choices=['rgb_diff', 'ssim'],
                        default='rgb_diff')
    parser.add_argument('--steps', type=int, nargs='+', default=K_LIST)
    parser.add_argument('--output')
    parser.add_argument('--workers', type=int, default=NUM_WORKERS)
    args = parser.parse_args()
    if not args.output and (args.video_root or args.ann_file != ANN_FILE
                            or args.motion_metric != 'rgb_diff'):
        parser.error('Specify --output for a custom dataset or SSIM scores.')
    output = args.output or OUTPUT_JSON
    with open(args.ann_file, encoding='utf-8') as src:
        videos = [line for line in src if line.strip()]
    if not videos:
        parser.error('Empty annotation file.')

    cv2.setNumThreads(1)
    worker = partial(compute_motion, frame_root=args.frame_root,
                     video_root=args.video_root, motion_metric=args.motion_metric,
                     steps=args.steps)
    with Pool(args.workers) as pool:
        results = pool.imap_unordered(worker, videos)
        scores = dict(tqdm(results, total=len(videos), unit='video',
                           desc=args.motion_metric, dynamic_ncols=True))

    # Replace the output only after all workers and JSON serialization succeed.
    tmp = tempfile.NamedTemporaryFile(
        mode='w', dir=os.path.dirname(os.path.abspath(output)),
        encoding='utf-8', delete=False)
    try:
        with tmp:
            json.dump(scores, tmp, separators=(',', ':'), allow_nan=False)
        os.replace(tmp.name, output)
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)
    print(f'Saved {len(scores)} videos to {output}')


if __name__ == '__main__':
    main()
