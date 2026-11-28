#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference efficiency benchmark: SlowFast (vanilla) vs MG-SFNet.

Measures, on the SAME hardware / same test videos / batch_size=1:
  1. Motion-statistics I/O   : one-time JSON parse cost of the precomputed
                               motion file + per-video lookup/align overhead
                               (the JSON is loaded ONCE into RAM by
                               LoadMotionScore.__init__ and cached).
  2. Sampling time (ms/video): frame-index generation, uniform vs MGAS
                               (MGAS includes the motion-distribution
                               processing: pyramid fusion, CDF, anchors).
  3. End-to-end latency (ms/video): video file read -> sampling -> decode ->
                               preprocess -> GPU forward -> prediction,
                               timed with CUDA synchronization.

Also reports: motion JSON total size / per-video storage, and the offline
precompute cost of the motion statistics (measured on a subset, per-video).

No training is run and no existing result file is modified. Raw timings are
written to CSV; a summary table is printed and saved.

Example (vanilla SlowFast vs MG-SFNet, GPU 1)::

    CUDA_VISIBLE_DEVICES=1 python tools/analysis_tools/efficiency_benchmark.py \
        --num-videos 100 --rounds 3 --warmup 5 \
        --out-dir outputs/efficiency
"""
import argparse
import copy
import csv
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.dist import is_main_process
from mmengine.registry import DATASETS
from mmengine.runner import load_checkpoint

from mmaction.registry import MODELS
from mmaction.datasets.transforms import LoadMotionScore, SampleFrames
from mmaction.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(
        description='Inference efficiency benchmark (SlowFast vs MG-SFNet)')
    parser.add_argument(
        '--mg-cfg',
        default='configs/recognition/slowfast/'
        'ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb.py',
        help='config of MG-SFNet (MGAS sampling + MGA attention)')
    parser.add_argument(
        '--mg-ckpt',
        default='work_dirs/ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb/'
        'best_acc_top1_epoch_18.pth',
        help='checkpoint of MG-SFNet')
    parser.add_argument(
        '--sf-ckpt',
        default='work_dirs/Abl_ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb/'
        'best_acc_top1_epoch_18.pth',
        help='checkpoint of vanilla SlowFast (trained WITHOUT the MGA '
        'attention, i.e. mga_tmc_stages=[0,0,0,0]). Latency does not depend '
        'on weight values; this only makes the load clean.')
    parser.add_argument(
        '--motion-json',
        default=os.path.join(PROJECT_ROOT, 'img_diff_ucf101_val_multiscale.json'),
        help='precomputed motion statistics JSON used at test time')
    parser.add_argument(
        '--num-videos', type=int, default=100,
        help='number of test videos measured per round')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--precompute-videos', type=int, default=20,
        help='videos used to measure the offline motion-statistics '
        'precompute cost (0 to skip)')
    parser.add_argument(
        '--out-dir', default='outputs/efficiency',
        help='directory for raw CSV files and the summary')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# pipeline builders
# ---------------------------------------------------------------------------
def build_vanilla_pipeline():
    """Official SlowFast test protocol: uniform sampling of 32 frames
    (clip_len=32, frame_interval=2 -> the Fast path consumes all 32 frames
    and the Slow path resamples every 8th, i.e. the SAME amount of decoded
    frames as MG-SFNet's 4 anchors x 8 fast frames = 32). No motion stats.
    """
    file_client_args = dict(io_backend='disk')
    return [
        dict(type='DecordInit', **file_client_args),
        dict(
            type='SampleFrames',
            clip_len=32,
            frame_interval=2,
            num_clips=1,
            test_mode=True),
        dict(type='DecordDecode'),
        dict(type='Resize', scale=(-1, 256)),
        dict(type='CenterCrop', crop_size=224),
        dict(type='FormatShape', input_format='NCTHW'),
        dict(type='PackActionInputs'),
    ]


# ---------------------------------------------------------------------------
# 1. motion-statistics I/O
# ---------------------------------------------------------------------------
def bench_motion_io(args, video_names, total_frames_list, rounds, out_dir):
    """One-time JSON parse + per-video lookup/align overhead."""
    print('\n[1] Motion-statistics I/O ...')
    # one-time parse (the only disk I/O; repeated 3x for a stable number)
    load_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        with open(args.motion_json, 'r', encoding='utf-8') as f:
            db = json.load(f)
        load_times.append(time.perf_counter() - t0)
    loader = LoadMotionScore(motion_path=args.motion_json,
                             global_step_key='step_8')
    print(f'  JSON parse (one-time, {os.path.getsize(args.motion_json)/1e6:.1f} '
          f'MB): mean {np.mean(load_times)*1000:.1f} ms  '
          f'(runs: {[f"{t*1000:.1f}" for t in load_times]})')

    rows = []
    with open(os.path.join(out_dir, 'motion_io_per_video.csv'), 'w',
              newline='') as fcsv:
        w = csv.writer(fcsv)
        w.writerow(['video', 'round', 'lookup_align_ms'])
        for r in range(rounds):
            for name, tf in zip(video_names, total_frames_list):
                results = dict(filename=name, total_frames=tf, start_index=1)
                t0 = time.perf_counter()
                loader.transform(results)
                dt = (time.perf_counter() - t0) * 1000
                rows.append(dt)
                w.writerow([os.path.basename(name), r, f'{dt:.4f}'])
    return dict(
        json_parse_ms=float(np.mean(load_times)) * 1000,
        json_parse_runs_ms=[t * 1000 for t in load_times],
        per_video_ms=float(np.mean(rows)),
        per_video_std_ms=float(np.std(rows)),
    )


# ---------------------------------------------------------------------------
# 2. sampling time
# ---------------------------------------------------------------------------
def bench_sampling(args, video_names, motions, rounds, out_dir):
    """Uniform vs MGAS frame-index generation, ms/video.

    `motions` holds the per-video (local, global) motion arrays so that the
    MGAS timing contains ONLY the sampling logic (distribution fusion, CDF,
    anchor sampling, constraint enforcement) -- the motion lookup is
    measured separately in [1].
    """
    print('\n[2] Sampling time ...')
    uniform_tf = SampleFrames(
        clip_len=32, frame_interval=2, num_clips=1, test_mode=True)
    mgas_tf = SampleFrames(
        clip_len=4, num_clips=1, test_mode=True,
        sampling_strategy='mgas', mgas_u=0.5, global_weight=0.7,
        fast_frames_per_anchor=8, fast_local_step=2)

    out = {}
    for method, tf in [('uniform', uniform_tf), ('mgas', mgas_tf)]:
        rows = []
        with open(os.path.join(out_dir, f'sampling_{method}_per_video.csv'),
                  'w', newline='') as fcsv:
            w = csv.writer(fcsv)
            w.writerow(['video', 'round', 'sample_ms'])
            for r in range(rounds):
                for name, (local, glob) in zip(video_names, motions):
                    results = dict(
                        filename=name, total_frames=len(local),
                        start_index=1, local_motion=local,
                        global_motion=glob)
                    t0 = time.perf_counter()
                    tf.transform(results)
                    dt = (time.perf_counter() - t0) * 1000
                    rows.append(dt)
                    w.writerow([os.path.basename(name), r, f'{dt:.4f}'])
        out[method] = dict(mean_ms=float(np.mean(rows)),
                           std_ms=float(np.std(rows)))
        print(f'  {method:>8}: {np.mean(rows):.3f} +- {np.std(rows):.3f} ms/video')
    return out


# ---------------------------------------------------------------------------
# 3. end-to-end latency
# ---------------------------------------------------------------------------
def bench_e2e(args, cfg, ckpt, modify_model, modify_pipeline, tag,
              num_videos, rounds, warmup, device, out_dir, video_names):
    """Full path: open video -> sample -> decode -> preprocess -> forward."""
    print(f'\n[3] End-to-end latency: {tag} ...')
    cfg = copy.deepcopy(cfg)
    modify_model(cfg)
    modify_pipeline(cfg)

    model = MODELS.build(cfg.model)
    load_checkpoint(model, ckpt, map_location='cpu', strict=False)
    model = model.to(device).eval()

    ds_cfg = copy.deepcopy(cfg.val_dataloader.dataset)
    new_pipe = modify_pipeline(cfg)
    if new_pipe is not None:
        ds_cfg.pipeline = new_pipe
    dataset = DATASETS.build(ds_cfg)
    n = min(num_videos, len(dataset))
    print(f'  measuring {n} videos x {rounds} rounds '
          f'(warmup {warmup}), batch_size=1, workers=0')

    csv_path = os.path.join(out_dir, f'e2e_{tag}_per_video.csv')
    latencies = []
    with torch.no_grad(), open(csv_path, 'w', newline='') as fcsv:
        w = csv.writer(fcsv)
        w.writerow(['video_index', 'video', 'round', 'latency_ms'])
        idx = 0
        # warmup (untimed)
        for i in range(warmup):
            data = pseudo_collate([dataset[i % len(dataset)]])
            model.test_step(data)
            torch.cuda.synchronize(device)
        for r in range(rounds):
            for i in range(n):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                data = pseudo_collate([dataset[i]])
                model.test_step(data)
                torch.cuda.synchronize(device)
                dt = (time.perf_counter() - t0) * 1000
                latencies.append(dt)
                w.writerow([i, os.path.basename(video_names[i]),
                            r, f'{dt:.3f}'])
                idx += 1
    mean, std = float(np.mean(latencies)), float(np.std(latencies))
    print(f'  {tag}: {mean:.1f} +- {std:.1f} ms/video  ({idx} samples)')
    del model
    torch.cuda.empty_cache()
    return dict(mean_ms=mean, std_ms=std, n=idx)


# ---------------------------------------------------------------------------
# 4. offline precompute cost of motion statistics
# ---------------------------------------------------------------------------
def bench_precompute(args, num_videos, out_dir):
    """Replay the SAME per-video computation as generate_multiscale_diff.py
    (grayscale decode + multi-scale SSIM difference) on a subset."""
    if num_videos <= 0:
        return None
    print('\n[4] Offline precompute cost of motion statistics ...')
    sys.path.insert(0, PROJECT_ROOT)
    from generate_multiscale_diff import compute_motion  # noqa: E402

    ann = '/mnt/data/UCF101/ucf101_val_split_1_rawframes.txt'
    with open(ann) as f:
        lines = [l for l in f.readlines() if l.strip()][:num_videos]

    rows = []
    with open(os.path.join(out_dir, 'precompute_per_video.csv'), 'w',
              newline='') as fcsv:
        w = csv.writer(fcsv)
        w.writerow(['video', 'frames', 'precompute_ms_single_process'])
        for line in lines:
            t0 = time.perf_counter()
            _, res = compute_motion(line)
            dt = (time.perf_counter() - t0) * 1000
            n_frames = len(res['step_1']) if res else 0
            rows.append(dt)
            w.writerow([line.split()[0], n_frames, f'{dt:.1f}'])
    per_video = float(np.mean(rows))
    # the original precompute used a 32-process Pool; measure the realistic
    # throughput on the same subset with the same parallelism
    from multiprocessing import Pool
    t0 = time.perf_counter()
    with Pool(32) as pool:
        list(pool.imap_unordered(compute_motion, lines))
    parallel_s = time.perf_counter() - t0
    print(f'  single-process: {per_video:.0f} ms/video; '
          f'32-process pool: {parallel_s:.1f} s for {num_videos} videos '
          f'({parallel_s / num_videos * 1000:.0f} ms/video effective)')
    return dict(per_video_ms=per_video,
                pool32_ms_per_video=parallel_s / num_videos * 1000)


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    register_all_modules(init_default_scope=True)
    device = torch.device('cuda:0')

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    cfg = Config.fromfile(args.mg_cfg)

    # ---------------- video list & motion data ----------------
    ann = cfg.val_dataloader.dataset.ann_file
    data_prefix = cfg.val_dataloader.dataset.data_prefix['video']
    with open(ann) as f:
        video_names = [os.path.join(data_prefix, l.split()[0])
                       for l in f if l.strip()]
    n = min(args.num_videos, len(video_names))
    video_names = video_names[:n]

    # motion db keyed the same way LoadMotionScore does it:
    # basename without extension
    print(f'Loading motion JSON for stats ... ({args.motion_json})')
    with open(args.motion_json) as f:
        db = json.load(f)
    db = {os.path.splitext(os.path.basename(k))[0]: v for k, v in db.items()}
    helper = LoadMotionScore(motion_path=args.motion_json,
                             global_step_key='step_8')

    # per-video motion arrays + approximate total frames. The precomputed
    # step_1 score has length total_frames-1, so use len+1; the per-video
    # LoadMotionScore cost (lookup + align) is then representative.
    motions, total_frames_list = [], []
    for name in video_names:
        key = os.path.splitext(os.path.basename(name))[0]
        data = db.get(key)
        if data is None:
            local = np.ones(100, dtype=np.float32)
            glob = np.ones(100, dtype=np.float32)
        else:
            local, glob = helper._extract_multiscale_arrays(data)
        local = np.asarray(local, dtype=np.float32)
        glob = np.asarray(glob, dtype=np.float32)
        # untimed alignment to "total frames" (exactly what the pipeline does)
        aligned = helper._align_to_total_frames(local, len(local) + 1)
        aligned_g = helper._align_to_total_frames(glob, len(local) + 1)
        motions.append((aligned, aligned_g))
        total_frames_list.append(len(local) + 1)

    print(f'Videos measured : {n}')
    print(f'Motion JSON     : {args.motion_json} '
          f'({os.path.getsize(args.motion_json)/1e6:.2f} MB, '
          f'{len(db)} videos, '
          f'{os.path.getsize(args.motion_json)/len(db)/1024:.1f} KB/video)')

    # ---------------- benchmarks ----------------
    io_res = bench_motion_io(args, video_names, total_frames_list,
                             args.rounds, out_dir)
    samp_res = bench_sampling(args, video_names, motions, args.rounds, out_dir)

    def mg_model(c):
        pass  # MG-SFNet: config as trained

    def sf_model(c):
        c.model.backbone.mga_tmc_stages = [0, 0, 0, 0]

    def mg_pipe(c):
        pass  # MG-SFNet: MGAS pipeline as trained

    def sf_pipe(c):
        c.val_dataloader.dataset.pipeline = build_vanilla_pipeline()

    e2e_mg = bench_e2e(args, cfg, args.mg_ckpt, mg_model, mg_pipe,
                       'MG-SFNet', args.num_videos, args.rounds,
                       args.warmup, device, out_dir, video_names)
    e2e_sf = bench_e2e(args, cfg, args.sf_ckpt, sf_model, sf_pipe,
                       'SlowFast', args.num_videos, args.rounds,
                       args.warmup, device, out_dir, video_names)

    pre_res = bench_precompute(args, args.precompute_videos, out_dir)

    # ---------------- summary ----------------
    size_mb = os.path.getsize(args.motion_json) / 1e6
    kv = size_mb * 1e6 / len(db) / 1024
    summary = {
        'motion_json': dict(path=args.motion_json, size_mb=size_mb,
                            kb_per_video=kv, num_videos=len(db),
                            one_time_parse_ms=io_res['json_parse_ms'],
                            per_video_lookup_ms=io_res['per_video_ms'],
                            per_video_lookup_std_ms=io_res['per_video_std_ms']),
        'sampling': samp_res,
        'e2e': {'SlowFast': e2e_sf, 'MG-SFNet': e2e_mg},
        'precompute': pre_res,
        'meta': dict(num_videos=n, rounds=args.rounds, warmup=args.warmup,
                     gpu=torch.cuda.get_device_name(0),
                     torch=torch.__version__),
    }
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print('\n================ SUMMARY ================')
    print(f"JSON one-time parse : {io_res['json_parse_ms']:.1f} ms "
          f"(once per process, then cached in RAM)")
    print(f"JSON per-video cost : {io_res['per_video_ms']:.3f} ms/video")
    print(f"Sampling uniform    : {samp_res['uniform']['mean_ms']:.3f} ms/video")
    print(f"Sampling mgas       : {samp_res['mgas']['mean_ms']:.3f} ms/video")
    print(f"E2E SlowFast        : {e2e_sf['mean_ms']:.1f} +- "
          f"{e2e_sf['std_ms']:.1f} ms/video")
    print(f"E2E MG-SFNet        : {e2e_mg['mean_ms']:.1f} +- "
          f"{e2e_mg['std_ms']:.1f} ms/video")
    if pre_res:
        print(f"Precompute (motion) : {pre_res['per_video_ms']:.0f} ms/video "
              f"single-process; {pre_res['pool32_ms_per_video']:.0f} ms/video "
              f"with 32 processes")
    print(f'\nRaw CSVs and summary.json -> {out_dir}/')


if __name__ == '__main__':
    main()
