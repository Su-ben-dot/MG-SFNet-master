#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Peak-memory benchmark: SlowFast (vanilla) vs MG-SFNet (inference only).

Measures, per model, in an INDEPENDENT process per invocation:
  - peak GPU allocated memory: torch.cuda.max_memory_allocated() after
    torch.cuda.reset_peak_memory_stats() at the start of the measurement
    interval (includes model parameters, which stay allocated);
  - peak host process RSS: sampled every ~10 ms during the measurement
    interval (includes the motion-statistics JSON cached in RAM for
    MG-SFNet).

Protocol (mirrors tools/analysis_tools/efficiency_benchmark.py):
  - the SAME first 100 UCF101 split-1 test videos as the latency benchmark;
  - batch size = 1, DataLoader workers = 0  ->  single process, NO dataloader
    subprocesses, so RSS is exactly the inference process;
  - fp32, model.eval() + torch.inference_mode(); predictions are discarded
    immediately (no accumulation on GPU or CPU);
  - initialization (dataset build, motion-JSON load, checkpoint load) and
    5 warm-up videos are excluded from the measurement interval: GPU peak is
    reset after warm-up + synchronize; the RSS sampler starts at the same
    point;
  - MGAS loads the precomputed motion JSON ONCE at dataset construction
    (LoadMotionScore.__init__) and keeps it in CPU memory thereafter.

Each invocation performs ONE run of ONE model. Repeat 3x per model
(separate processes); raw per-run JSON + RSS time series are saved.

Examples::

    CUDA_VISIBLE_DEVICES=1 python tools/analysis_tools/memory_benchmark.py \
        --model slowfast --run-index 1
    CUDA_VISIBLE_DEVICES=1 python tools/analysis_tools/memory_benchmark.py \
        --model mg-sfnet  --run-index 1
"""
import argparse
import copy
import csv
import json
import os
import sys
import threading
import time

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import DATASETS
from mmengine.runner import load_checkpoint

from mmaction.registry import MODELS
from mmaction.utils import register_all_modules

from efficiency_benchmark import build_vanilla_pipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description='Peak-memory benchmark (one model, one run per process)')
    parser.add_argument('--model', required=True,
                        choices=['slowfast', 'mg-sfnet'])
    parser.add_argument('--run-index', type=int, default=1,
                        help='index of this independent run (1..3)')
    parser.add_argument(
        '--mg-cfg',
        default='configs/recognition/slowfast/'
        'ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb.py')
    parser.add_argument(
        '--mg-ckpt',
        default='work_dirs/ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb/'
        'best_acc_top1_epoch_18.pth')
    parser.add_argument(
        '--sf-ckpt',
        default='work_dirs/Abl_ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb/'
        'best_acc_top1_epoch_18.pth',
        help='vanilla SlowFast weights (trained WITHOUT the MGA attention)')
    parser.add_argument('--num-videos', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument(
        '--rss-interval', type=float, default=0.01,
        help='host RSS sampling interval in seconds (~10 ms)')
    parser.add_argument('--out-dir', default='work_dirs/memory_benchmark')
    return parser.parse_args()


def read_rss_mib():
    """Resident set size of THIS process, MiB (VmRSS from /proc)."""
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024.0
    return float('nan')


def main():
    args = parse_args()
    register_all_modules(init_default_scope=True)
    device = torch.device('cuda:0')

    cfg = Config.fromfile(args.mg_cfg)
    if args.model == 'mg-sfnet':
        tag = 'MG-SFNet'
        ckpt = args.mg_ckpt
        vanilla_pipeline = None  # MGAS pipeline as trained
    else:
        tag = 'SlowFast'
        ckpt = args.sf_ckpt
        cfg.model.backbone.mga_tmc_stages = [0, 0, 0, 0]
        vanilla_pipeline = build_vanilla_pipeline()  # uniform, no motion JSON

    os.makedirs(args.out_dir, exist_ok=True)

    # ---------------- init (NOT part of the measurement interval) ----------
    model = MODELS.build(cfg.model)
    load_checkpoint(model, ckpt, map_location='cpu', strict=False)
    model = model.to(device).eval()
    param_mib = sum(p.numel() * p.element_size()
                    for p in model.parameters()) / 1024.0**2

    ds_cfg = copy.deepcopy(cfg.val_dataloader.dataset)
    if vanilla_pipeline is not None:
        ds_cfg.pipeline = vanilla_pipeline
    # LoadMotionScore.__init__ loads the motion JSON exactly ONCE here and
    # keeps it in CPU RAM for the whole run.
    dataset = DATASETS.build(ds_cfg)
    n = min(args.num_videos, len(dataset))
    print(f'[{tag}] run {args.run_index}: {n} videos, batch=1, workers=0, '
          f'params {param_mib:.1f} MiB')

    # ---------------- warm-up (excluded) ------------------------------------
    with torch.inference_mode():
        for i in range(args.warmup):
            data = pseudo_collate([dataset[i % len(dataset)]])
            model.test_step(data)
            del data
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    # ---------------- measurement interval ----------------------------------
    peak_rss = [0.0]
    rss_samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            r = read_rss_mib()
            rss_samples.append(r)
            if r > peak_rss[0]:
                peak_rss[0] = r
            time.sleep(args.rss_interval)

    t0 = time.perf_counter()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    with torch.inference_mode():
        for i in range(n):
            data = pseudo_collate([dataset[i]])
            model.test_step(data)   # prediction discarded immediately
            del data
    torch.cuda.synchronize(device)
    duration = time.perf_counter() - t0
    stop.set()
    th.join(timeout=1.0)

    gpu_alloc_mib = torch.cuda.max_memory_allocated(device) / 1024.0**2
    gpu_resv_mib = torch.cuda.max_memory_reserved(device) / 1024.0**2

    # ---------------- save raw results --------------------------------------
    stem = f"{args.model}_run{args.run_index}"
    with open(os.path.join(args.out_dir, f'rss_series_{stem}.csv'), 'w',
              newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample_index', 'rss_mib'])
        for idx, r in enumerate(rss_samples):
            w.writerow([idx, f'{r:.2f}'])

    result = dict(
        model=tag, run_index=args.run_index, num_videos=n,
        warmup=args.warmup, workers=0, precision='fp32',
        param_mem_mib=round(param_mib, 2),
        peak_gpu_allocated_mib=round(gpu_alloc_mib, 2),
        peak_gpu_reserved_mib=round(gpu_resv_mib, 2),
        peak_host_rss_mib=round(peak_rss[0], 2),
        rss_samples=len(rss_samples),
        rss_interval_ms=args.rss_interval * 1000,
        duration_s=round(duration, 2),
    )
    with open(os.path.join(args.out_dir, f'{stem}.json'), 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[{tag}] run {args.run_index} RESULT: "
          f"GPU peak allocated {gpu_alloc_mib:.1f} MiB "
          f"(reserved {gpu_resv_mib:.1f} MiB), "
          f"host RSS peak {peak_rss[0]:.1f} MiB "
          f"({len(rss_samples)} samples, {duration:.1f} s)")


if __name__ == '__main__':
    main()
