# Copyright (c) OpenMMLab. All rights reserved.
"""Evaluate a checkpoint on the validation set and dump per-class accuracy,
or compare two per-class JSON files produced by ``PerClassAccMetric``.

Mode 1 - evaluate a (baseline) checkpoint::

    CUDA_VISIBLE_DEVICES=0 python tools/analysis_tools/eval_per_class.py \
        <config> <checkpoint.pth> --out baseline_per_class.json

    Runs one validation pass with ``PerClassAccMetric`` and saves the full
    per-class accuracy table (one entry per class: class_name /
    num_samples / correct / acc) as a JSON file with the same format as the
    files automatically generated during training.

Mode 2 - compare ours vs baseline (offline, no GPU)::

    python tools/analysis_tools/eval_per_class.py \
        --compare ours_per_class.json baseline_per_class.json --topk 10

    Prints the classes ranked by per-class improvement (ours - baseline):
    the most improved ``topk`` classes and the least improved ``topk``
    classes, with sample counts and both accuracies.
"""
import argparse
import json
import os

from mmengine.config import Config
from mmengine.runner import Runner

from mmaction.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(
        description='Dump per-class accuracy of a checkpoint, or compare '
        'two per-class result JSONs.')
    parser.add_argument(
        'config',
        nargs='?',
        help='train/val config file path (evaluation mode only)')
    parser.add_argument(
        'checkpoint',
        nargs='?',
        help='checkpoint file (.pth) (evaluation mode only)')
    parser.add_argument(
        '--out',
        default=None,
        help='[evaluation mode] output JSON file of per-class accuracy.')
    parser.add_argument(
        '--label-file',
        default=None,
        help='[evaluation mode] class-ind file: each line is '
        '`<1-based-index> <class-name>`.')
    parser.add_argument(
        '--compare',
        nargs=2,
        metavar=('OURS_JSON', 'BASELINE_JSON'),
        help='[compare mode] two per-class JSON files produced by '
        'PerClassAccMetric (ours first, baseline second).')
    parser.add_argument(
        '--topk',
        type=int,
        default=10,
        help='[compare mode] number of top/bottom classes to print. '
        'Defaults to 10.')
    args = parser.parse_args()
    return args


def load_per_class_json(path):
    with open(path, 'r') as f:
        data = json.load(f)
    if 'per_class' not in data:
        raise KeyError(f"'per_class' key not found in {path}")
    return data


def compare(ours_path, baseline_path, topk):
    ours = load_per_class_json(ours_path)
    baseline = load_per_class_json(baseline_path)

    rows = []
    for k, o in ours['per_class'].items():
        b = baseline['per_class'].get(k)
        if b is None:
            continue
        rows.append(dict(
            class_id=int(k),
            class_name=o['class_name'],
            num_samples=o['num_samples'],
            ours_acc=o['acc'],
            base_acc=b['acc'],
            delta=o['acc'] - b['acc'],
        ))
    rows.sort(key=lambda r: r['delta'], reverse=True)

    print(f"ours     : {ours_path}  (overall top1 "
          f"{ours['overall_top1'] * 100:.2f}%)")
    print(f"baseline : {baseline_path}  (overall top1 "
          f"{baseline['overall_top1'] * 100:.2f}%)")
    print(f"classes  : {len(rows)}\n")

    header = (f'{"Rank":>4}  {"ClassID":>7}  {"Class":<24}{"#Sample":>8}'
              f'  {"Baseline":>9}  {"Ours":>7}  {"Delta":>8}')
    for tag, table in [('TOP (most improved)', rows[:topk]),
                       ('BOTTOM (least improved)', rows[-topk:][::-1])]:
        print(f'===== {tag} {topk} classes =====')
        print(header)
        for rank, r in enumerate(table, 1):
            print(f"{rank:>4}  {r['class_id']:>7}  "
                  f"{r['class_name']:<24}{r['num_samples']:>8}"
                  f"  {r['base_acc'] * 100:8.2f}%  "
                  f"{r['ours_acc'] * 100:6.2f}%  "
                  f"{r['delta'] * 100:>+7.2f}%")
        print()


def evaluate(config, checkpoint, out, label_file):
    register_all_modules(init_default_scope=False)

    cfg = Config.fromfile(config)
    cfg.load_from = checkpoint
    # validation only, with the same metric used during training
    metric = dict(type='PerClassAccMetric')
    if label_file is not None:
        metric['label_file'] = label_file
    cfg.val_evaluator = [metric]

    out = out or 'baseline_per_class.json'
    out_dir = os.path.dirname(os.path.abspath(out))
    # let the runner create the log in the output directory so that the
    # metric can locate it and save the JSONs next to it
    cfg.work_dir = out_dir

    runner = Runner.from_cfg(cfg)
    runner.val()

    # the metric writes per_class_acc_best.json / per_class_acc_last.json
    # (identical for a single validation); rename the best one to --out
    best = os.path.join(out_dir, 'per_class_acc_best.json')
    if os.path.exists(best):
        os.replace(best, out)
        last = os.path.join(out_dir, 'per_class_acc_last.json')
        if os.path.exists(last):
            os.remove(last)
        print(f'\nPer-class accuracy saved to: {out}')
    else:
        print('\nWARNING: per-class result JSON not found, please check '
              'the validation log above.')


def main():
    args = parse_args()
    if args.compare is not None:
        if args.config is not None or args.checkpoint is not None:
            raise SystemExit(
                'Error: --compare cannot be combined with config/checkpoint.')
        compare(args.compare[0], args.compare[1], args.topk)
    else:
        if args.config is None or args.checkpoint is None:
            raise SystemExit(
                'Error: provide <config> <checkpoint> for evaluation mode, '
                'or use --compare OURS_JSON BASELINE_JSON.')
        evaluate(args.config, args.checkpoint, args.out, args.label_file)


if __name__ == '__main__':
    main()
