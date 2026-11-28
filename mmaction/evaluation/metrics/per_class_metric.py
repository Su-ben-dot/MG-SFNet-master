# Copyright (c) OpenMMLab. All rights reserved.
"""Per-class top-1 accuracy metric for video recognition.

During training this metric stays completely silent: the validation log
line is untouched.  Its only job is to write two JSON files into the
current run directory (``work_dir/<timestamp>/``, next to the training
log):

- ``per_class_acc_last.json``  : per-class results of the latest validation
- ``per_class_acc_best.json`` : per-class results of the validation with
  the highest overall top-1 accuracy, which is always aligned with the
  checkpoint saved by ``save_best='acc_top1'``.

The number of classes is inferred from the prediction scores, so the same
metric works for UCF101 (101 classes) / HMDB51 (51 classes) / any dataset
without changing any argument.

JSON format::

    {
        "num_classes": 101,
        "num_videos": 3783,
        "overall_top1": 0.9336,
        "mean_class_acc": 0.9295,
        "val_count": 10,
        "time": "2026-11-03 12:00:00",
        "per_class": {
            "0": {"class_name": "ApplyEyeMakeup", "num_samples": 44,
                   "correct": 40, "acc": 0.909},
            ...
        }
    }
"""
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger

from mmaction.registry import METRICS


def _get_run_dir() -> Optional[str]:
    """Infer the current run directory (``work_dir/<timestamp>/``) from the
    file handler attached to the current MMLogger.

    Returns None if no file handler can be found (e.g. no work_dir).
    """
    try:
        logger = MMLogger.get_current_instance()
        for handler in logger.handlers:
            # standard logging.FileHandler exposes `baseFilename`
            if isinstance(handler, logging.FileHandler):
                # <run_dir>/<timestamp>.log -> <run_dir>
                return os.path.dirname(os.path.abspath(handler.baseFilename))
    except Exception:
        pass
    return None


@METRICS.register_module()
class PerClassAccMetric(BaseMetric):
    """Silently record per-class top-1 accuracy into JSON files.

    Args:
        label_file (str, optional): Class-index file where each line is
            ``<1-based-index> <class-name>`` (e.g. UCF101/HMDB51
            ``classInd.txt``).  If not given, ``class_<id>`` is used.
        num_classes (int, optional): Expected number of classes.  Only a
            sanity check -- the real value is inferred from the shape of
            the prediction scores.  Defaults to None.
        save_dir (str, optional): Directory for the JSON files.  Defaults
            to None which means the current run directory (the same
            ``work_dir/<timestamp>/`` folder holding the training log);
            falls back to ``./work_dirs/per_class`` if the run directory
            cannot be inferred.
    """
    default_prefix: Optional[str] = 'per_class'

    def __init__(self,
                 label_file: Optional[str] = None,
                 num_classes: Optional[int] = None,
                 save_dir: Optional[str] = None,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.expected_num_classes = num_classes
        self.save_dir = save_dir
        self._val_count = 0
        self._best_top1 = -1.0

        # ------------------------------------------------------------------
        # class names (filled up to the real number of classes after the
        # first validation, once the prediction dimension is known)
        # ------------------------------------------------------------------
        self._label_lines: Optional[Dict[int, str]] = None
        if label_file is not None:
            ordered_names: List[str] = []
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(None, 1)
                    if len(parts) != 2:
                        continue
                    name = parts[1].strip()
                    # skip corrupted entries such as "2 brush_hair.rar"
                    if name.lower().endswith('.rar'):
                        continue
                    ordered_names.append(name)
            # assign labels sequentially in file order: the i-th class name
            # corresponds to dataset label i. This is robust against files
            # whose printed indices are shifted (e.g. HMDB51 classInd.txt
            # interleaves every class with a redundant "<name>.rar" line).
            self._label_lines = {
                i: name for i, name in enumerate(ordered_names)
            }

    # ------------------------------------------------------------------
    # BaseMetric interface
    # ------------------------------------------------------------------
    def process(self, data_batch: Sequence[Any],
                data_samples: Sequence[dict]) -> None:
        """Store pred_score and gt_label of every sample."""
        for data_sample in data_samples:
            pred = data_sample['pred_score']
            if isinstance(pred, dict):
                # ad-hoc for RGBPoseConv3D-like models, keep the first part
                pred = list(pred.values())[0]
            pred = pred.cpu().numpy()

            label = data_sample['gt_label']
            if label.dim() == 1 and label.numel() == 1:
                label = label.item()
            else:
                label = label.cpu().numpy()

            self.results.append(dict(pred=pred, label=label))

    def compute_metrics(self, results: List[dict]) -> Dict:
        """Write per-class results into JSON files.  Returns an empty dict
        so that the validation log line stays exactly the same as before.
        """
        preds = np.stack([np.asarray(x['pred']) for x in results])
        labels = np.asarray([x['label'] for x in results]).astype(np.int64)
        num_classes = preds.shape[1]
        if (self.expected_num_classes is not None
                and num_classes != self.expected_num_classes):
            MMLogger.get_current_instance().warning(
                f'[PerClassAcc] expected {self.expected_num_classes} '
                f'classes but got predictions of {num_classes} classes, '
                'using the inferred value.')

        pred_labels = preds.argmax(axis=1)
        correct = pred_labels == labels
        num_per_class = np.bincount(labels, minlength=num_classes)
        correct_per_class = np.bincount(
            labels[correct], minlength=num_classes)
        valid = num_per_class > 0
        acc_per_class = np.full(num_classes, np.nan)
        acc_per_class[valid] = (
            correct_per_class[valid] / num_per_class[valid])
        overall_top1 = float(correct.mean())

        self._val_count += 1

        class_names = [
            (self._label_lines or {}).get(i, f'class_{i}')
            for i in range(num_classes)
        ]
        data = dict(
            num_classes=int(num_classes),
            num_videos=int(labels.size),
            overall_top1=overall_top1,
            mean_class_acc=float(np.nanmean(acc_per_class)),
            val_count=self._val_count,
            time=time.strftime('%Y-%m-%d %H:%M:%S'),
            per_class={
                str(i): dict(
                    class_name=class_names[i],
                    num_samples=int(num_per_class[i]),
                    correct=int(correct_per_class[i]),
                    acc=float(acc_per_class[i]),
                ) for i in range(num_classes)
            },
        )

        save_dir = self.save_dir
        if save_dir is None:
            run_dir = _get_run_dir()
            save_dir = run_dir if run_dir is not None else \
                os.path.join('work_dirs', 'per_class')
        os.makedirs(save_dir, exist_ok=True)

        last_path = os.path.join(save_dir, 'per_class_acc_last.json')
        with open(last_path, 'w') as f:
            json.dump(data, f, indent=2)

        if overall_top1 > self._best_top1:
            self._best_top1 = overall_top1
            best_path = os.path.join(save_dir, 'per_class_acc_best.json')
            with open(best_path, 'w') as f:
                json.dump(data, f, indent=2)

        # an empty dict keeps the val log line identical to the original
        return {}
