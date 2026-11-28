# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch import Tensor

from mmaction.registry import MODELS
from mmaction.utils import OptSampleList
from .base import BaseRecognizer


@MODELS.register_module()
class Recognizer3D(BaseRecognizer):
    """3D recognizer model framework.

    新增：
    - 支持 dict 型双路径输入
    - 在进入 backbone 前打印 MGAS 真正送入网络的 slow / fast 索引
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mgas_input_debug_printed = False

    def _get_num_segs(self, inputs):
        if isinstance(inputs, dict):
            if 'imgs_fast' in inputs:
                return inputs['imgs_fast'].shape[1]
            elif 'imgs_slow' in inputs:
                return inputs['imgs_slow'].shape[1]
            else:
                raise KeyError('dict inputs must contain imgs_fast or imgs_slow')
        return inputs.shape[1]

    def _reshape_inputs(self, inputs):
        """[N, num_crops, C, T, H, W] -> [N*num_crops, C, T, H, W]"""
        if isinstance(inputs, dict):
            out = dict()
            for k, v in inputs.items():
                out[k] = v.view((-1, ) + v.shape[2:])
            return out
        else:
            return inputs.view((-1, ) + inputs.shape[2:])

    def _slice_inputs(self, inputs, start, end):
        if isinstance(inputs, dict):
            return {k: v[start:end] for k, v in inputs.items()}
        return inputs[start:end]

    def _cat_feats(self, feats):
        if isinstance(feats[0], tuple):
            def recursively_cat(feats_):
                out_feats = []
                for e_idx, elem in enumerate(feats_[0]):
                    batch_elem = [feat[e_idx] for feat in feats_]
                    if not isinstance(elem, torch.Tensor):
                        batch_elem = recursively_cat(batch_elem)
                    else:
                        batch_elem = torch.cat(batch_elem)
                    out_feats.append(batch_elem)
                return tuple(out_feats)
            return recursively_cat(feats)
        return torch.cat(feats)

    def _debug_print_mgas_inputs(self, inputs, data_samples=None):
        if self._mgas_input_debug_printed:
            return
        if not isinstance(inputs, dict):
            return
        if 'imgs_slow' not in inputs or 'imgs_fast' not in inputs:
            return

        print('\n' + '=' * 100)
        print('[Recognizer DEBUG - MGAS INPUT VERIFIED]')
        print(f"Slow Tensor Before Backbone : {tuple(inputs['imgs_slow'].shape)}")
        print(f"Fast Tensor Before Backbone : {tuple(inputs['imgs_fast'].shape)}")

        if data_samples is not None and len(data_samples) > 0:
            ds = data_samples[0]

            slow_frame_inds = getattr(ds, 'slow_frame_inds', None)
            fast_frame_inds = getattr(ds, 'fast_frame_inds', None)
            slow_pos = getattr(ds, 'slow_frame_positions_in_fast', None)
            strategy = getattr(ds, 'sampling_strategy', None)

            print(f'Sampling Strategy          : {strategy}')
            print(f'Slow Frame Inds            : {slow_frame_inds}')
            print(f'Fast Frame Inds            : {fast_frame_inds}')
            print(f'Slow Pos In Fast           : {slow_pos}')

        print('Conclusion                 : backbone 将直接吃 MGAS 双路径输入，不再内部重采样')
        print('=' * 100 + '\n')

        self._mgas_input_debug_printed = True

    def extract_feat(self,
                     inputs,
                     stage: str = 'neck',
                     data_samples: OptSampleList = None,
                     test_mode: bool = False) -> tuple:
        """Extract features of different stages."""

        loss_predict_kwargs = dict()

        num_segs = self._get_num_segs(inputs)
        inputs = self._reshape_inputs(inputs)

        # ===== debug：在进入 backbone 前打印真正输入 =====
        self._debug_print_mgas_inputs(inputs, data_samples)

        if test_mode:
            if self.test_cfg is not None:
                loss_predict_kwargs['fcn_test'] = self.test_cfg.get(
                    'fcn_test', False)
            if self.test_cfg is not None and self.test_cfg.get(
                    'max_testing_views', False):
                max_testing_views = self.test_cfg.get('max_testing_views')
                assert isinstance(max_testing_views, int)

                if isinstance(inputs, dict):
                    total_views = inputs['imgs_fast'].shape[0]
                else:
                    total_views = inputs.shape[0]

                assert num_segs == total_views, (
                    'max_testing_views is only compatible '
                    'with batch_size == 1')

                view_ptr = 0
                feats = []
                while view_ptr < total_views:
                    batch_imgs = self._slice_inputs(
                        inputs, view_ptr, view_ptr + max_testing_views)
                    feat = self.backbone(batch_imgs)
                    if self.with_neck:
                        feat, _ = self.neck(feat)
                    feats.append(feat)
                    view_ptr += max_testing_views

                x = self._cat_feats(feats)
            else:
                x = self.backbone(inputs)
                if self.with_neck:
                    x, _ = self.neck(x)

            return x, loss_predict_kwargs
        else:
            x = self.backbone(inputs)
            if stage == 'backbone':
                return x, loss_predict_kwargs

            loss_aux = dict()
            if self.with_neck:
                x, loss_aux = self.neck(x, data_samples=data_samples)

            loss_predict_kwargs['loss_aux'] = loss_aux
            if stage == 'neck':
                return x, loss_predict_kwargs

            if self.with_cls_head and stage == 'head':
                x = self.cls_head(x, **loss_predict_kwargs)
                return x, loss_predict_kwargs