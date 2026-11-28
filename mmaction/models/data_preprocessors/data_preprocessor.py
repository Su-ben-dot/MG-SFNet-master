# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from mmengine.model import BaseDataPreprocessor, stack_batch

from mmaction.registry import MODELS
from mmaction.utils import SampleList


@MODELS.register_module()
class ActionDataPreprocessor(BaseDataPreprocessor):
    """Data pre-processor for action recognition tasks.

    新增支持：
    1. 原始单路径输入：List[Tensor]
    2. MGAS 双路径输入：Dict[str, List[Tensor]] 或 Dict[str, Tensor]

    对双路径输入会分别执行：
    - stack
    - to_rgb
    - normalize / to_float32

    最终返回：
        {
            'imgs_slow': Tensor,
            'imgs_fast': Tensor
        }
    """

    def __init__(self,
                 mean: Optional[Sequence[Union[float, int]]] = None,
                 std: Optional[Sequence[Union[float, int]]] = None,
                 to_rgb: bool = False,
                 to_float32: bool = True,
                 blending: Optional[dict] = None,
                 format_shape: str = 'NCHW') -> None:
        super().__init__()
        self.to_rgb = to_rgb
        self.to_float32 = to_float32
        self.format_shape = format_shape
        self._mgas_debug_printed = False

        if mean is not None:
            assert std is not None, (
                'To enable the normalization in preprocessing, '
                'please specify both `mean` and `std`.')
            self._enable_normalize = True
            if self.format_shape == 'NCHW':
                normalizer_shape = (-1, 1, 1)
            elif self.format_shape in ['NCTHW', 'MIX2d3d']:
                normalizer_shape = (-1, 1, 1, 1)
            else:
                raise ValueError(f'Invalid format shape: {format_shape}')

            self.register_buffer(
                'mean',
                torch.tensor(mean, dtype=torch.float32).view(normalizer_shape),
                False)
            self.register_buffer(
                'std',
                torch.tensor(std, dtype=torch.float32).view(normalizer_shape),
                False)
        else:
            self._enable_normalize = False

        if blending is not None:
            self.blending = MODELS.build(blending)
        else:
            self.blending = None

    def forward(self,
                data: Union[dict, Tuple[dict]],
                training: bool = False) -> Union[dict, Tuple[dict]]:
        """Perform normalization, padding, bgr2rgb conversion and batch
        augmentation based on BaseDataPreprocessor.
        """
        data = self.cast_data(data)
        if isinstance(data, dict):
            return self.forward_onesample(data, training=training)
        elif isinstance(data, (tuple, list)):
            outputs = []
            for data_sample in data:
                output = self.forward_onesample(data_sample, training=training)
                outputs.append(output)
            return tuple(outputs)
        else:
            raise TypeError(f'Unsupported data type: {type(data)}!')

    def forward_onesample(self, data, training: bool = False) -> dict:
        """Perform preprocessing on one data sample."""
        inputs, data_samples = data['inputs'], data['data_samples']
        inputs, data_samples = self.preprocess(inputs, data_samples, training)
        data['inputs'] = inputs
        data['data_samples'] = data_samples
        return data

    def _infer_format_shape(self, batch_inputs: torch.Tensor):
        """Infer runtime format shape."""
        if self.format_shape == 'MIX2d3d':
            if batch_inputs.ndim == 4:
                return 'NCHW', (-1, 1, 1)
            else:
                return 'NCTHW', None
        else:
            return self.format_shape, None

    def _apply_channel_ops(self, batch_inputs: torch.Tensor) -> torch.Tensor:
        """Apply to_rgb and normalization / float cast."""
        format_shape, view_shape = self._infer_format_shape(batch_inputs)

        # ------ To RGB ------
        if self.to_rgb:
            if format_shape == 'NCHW':
                batch_inputs = batch_inputs[:, [2, 1, 0], :, :]
            elif format_shape == 'NCTHW':
                batch_inputs = batch_inputs[:, [2, 1, 0], :, :, :]
            else:
                raise ValueError(f'Invalid format shape: {format_shape}')

        # -- Normalization ---
        if self._enable_normalize:
            if view_shape is None:
                batch_inputs = (batch_inputs - self.mean) / self.std
            else:
                mean = self.mean.view(view_shape)
                std = self.std.view(view_shape)
                batch_inputs = (batch_inputs - mean) / std
        elif self.to_float32:
            batch_inputs = batch_inputs.to(torch.float32)

        return batch_inputs

    def _preprocess_single_pathway(self,
                                   inputs: List[torch.Tensor],
                                   data_samples: SampleList,
                                   training: bool = False) -> Tuple[torch.Tensor, SampleList]:
        """Original single-pathway preprocessing."""
        batch_inputs = stack_batch(inputs)
        batch_inputs = self._apply_channel_ops(batch_inputs)

        if training and self.blending is not None:
            batch_inputs, data_samples = self.blending(batch_inputs, data_samples)

        return batch_inputs, data_samples

    def _preprocess_dual_pathway(self,
                                 inputs: Dict[str, Union[List[torch.Tensor], torch.Tensor]],
                                 data_samples: SampleList,
                                 training: bool = False) -> Tuple[Dict[str, torch.Tensor], SampleList]:
        """MGAS dual-pathway preprocessing."""
        if 'imgs_slow' not in inputs or 'imgs_fast' not in inputs:
            raise KeyError(
                'Dual-pathway inputs must contain both `imgs_slow` and `imgs_fast`.')

        slow_inputs = inputs['imgs_slow']
        fast_inputs = inputs['imgs_fast']

        # 兼容两种情况：
        # 1) list[tensor] -> stack_batch
        # 2) tensor -> already batched
        if isinstance(slow_inputs, list):
            batch_slow = stack_batch(slow_inputs)
        elif isinstance(slow_inputs, torch.Tensor):
            batch_slow = slow_inputs
        else:
            raise TypeError(f'Unsupported imgs_slow type: {type(slow_inputs)}')

        if isinstance(fast_inputs, list):
            batch_fast = stack_batch(fast_inputs)
        elif isinstance(fast_inputs, torch.Tensor):
            batch_fast = fast_inputs
        else:
            raise TypeError(f'Unsupported imgs_fast type: {type(fast_inputs)}')

        batch_slow = self._apply_channel_ops(batch_slow)
        batch_fast = self._apply_channel_ops(batch_fast)

        if training and self.blending is not None:
            # 当前先不支持对双路径做 blending，避免时序不一致
            raise NotImplementedError(
                'Batch blending is not supported for MGAS dual-pathway inputs yet.')

        batch_inputs = {
            'imgs_slow': batch_slow,
            'imgs_fast': batch_fast
        }

        if not self._mgas_debug_printed:
            print('\n' + '=' * 100)
            print('[DataPreprocessor DEBUG - MGAS DUAL PATHWAY]')
            print(f'imgs_slow shape after preprocess : {tuple(batch_slow.shape)}')
            print(f'imgs_fast shape after preprocess : {tuple(batch_fast.shape)}')
            print('Conclusion                       : 双路径输入已完成 stack / normalize，将继续送入 recognizer')
            print('=' * 100 + '\n')
            self._mgas_debug_printed = True

        return batch_inputs, data_samples

    def preprocess(self,
                   inputs,
                   data_samples: SampleList,
                   training: bool = False) -> Tuple:
        """Preprocess inputs.

        支持：
        - 原始单路径：List[Tensor]
        - MGAS 双路径：Dict[str, List[Tensor]] / Dict[str, Tensor]
        """
        if isinstance(inputs, dict):
            return self._preprocess_dual_pathway(inputs, data_samples, training)
        elif isinstance(inputs, list):
            return self._preprocess_single_pathway(inputs, data_samples, training)
        else:
            raise TypeError(
                f'Unsupported inputs type in preprocess: {type(inputs)}')