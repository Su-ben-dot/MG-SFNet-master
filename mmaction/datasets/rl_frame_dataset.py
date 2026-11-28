# Copyright (c) OpenMMLab. All rights reserved.
from mmaction.registry import DATASETS
from .rawframe_dataset import RawframeDataset


@DATASETS.register_module()
class RLFrameDataset(RawframeDataset):
    """支持RL帧采样的数据集类"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def prepare_data(self, idx):
        results = super().prepare_data(idx)
        if 'total_frames' not in results:
            results['total_frames'] = 100
        return results