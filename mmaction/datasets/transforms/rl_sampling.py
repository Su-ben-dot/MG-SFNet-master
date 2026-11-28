# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from mmcv.transforms import BaseTransform
from mmaction.registry import TRANSFORMS


@TRANSFORMS.register_module()
class RLFrameSampling(BaseTransform):
    """RL帧采样变换 - 为SlowFast生成双通路输入"""
    
    def __init__(self, num_rl_frames=8, slow_stride=2):
        self.num_rl_frames = num_rl_frames
        self.slow_stride = slow_stride
        
    def transform(self, results):
        total_frames = results.get('total_frames', 0)
        
        if total_frames == 0:
            total_frames = 8
        
        # 确保不超过总帧数
        num_selected = min(self.num_rl_frames, total_frames)
        
        # 均匀采样
        selected_indices = self.uniform_sampling(total_frames, num_selected)
        
        # 构建Slow和Fast通路的帧索引
        slow_frame_inds = selected_indices[::self.slow_stride]
        fast_frame_inds = selected_indices
        
        # 转换为numpy数组
        slow_frame_inds = np.array(slow_frame_inds, dtype=np.int32)
        fast_frame_inds = np.array(fast_frame_inds, dtype=np.int32)
        
        # 更新结果 - 只保留必要的字段
        results['slow_frame_inds'] = slow_frame_inds
        results['fast_frame_inds'] = fast_frame_inds
        results['rl_selected_inds'] = fast_frame_inds.copy()
        
        # 关键：设置frame_inds和clip_len
        results['frame_inds'] = fast_frame_inds
        results['num_clips'] = 1
        results['clip_len'] = len(fast_frame_inds)
        
        # 清理不需要的字段，避免传递给模型
        keys_to_remove = ['total_frames', 'frame_dir', 'filename_tmpl', 'modality', 'start_index']
        for key in keys_to_remove:
            if key in results:
                del results[key]
        
        print(f"RL采样: Slow {len(slow_frame_inds)}帧, Fast {len(fast_frame_inds)}帧, clip_len={results['clip_len']}")
        
        return results
    
    def uniform_sampling(self, total_frames, num_selected):
        if total_frames <= num_selected:
            return list(range(total_frames))
        
        interval = total_frames / num_selected
        frame_inds = [int(i * interval) for i in range(num_selected)]
        return frame_inds