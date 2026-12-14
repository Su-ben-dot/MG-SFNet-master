"""Motion-Guided Feature Modulation for SlowFast (Eqs. 12-17)."""

import torch
import torch.nn as nn
from mmengine.model import BaseModule

from mmaction.registry import MODELS


class SFE(nn.Module):
    """Spatial Feature Enhancement using only Fast features for the prior."""

    def __init__(self, fast_channels: int, temporal_stride: int):
        super().__init__()
        window = (temporal_stride, 1, 1)
        self.time_align = nn.MaxPool3d(kernel_size=window, stride=window)
        self.project = nn.Conv3d(fast_channels, 1, kernel_size=1)

    def forward(self, slow_feat, fast_feat):
        # One temporal pooling window per Slow anchor (Eqs. 12-14).
        motion_map = torch.sigmoid(self.project(self.time_align(fast_feat)))
        return slow_feat * motion_map


class CFE(nn.Module):
    """Channel Feature Enhancement with mean-one channel weights."""

    def __init__(self, slow_channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.project = nn.Conv3d(slow_channels, slow_channels, kernel_size=1)

    def forward(self, spatial_feat):
        # Normalize across channels, then rescale by C (Eqs. 15-16).
        logits = self.project(self.pool(spatial_feat))
        weights = torch.softmax(logits, dim=1) * spatial_feat.size(1)
        return spatial_feat * weights


@MODELS.register_module()
class MGFM(BaseModule):
    """Modulate Slow features before the original lateral connection."""

    def __init__(self, slow_channels: int, fast_channels: int,
                 temporal_stride: int = 8, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.sfe = SFE(fast_channels, temporal_stride)
        self.cfe = CFE(slow_channels)

    def forward(self, slow_feat, fast_feat):
        spatial_feat = self.sfe(slow_feat, fast_feat)
        return self.cfe(spatial_feat) + slow_feat  # Eq. 17
