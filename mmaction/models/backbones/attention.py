import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from mmaction.registry import MODELS


class MGATMCMotionEncoder(nn.Module):
    """
    Fast -> motion condition
    沿时间维局部聚合，并压缩通道，得到与 Slow 时间尺度对齐的运动条件特征。
    """
    def __init__(self, in_channels, out_channels, temporal_stride=8):
        super().__init__()
        self.time_align = nn.MaxPool3d(
            kernel_size=(temporal_stride, 1, 1),
            stride=(temporal_stride, 1, 1)
        )
        self.compression = ConvModule(
            in_channels,
            out_channels,
            kernel_size=1,
            conv_cfg=dict(type='Conv3d'),
            norm_cfg=dict(type='BN3d'),
            act_cfg=dict(type='ReLU')
        )

    def forward(self, x):
        x = self.time_align(x)
        x = self.compression(x)
        return x


class MGATMCSpatialAttention(nn.Module):
    """
    空间运动先验生成：
    仍然以 Fast motion 为主导，但加入一个轻量 Slow 投影作为语义约束，
    以减少纯运动响应带来的误激活。

    这不会偏离论文设计，因为主导信息仍来自 Fast，只是让 Slow 提供条件约束。
    """
    def __init__(self, motion_channels, slow_channels):
        super().__init__()
        self.slow_proj = ConvModule(
            slow_channels,
            motion_channels,
            kernel_size=1,
            conv_cfg=dict(type='Conv3d'),
            norm_cfg=dict(type='BN3d'),
            act_cfg=dict(type='ReLU')
        )
        self.attn_conv = nn.Conv3d(
            motion_channels,
            1,
            kernel_size=1,
            bias=True
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, motion_feat, slow_feat):
        slow_cond = self.slow_proj(slow_feat)
        fused = motion_feat + slow_cond
        attn = self.attn_conv(fused)
        attn = self.sigmoid(attn)
        return attn


class MGATMCChannelAttention(nn.Module):
    """
    通道重标定：
    使用 SE 风格两层 MLP，比原来的单个 Conv1d(ECA式)表达能力更强，
    但仍完全符合论文“全局池化 -> 通道映射函数 -> 通道权重”的描述。
    """
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        hidden_channels = max(in_channels // reduction, 16)

        self.fc1 = nn.Conv3d(in_channels, hidden_channels, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv3d(hidden_channels, in_channels, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = F.adaptive_avg_pool3d(x, (1, 1, 1))
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return y


@MODELS.register_module()
class MGATMC(BaseModule):
    """
    改进版 FGSM / MGATMC

    设计目标：
    1. 保留论文主线：Fast 先生成运动先验 -> Slow 再做语义通道重标定
    2. 提高准确率：加入轻量 Slow 条件约束，减少错误空间激活
    3. 稳定训练：使用可学习门控残差，而不是固定强残差
    """
    def __init__(self,
                 slow_channels,
                 fast_channels,
                 reduction=16,
                 temporal_stride=8,
                 channel_kernel_size=5,   # 为兼容原cfg保留，不再实际使用
                 with_residual=True,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        self.slow_channels = slow_channels
        self.fast_channels = fast_channels
        self.reduction = reduction
        self.temporal_stride = temporal_stride
        self.with_residual = with_residual

        compact_channels = max(slow_channels // reduction, 16)

        # 1) Fast -> 对齐后的运动条件特征
        self.motion_encoder = MGATMCMotionEncoder(
            fast_channels, compact_channels, temporal_stride
        )

        # 2) 空间运动先验（Fast主导 + Slow轻量约束）
        self.spatial_attention = MGATMCSpatialAttention(
            motion_channels=compact_channels,
            slow_channels=slow_channels
        )

        # 3) 通道重标定（SE-style）
        self.channel_attention = MGATMCChannelAttention(
            in_channels=slow_channels,
            reduction=reduction
        )

        # 4) 可学习残差门控，初始为0，训练更稳定
        self.gamma_spatial = nn.Parameter(torch.zeros(1))
        self.gamma_channel = nn.Parameter(torch.zeros(1))

    def forward(self, slow_feat, fast_feat):
        # Step 1: Fast 时间对齐 + 运动条件编码
        motion_feat = self.motion_encoder(fast_feat)

        # Step 2: 生成空间运动先验
        spatial_attn = self.spatial_attention(motion_feat, slow_feat)

        # Step 3: 用运动先验对 Slow 做空间调制
        spatial_mod = slow_feat * spatial_attn

        if self.with_residual:
            slow_spatial = slow_feat + self.gamma_spatial * spatial_mod
        else:
            slow_spatial = spatial_mod

        # Step 4: 在空间筛选后的 Slow 上做通道重标定
        channel_attn = self.channel_attention(slow_spatial)
        channel_mod = slow_spatial * channel_attn

        if self.with_residual:
            slow_out = slow_spatial + self.gamma_channel * channel_mod
        else:
            slow_out = channel_mod

        return slow_out