
_base_ = '../../_base_/default_runtime.py'

#预训练模型
load_from = 'https://download.openmmlab.com/mmaction/recognition/slowfast/slowfast_r50_4x16x1_256e_kinetics400_rgb/slowfast_r50_4x16x1_256e_kinetics400_rgb_20200704-bcde7ed7.pth'


model = dict(
    type='Recognizer3D',
    backbone=dict(
        type='ResNet3dSlowFast',
        pretrained=None,
        resample_rate=8,  # tau
        speed_ratio=8,  # alpha
        channel_ratio=8,  # beta_inv
        #第二模块
        mga_tmc_stages=[0, 1, 1, 0],
        mga_tmc_cfg=dict(
            reduction=16,             
            channel_kernel_size=5,      
            with_residual=True          
        ),
        slow_pathway=dict(
            type='resnet3d',
            depth=50,
            pretrained=None,
            lateral=True,
            conv1_kernel=(1, 7, 7),
            dilations=(1, 1, 1, 1),
            conv1_stride_t=1,
            pool1_stride_t=1,
            inflate=(0, 0, 1, 1),
            norm_eval=False),
        fast_pathway=dict(
            type='resnet3d',
            depth=50,
            pretrained=None,
            lateral=False,
            base_channels=8,
            conv1_kernel=(5, 7, 7),
            conv1_stride_t=1,
            pool1_stride_t=1,
            norm_eval=False)),
    cls_head=dict(
        type='SlowFastHead',
        in_channels=2304,  # 2048+256
        num_classes=101,
        #num_classes=num_classes,
        spatial_type='avg',
        dropout_ratio=0.5,
        average_clips='prob'),
    data_preprocessor=dict(
        type='ActionDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        format_shape='NCTHW'))
dataset_type = 'VideoDataset'
data_root = '/mnt/data/UCF101/videos'
data_root_val = '/mnt/data/UCF101/videos'
ann_file_train = '/mnt/data/UCF101/ucf101_train_split_1_videos.txt'
ann_file_val = '/mnt/data/UCF101/ucf101_val_split_1_videos.txt'
file_client_args = dict(io_backend='disk')

#————————————————————————————————————————————————————————————————————————————————————————基线模型
# train_pipeline = [
#     dict(type='DecordInit', **file_client_args),
#     dict(
#         type='SampleFrames',
#         clip_len=32,
#         frame_interval=2,
#         num_clips=1),
#     dict(type='DecordDecode'),
#     dict(type='Resize', scale=(-1, 256)),
#     dict(type='RandomResizedCrop'),
#     dict(type='Resize', scale=(224, 224), keep_ratio=False),
#     dict(type='Flip', flip_ratio=0.5),
#     dict(type='FormatShape', input_format='NCTHW'),
#     dict(type='PackActionInputs')
# ]
# val_pipeline = [
#     dict(type='DecordInit', **file_client_args),
#     dict(
#         type='SampleFrames',
#         clip_len=32,
#         frame_interval=2,
#         num_clips=1,
#         test_mode=True),
#     dict(type='DecordDecode'),
#     dict(type='Resize', scale=(-1, 256)),
#     dict(type='CenterCrop', crop_size=224),
#     dict(type='FormatShape', input_format='NCTHW'),
#     dict(type='PackActionInputs')
# ]


#——————————————————————————————————————————————————————————————————————————————老版
# train_pipeline = [
#     dict(type='DecordInit', **file_client_args),
#     dict(
#         type='LoadMotionScore',
#         motion_path='/home/sbj/mmaction2_MG/img_diff_ucf101_train.json'
#     ),
#     dict(
#         type='SampleFrames',
#         clip_len=4,#Slow 路径的锚点数量
#         num_clips=1,
#         sampling_strategy='mgas',
#         mgas_u=0.3,#运动显著性的平滑系数
#         stage_num_segments=8,#阶段变化先验的划分段数N
#         stage_weight=0.3,#阶段变化先验的权重
#         fast_frames_per_anchor=8, #每个 Slow 锚点周围展开的 Fast 帧数
#         fast_local_step=2,#Fast 路径局部采样的步长
#         debug=True,
#         debug_print_interval=1000),
#     dict(type='DecordDecode'),
#     dict(type='Resize', scale=(-1, 256)),
#     dict(type='RandomResizedCrop'),
#     dict(type='Resize', scale=(224, 224), keep_ratio=False),
#     dict(type='Flip', flip_ratio=0.5),
#     dict(type='FormatShape', input_format='NCTHW'),
#     dict(
#     type='PackActionInputs',
#     algorithm_keys=(
#         'slow_frame_inds',
#         'fast_frame_inds',
#         'slow_frame_positions_in_fast',
#         'sampling_strategy',
#     ))
# ]

# val_pipeline = [
#     dict(type='DecordInit', **file_client_args),
#     dict(
#         type='LoadMotionScore',
#         motion_path='/home/sbj/mmaction2_MG/img_diff_ucf101_val.json'
#     ),
#     dict(
#         type='SampleFrames',
#         clip_len=4,
#         num_clips=1,
#         sampling_strategy='mgas',
#         mgas_u=0.5,
#         stage_num_segments=8,
#         stage_weight=0.3,
#         fast_frames_per_anchor=8,
#         fast_local_step=2,
#         test_mode=True),
#     dict(type='DecordDecode'),
#     dict(type='Resize', scale=(-1, 256)),
#     dict(type='CenterCrop', crop_size=224),
#     dict(type='FormatShape', input_format='NCTHW'),
#     dict(type='PackActionInputs')
# ]

#——————————————————————————————————————————————————————————————————————新版
train_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(
        type='LoadMotionScore',
        motion_path='/home/sbj/mmaction2_MG/img_diff_ucf101_train_multiscale.json', # 使用新的多尺度JSON
        global_step_key='step_8'  # 在这里指定 K=4 或 K=8 作为宏观先验
    ),
    dict(
        type='SampleFrames',
        clip_len=4,
        num_clips=1,
        sampling_strategy='mgas',
        mgas_u=0.5,                 # 平滑系数
        global_weight=0.7,          # 金字塔融合比例 
        fast_frames_per_anchor=8,   #每个 Slow 锚点周围展开的 Fast 帧数
        fast_local_step=2,          ##Fast 路径局部采样的步长
        debug=True,
        debug_print_interval=2000   # 防刷屏：每处理 1000 个样本打印一次详细信息
    ),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='RandomResizedCrop'),
    dict(type='Resize', scale=(224, 224), keep_ratio=False),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(
        type='PackActionInputs',
        algorithm_keys=(
            'slow_frame_inds',
            'fast_frame_inds',
            'slow_frame_positions_in_fast',
            'sampling_strategy',
        )
    )
]

val_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(
        type='LoadMotionScore',
        motion_path='/home/sbj/mmaction2_MG/img_diff_ucf101_val_multiscale.json',
        global_step_key='step_8'
    ),
    dict(
        type='SampleFrames',
        clip_len=4,
        num_clips=1,
        sampling_strategy='mgas',
        mgas_u=0.5,
        global_weight=0.7, 
        fast_frames_per_anchor=8,
        fast_local_step=2, 
        test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs')
]

# test_pipeline = [
#     dict(
#         type='SampleFrames',
#         clip_len=64,
#         frame_interval=1,
#         num_clips=1,
#         test_mode=True
#     ),
#     dict(type='RawFrameDecode'),
#     dict(type='Resize', scale=(-1, 256)),
#     dict(type='CenterCrop', crop_size=224),
#     dict(type='FormatShape', input_format='NCTHW'),
#     dict(type='PackActionInputs')
# ]


train_dataloader = dict(
    batch_size=8,          
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,             # VideoDataset
        ann_file=ann_file_train,
        data_prefix=dict(video=data_root),
        pipeline=train_pipeline
    )
)
val_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,             
        ann_file=ann_file_val,
        data_prefix=dict(video=data_root_val),
        pipeline=val_pipeline,
        test_mode=True
    )
)

# ann_file_test = ''
# test_dataloader = dict(
#     batch_size=1,
#     num_workers=8,
#     persistent_workers=True,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type='RawframeDataset',
#         ann_file=ann_file_test,
#         data_prefix=dict(img='/mnt/data/UCF101/rawframes'),
#         pipeline=test_pipeline,
#         test_mode=True,
#         start_index=1,
#         filename_tmpl='img_{:05}.jpg'
#     )
# )
        

val_evaluator = [
    dict(type='AccMetric'),
    # 逐类别准确率记录（验证日志不变）：
    # 训练结束自动在 run 目录（work_dir/<时间戳>/）多生成两个 JSON：
    #   per_class_acc_best.json（整体 top1 最高的那次验证，与 save_best 的 checkpoint 对齐）
    #   per_class_acc_last.json（最后一次验证）
    # 类别数自动从预测维度推断（UCF101=101），无需修改
    dict(
        type='PerClassAccMetric',
        label_file='/mnt/data/UCF101/annotations/classInd.txt')
]
#————————————————————————————————————————————————————————————————————————————————————————50epoch的训练设置
# 50 个 Epoch，每 5 个 Epoch 验证一次
# train_cfg = dict(
#     type='EpochBasedTrainLoop', max_epochs=50, val_begin=1, val_interval=5)  
# val_cfg = dict(type='ValLoop')

# #优化器配置 
# optim_wrapper = dict(
#     optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=1e-4),
#     clip_grad=dict(max_norm=40, norm_type=2))

# #学习率设置
# param_scheduler = [

#     dict(
#         type='LinearLR', #线性预热
#         start_factor=0.1,   
#         by_epoch=True,
#         begin=0,
#         end=5,
#         convert_to_iter_based=True),
#     dict(
#         type='CosineAnnealingLR', 
#         T_max=50,
#         eta_min=1e-6,  
#         by_epoch=True,
#         begin=0,
#         end=50)
# ]
#——————————————————————————————————————————————————————————————————————————————20epoch
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=20, val_begin=1, val_interval=2)  
val_cfg = dict(type='ValLoop')

#优化器配置 
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=40, norm_type=2))
#学习率设置
param_scheduler = [
    dict(
        type='CosineAnnealingLR', #余弦退火
        T_max=20,
        eta_min=0,  
        by_epoch=True,
        begin=0,
        end=20)
]


default_hooks = dict(

    checkpoint=dict(interval=4, max_keep_ckpts=3, save_best='acc/top1'), logger=dict(interval=100))

# 保证每次跑实验，只要代码和配置不动。结果完全一致
randomness = dict(seed=42, diff_rank_seed=True)
