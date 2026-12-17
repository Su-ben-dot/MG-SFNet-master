# MG-SFNet R50 | UCF101
_base_ = [
    '../../_base_/models/slowfast_r50.py',
    '../../_base_/default_runtime.py',
]

# Edit these switches before loading the config. Stages are res2 to res5.
use_mgas = True
use_mgfm = True
mgfm_stages = [0, 1, 1, 0] if use_mgfm else [0, 0, 0, 0]

# The benchmark scripts override the legacy backbone keyword directly.
model = dict(
    backbone=dict(mga_tmc_stages=mgfm_stages),
    cls_head=dict(num_classes=101))
load_from = (
    'https://download.openmmlab.com/mmaction/recognition/slowfast/'
    'slowfast_r50_4x16x1_256e_kinetics400_rgb/'
    'slowfast_r50_4x16x1_256e_kinetics400_rgb_20200704-bcde7ed7.pth')

# Data
dataset_type = 'VideoDataset'
data_root = '/mnt/data/UCF101/videos'
data_root_val = data_root
ann_file_train = '/mnt/data/UCF101/ucf101_train_split_1_videos.txt'
ann_file_val = '/mnt/data/UCF101/ucf101_val_split_1_videos.txt'
file_client_args = dict(io_backend='disk')

# Use 'ssim' for the original pairwise scores. Uniform sampling skips both files.
motion_metric = 'ssim'
if motion_metric == 'rgb_diff':
    motion_train = '/home/sbj/MG-SFNet/img_diff_ucf101_train_multiscale_rgb.json'
    motion_val = '/home/sbj/MG-SFNet/img_diff_ucf101_val_multiscale_rgb.json'
else:
    motion_train = '/home/sbj/MG-SFNet/img_diff_ucf101_train_multiscale.json'
    motion_val = '/home/sbj/MG-SFNet/img_diff_ucf101_val_multiscale.json'


def _sampling(motion_path, *, training, num_clips=1):
    options = dict(type='SampleFrames', num_clips=num_clips)
    if training:
        options.update(debug=True, debug_print_interval=2000)
    else:
        options.update(test_mode=True)
    if not use_mgas:
        return [
            dict(**options, clip_len=32, frame_interval=2,
                 sampling_strategy='uniform')
        ]

    return [
        dict(
            type='LoadMotionScore',
            motion_path=motion_path,
            motion_metric=motion_metric,
            align_rgb_frames=True,  # Raw frames and Decord can differ in length.
            global_step_key='step_8'),
        dict(
            **options,
            sampling_strategy='mgas',
            mgas_mode='legacy',  # Add interval scores and space Slow anchors.
            clip_len=4,
            mgas_u=0.5,
            global_weight=0.7,
            fast_frames_per_anchor=8,
            fast_local_step=2),
    ]


train_pipeline = [
    dict(type='DecordInit', **file_client_args),
    *_sampling(motion_train, training=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='RandomResizedCrop'),
    dict(type='Resize', scale=(224, 224), keep_ratio=False),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(
        type='PackActionInputs',
        algorithm_keys=('slow_frame_inds', 'fast_frame_inds',
                        'slow_frame_positions_in_fast', 'sampling_strategy'))
    if use_mgas else dict(type='PackActionInputs'),
]

val_pipeline = [
    dict(type='DecordInit', **file_client_args),
    *_sampling(motion_val, training=False),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs'),
]

# Data loaders
train_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_train,
        data_prefix=dict(video=data_root),
        pipeline=train_pipeline))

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
        test_mode=True))

# Evaluation and training loops
val_evaluator = [
    dict(type='AccMetric'),
    dict(
        type='PerClassAccMetric',
        label_file='/mnt/data/UCF101/annotations/classInd.txt'),
]

train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=20, val_begin=1, val_interval=2)
val_cfg = dict(type='ValLoop')

# Optimization
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=40, norm_type=2))

param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=20,
        eta_min=0,
        by_epoch=True,
        begin=0,
        end=20),
]

default_hooks = dict(
    checkpoint=dict(interval=4, max_keep_ckpts=3, save_best='acc/top1'),
    logger=dict(interval=100))
randomness = dict(seed=42, diff_rank_seed=True)
