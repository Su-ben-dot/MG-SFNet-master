# MG-SFNet R50 | Kinetics-400
_base_ = [
    '../../_base_/models/slowfast_r50.py',
    '../../_base_/default_runtime.py',
]

# Edit these switches before loading the config. Stages are res2 to res5.
use_mgas = False
use_mgfm = True
mgfm_stages = [0, 1, 1, 1] if use_mgfm else [0, 0, 0, 0]

# The benchmark scripts override the legacy backbone keyword directly.
model = dict(
    backbone=dict(mga_tmc_stages=mgfm_stages),
    cls_head=dict(num_classes=400))

# Data
dataset_type = 'VideoDataset'
data_root = '/mnt/data/Kinetics-400/compress/train_256'
data_root_val = '/mnt/data/Kinetics-400/compress/val_256'
ann_file_train = (
    '/mnt/data/Kinetics-400/compress/annotations/'
    'kinetics400_train_list_videos_clean.txt')
ann_file_val = (
    '/mnt/data/Kinetics-400/compress/annotations/'
    'kinetics400_val_list_videos_clean.txt')
ann_file_test = ann_file_val
file_client_args = dict(io_backend='disk')

# MGAS requires frame-aligned RGB scores. Uniform sampling skips both files.
motion_train = '/home/sbj/mmaction2_MG/img_diff_k400_train_multiscale_fullres.json'
motion_val = '/home/sbj/mmaction2_MG/img_diff_k400_val_multiscale_fullres.json'


def _sampling(motion_path, *, training, num_clips=1):
    options = dict(type='SampleFrames', num_clips=num_clips)
    if not training:
        options.update(test_mode=True)
    if not use_mgas:
        return [dict(**options, clip_len=32, frame_interval=2)]

    return [
        dict(
            type='LoadMotionScore',
            motion_path=motion_path,
            global_step_key='step_8'),
        dict(
            **options,
            sampling_strategy='mgas',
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
    dict(type='PackActionInputs'),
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

# Final evaluation reuses the labeled validation videos with 30 views.
test_pipeline = [
    dict(type='DecordInit', **file_client_args),
    *_sampling(motion_val, training=False, num_clips=10),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='ThreeCrop', crop_size=256),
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

test_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_test,
        data_prefix=dict(video=data_root_val),
        pipeline=test_pipeline,
        test_mode=True))

# Evaluation and training loops
val_evaluator = dict(type='AccMetric')
test_evaluator = val_evaluator

train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=256, val_begin=1, val_interval=5)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# Optimization
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.1, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=40, norm_type=2))

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=True,
        begin=0,
        end=34,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingLR',
        T_max=256,
        eta_min=0,
        by_epoch=True,
        begin=0,
        end=256),
]

default_hooks = dict(
    checkpoint=dict(interval=4, max_keep_ckpts=3),
    logger=dict(interval=100))
