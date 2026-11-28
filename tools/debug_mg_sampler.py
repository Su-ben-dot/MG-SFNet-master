import mmengine
from mmengine.config import Config
from mmaction.utils import register_all_modules
from mmengine.registry import DATASETS

register_all_modules()


def main():
    # ------------------------------------------------
    # 1. load config
    # ------------------------------------------------
    cfg = Config.fromfile(
        '/home/sbj/mmaction2_MG/configs/recognition/slowfast/'
        'ucf101_slowfast_r50_8xb8-4x16x1-256e_kinetics400-rgb.py'
    )

    # ------------------------------------------------
    # 2. get dataset cfg (YOUR version uses pipeline)
    # ------------------------------------------------
    dataset_cfg = cfg.train_dataloader.dataset

    assert 'pipeline' in dataset_cfg, \
        'This debug script expects dataset_cfg.pipeline'

    pipeline = dataset_cfg.pipeline

    # ------------------------------------------------
    # 3. replace SampleFrames → HybridSampleFrames (MG)
    # ------------------------------------------------
    for p in pipeline:
        if p['type'] in ['SampleFrames', 'MGSampleFrames', 'HybridSampleFrames']:
            p.clear()
            p.update(dict(
                type='HybridSampleFrames',
                mode='mg',
                clip_len=16,
                frame_interval=1,
                num_clips=1,
                test_mode=False,
            ))

    dataset_cfg.pipeline = pipeline

    # ------------------------------------------------
    # 4. build dataset
    # ------------------------------------------------
    dataset = DATASETS.build(dataset_cfg)
    print(f'✔ Dataset built: {len(dataset)} samples\n')

    # ------------------------------------------------
    # 5. sanity check
    # ------------------------------------------------
    check_indices = [0, 1, 10, 100]

    for idx in check_indices:
        data = dataset[idx]

        frame_inds = data['inputs'].metainfo['frame_inds']
        img_diff = data['inputs'].metainfo.get('img_diff', None)

        print(f'===== Sample {idx} =====')
        print('frame_inds:', frame_inds.tolist())
        print('min:', frame_inds.min(), 'max:', frame_inds.max())

        if img_diff is None:
            print('❌ img_diff NOT found')
        else:
            print('✔ img_diff found, length:', len(img_diff))

        print()

    print('✔ MGSampler sanity check finished')


if __name__ == '__main__':
    main()
