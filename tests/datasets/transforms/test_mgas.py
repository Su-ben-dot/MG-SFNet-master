import json

import numpy as np
import pytest

from mmaction.datasets.transforms.loading import LoadMotionScore, SampleFrames


def test_ssim_pair_alignment(tmp_path):
    path = tmp_path / 'scores.json'
    path.write_text(json.dumps({
        'clip': {'step_1': [0.1, 0.2, 0.3], 'step_8': [0.2, 0.8]}
    }))
    with pytest.raises(ValueError):
        LoadMotionScore(str(path))
    load = LoadMotionScore(str(path), motion_metric='ssim')
    result = load(dict(filename='clip.avi', total_frames=4))
    np.testing.assert_allclose(result['local_motion'], [0.1, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(result['global_motion'], [0.2, 0.4, 0.6, 0.8])


def test_raw_frames_to_video(tmp_path):
    path = tmp_path / 'scores.json'
    path.write_text(json.dumps({
        'clip': {'step_1': list(range(10)), 'step_8': [0] * 8 + [2, 4]}
    }))
    data = dict(filename='clip.avi', total_frames=11)
    with pytest.raises(ValueError):
        LoadMotionScore(str(path))(data.copy())
    load = LoadMotionScore(str(path), align_rgb_frames=True)
    result = load(data)
    assert len(result['local_motion']) == 11
    np.testing.assert_allclose(result['global_motion'], [0] * 8 + [2, 3, 4])


@pytest.mark.parametrize('length', [1, 14, 22, 59, 60, 100])
def test_legacy_anchors(length):
    sampler = SampleFrames(
        clip_len=4, test_mode=True, sampling_strategy='mgas', mgas_mode='legacy')
    scores = np.zeros(length)
    scores[-1] = 100
    result = sampler(dict(
        start_index=1, total_frames=length,
        local_motion=scores, global_motion=scores))
    fast = result['frame_inds']
    assert len(fast) == 32
    assert 1 <= min(fast) <= max(fast) <= length
    np.testing.assert_array_equal(result['slow_frame_inds'], fast[4::8])
    if length >= 60:
        assert len(set(fast)) == 32
        assert min(np.diff(result['slow_frame_inds'])) >= 15

