import numpy as np
from core.types import HandFrame
from detection.features import (FRAME_DIM, HAND_FEATURE_DIM, frame_vector, hand_features, resample,
                                sequence_feature_dim, sequence_features, static_features, wrist_speed)
from tests.helpers import frame, hand, still


def test_dimensions():
    assert hand_features(hand().landmarks).shape == (HAND_FEATURE_DIM,)
    assert frame_vector(frame(0)).shape == (FRAME_DIM,)
    seq = [frame(i / 30) for i in range(10)]
    assert sequence_features(seq).shape == (sequence_feature_dim(),)


def test_translation_and_scale_invariance():
    h = hand().landmarks
    moved = h * 2.5 + np.array([0.3, -0.2, 0.1], dtype="float32")
    assert np.allclose(hand_features(h), hand_features(moved), atol=1e-4)


def test_left_hand_is_mirrored_to_right():
    r = hand(side="Right"); l = hand(side="Left")
    l.landmarks = r.landmarks * np.array([-1, 1, 1], dtype="float32") + np.array([1.0, 0, 0], dtype="float32")
    assert np.allclose(static_features(r), static_features(l), atol=1e-4)


def test_missing_second_hand_is_zero_with_flag():
    v = frame_vector(frame(0))
    assert v[-2] == 1 and v[-1] == 0
    assert np.allclose(v[HAND_FEATURE_DIM + 3: 2 * (HAND_FEATURE_DIM + 3)], 0)
    both = HandFrame(0, [hand(side="Right"), hand(0.2, 0.5, "Left")])
    assert frame_vector(both)[-2:].tolist() == [1, 1]


def test_wrist_speed_in_palm_units():
    a, b = frame(0.0, 0.5), frame(0.1, 0.51)        # moved 0.01 = 0.1 palm in 0.1 s
    assert abs(wrist_speed(a, b) - 1.0) < 0.05
    assert wrist_speed(None, b) == 0


def test_resample_length_and_endpoints():
    s = np.arange(10, dtype="float32").reshape(10, 1)
    r = resample(s, 4)
    assert r.shape == (4, 1) and r[0, 0] == 0 and r[-1, 0] == 9
    assert resample(s[:1], 4).shape == (4, 1)
