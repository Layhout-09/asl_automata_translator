import numpy as np
from recognition.trajectory import TrajectoryLetterRecognizer, direction_symbol, quantize_trajectory


def test_direction_symbols_cover_eight_directions():
    got = [direction_symbol(dx, dy) for dx, dy in [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]]
    assert got == ["R", "UR", "U", "UL", "L", "DL", "D", "DR"]


def test_quantize_z_polyline():
    pts = np.array([[0, 0], [4, 0], [0, 4], [4, 4]], float)       # image y down
    dense = np.concatenate([np.linspace(a, b, 20) for a, b in zip(pts[:-1], pts[1:])])
    assert quantize_trajectory(dense, 0.9) == ["R", "DL", "R"]


def test_jitter_below_threshold_is_ignored():
    rng = np.random.default_rng(0)
    assert quantize_trajectory(rng.normal(0, 0.05, (40, 2)), 0.9) == []


def test_classify_letters_from_paths():
    rec = TrajectoryLetterRecognizer(["J", "Z"])
    zp = np.concatenate([np.linspace(a, b, 15) for a, b in zip([(0, 0), (4, 0), (0, 4)], [(4, 0), (0, 4), (4, 4)])])
    jp = np.concatenate([np.linspace(a, b, 15) for a, b in zip([(2, 0), (2, 4)], [(2, 4), (0, 6)])])
    assert rec.classify({"Z": zp, "J": zp}) == "Z"
    assert rec.classify({"Z": jp, "J": jp}) == "J"
    assert rec.classify({"Z": zp[:5], "J": zp[:5]}) is None
    # mirrored (left-dominant) signer draws the shape reflected in x
    mz = zp * np.array([-1, 1])
    assert rec.classify({"Z": mz, "J": mz}, mirror=True) == "Z"
