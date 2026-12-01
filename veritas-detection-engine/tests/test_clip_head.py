import numpy as np

from src.vision.clip_detector import l2_normalize, score_features


def test_score_is_probability_and_monotonic():
    head = {
        "mean": np.zeros(4),
        "std": np.ones(4),
        "coef": np.array([[1.0, 0, 0, 0]]),
        "intercept": np.array([0.0]),
    }
    lo = score_features(np.array([[-1.0, 0, 0, 0]]), head)[0]
    hi = score_features(np.array([[1.0, 0, 0, 0]]), head)[0]
    assert 0 < lo < 0.5 < hi < 1


def test_l2_normalize_unit_length():
    n = l2_normalize(np.random.rand(3, 8))
    assert np.allclose(np.linalg.norm(n, axis=1), 1)