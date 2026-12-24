import numpy as np
from raileta.train import padding


def test_finite_sample_calibration():
    assert padding(np.zeros(4), np.ones(4), np.array([0, 2, 3, 10]), 0.2) == 9
    assert padding(np.zeros(4), np.ones(4), np.ones(4), 0.2) == 0
