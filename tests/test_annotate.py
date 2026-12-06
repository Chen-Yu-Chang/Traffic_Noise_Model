"""The annotated frame keeps its size and actually changes pixels."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from noise_monitor.annotate import annotate  # noqa: E402
from noise_monitor.detector import Detection  # noqa: E402


def test_annotate_draws_on_a_copy():
    img = np.zeros((480, 848, 3), np.uint8)
    dets = [Detection(7, "bus", 0.8, (100, 100, 300, 250))]
    out = annotate(img, dets, 1_700_000_000.0, line_u=424, counted={7}, status="test")
    assert out.shape == img.shape
    assert out.any() and not img.any()   # original untouched
