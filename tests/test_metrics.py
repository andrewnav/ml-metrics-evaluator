import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import math
from src.metrics import accuracy, precision, sensitivity, specificity, f1_score

def almost_equal(a, b, tol=1e-9):
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol

def test_basic_metrics():
    vp, vn, fp, fn = 50, 35, 5, 10
    assert almost_equal(accuracy(vp, vn, fp, fn), (vp + vn) / (vp + vn + fp + fn))
    assert almost_equal(precision(vp, fp), vp / (vp + fp))
    assert almost_equal(sensitivity(vp, fn), vp / (vp + fn))
    assert almost_equal(specificity(vn, fp), vn / (vn + fp))
    # F1 manual
    p = vp / (vp + fp)
    r = vp / (vp + fn)
    expected_f1 = 2 * p * r / (p + r)
    assert almost_equal(f1_score(vp, fp, fn), expected_f1)
