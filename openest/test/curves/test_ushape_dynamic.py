import numpy as np
import pytest

from openest.curves import ushape_numeric
from openest.curves.basic import UnivariateCurve


class DippingCurve(UnivariateCurve):
    """Falls towards 20 C from both sides, but dips again below freezing."""
    def __init__(self):
        super(DippingCurve, self).__init__([-np.inf, np.inf])

    def __call__(self, xs):
        xs = np.asarray(xs, dtype=float)
        return np.where(xs < 0, 8 + .3 * xs, .02 * (xs - 20)**2)


def identity(xs):
    return xs


@pytest.mark.parametrize("coldest", [-15., -60.])
def test_dynamic_curve_fills_between_days(coldest):
    """The peak near 0 C should count even if no day falls on it."""
    curve = DippingCurve()
    tas = np.array([25., coldest, -10., 30., 5.])
    ucurve = ushape_numeric.UShapedDynamicCurve(curve, 20, identity, curve, numfills=500)

    grid = np.linspace(tas.min(), tas.max(), 5000)
    dense = ushape_numeric.UShapedCurve(curve, 20, identity, fillxxs=grid, fillyys=curve(grid))
    np.testing.assert_allclose(ucurve(tas), dense(tas), atol=.1)
    np.testing.assert_allclose(ucurve(tas)[1:3], 8, atol=.1)


@pytest.mark.parametrize("ordered", [True, False])
def test_clipping_agrees_across_orderings(ordered):
    """The marginal is the temperature, so results show where it was evaluated."""
    tas = np.array([22., 30., -5., -10., 5., 12., -1., -20.])
    curve = DippingCurve()

    def clipped_marginal(order):
        ucurve = ushape_numeric.UShapedCurve(curve, 20, identity, ordered=order)
        return ushape_numeric.UShapedClipping(ucurve, identity, 20, identity, ordered=order)(tas)

    expected = clipped_marginal('maintain')[np.argsort(tas)]
    results = clipped_marginal(ordered)
    if not ordered:
        n_below = np.sum(tas < 20)
        results = np.concatenate((results[:n_below][::-1], results[n_below:]))
    np.testing.assert_equal(results, expected)
    np.testing.assert_equal(expected, [-1, -1, -1, -1, 5, 12, 22, 30])
