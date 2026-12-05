"""Tests for the experimental L_n schedule and the one-step governor."""

import math

import pytest

from lphi import L_PHI, RATIO, govern, l_n


def test_l_10_rounds_to_reported_value():
    # 6.552 * (1 - 0.9**10) = 4.267458860... which rounds to 4.267459.
    exact = 6.552 * (1.0 - 0.9**10)
    assert l_n(10) == pytest.approx(exact)
    assert l_n(10) == pytest.approx(4.267459, abs=5e-7)
    assert f"{l_n(10):.6f}" == "4.267459"


def test_sequence_is_increasing_and_bounded_by_the_target():
    values = [l_n(n) for n in range(0, 41)]
    assert values[0] == pytest.approx(0.0)
    assert all(later > earlier for earlier, later in zip(values, values[1:]))
    assert all(value < L_PHI for value in values)


def test_sequence_approaches_l_phi():
    assert L_PHI == pytest.approx(6.552)
    assert RATIO == pytest.approx(0.9)
    assert l_n(200) == pytest.approx(L_PHI, abs=1e-8)
    # Far enough along, the contraction underflows and the term equals the limit.
    assert l_n(800) == pytest.approx(L_PHI)


def test_closed_form_for_custom_target_and_ratio():
    assert l_n(0, l_phi=3.0, ratio=0.5) == pytest.approx(0.0)
    assert l_n(2, l_phi=10.0, ratio=0.5) == pytest.approx(7.5)
    assert l_n(3) == pytest.approx(L_PHI * (1.0 - RATIO**3))


def test_l_n_rejects_bad_arguments():
    with pytest.raises(ValueError):
        l_n(-1)
    with pytest.raises(TypeError):
        l_n(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        l_n(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        l_n(1, ratio=1.0)
    with pytest.raises(ValueError):
        l_n(1, ratio=-0.1)
    with pytest.raises(ValueError):
        l_n(1, l_phi=math.nan)


def test_govern_steers_toward_the_target():
    assert govern(0.0, target=10.0, rate=0.25) == pytest.approx(2.5)
    assert govern(10.0, target=0.0, rate=0.5) == pytest.approx(5.0)
    assert govern(1.5, target=L_PHI, rate=1.0) == pytest.approx(L_PHI)
    assert govern(3.0, target=L_PHI, rate=0.0) == pytest.approx(3.0)
    # Default target is the experimental hypothesis; default rate closes 10%.
    assert govern(0.0) == pytest.approx(0.1 * L_PHI)


def test_govern_clamps_after_the_steer():
    assert govern(0.0, target=10.0, rate=1.0, lower=0.0, upper=4.0) == pytest.approx(4.0)
    assert govern(3.0, target=-5.0, rate=1.0, lower=1.0, upper=5.0) == pytest.approx(1.0)
    # A zero rate still applies the rails.
    assert govern(10.0, target=0.0, rate=0.0, lower=0.0, upper=4.0) == pytest.approx(4.0)
    assert govern(2.0, target=9.0, rate=0.5, lower=0.0) == pytest.approx(5.5)


def test_govern_is_deterministic_and_rejects_bad_controls():
    assert govern(1.25, target=6.0, rate=0.2, lower=-1.0, upper=8.0) == govern(
        1.25, target=6.0, rate=0.2, lower=-1.0, upper=8.0
    )
    with pytest.raises(ValueError):
        govern(0.0, rate=1.1)
    with pytest.raises(ValueError):
        govern(0.0, rate=-0.01)
    with pytest.raises(ValueError):
        govern(0.0, lower=2.0, upper=1.0)
    with pytest.raises(ValueError):
        govern(math.inf)
