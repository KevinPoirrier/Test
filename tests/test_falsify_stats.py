"""Tests for the demo's mapping, sign-flip test, and Holm adjustment.

These tests do not fit a neural net. They check the arithmetic the report
uses so a printed p-value is the quantity defined in the script.
"""

import math

import numpy as np
import pytest

from falsify_demo import (
    HYPOTHESIS_T,
    T_GRID,
    Task,
    alpha_from_t,
    holm_adjust,
    paired_signflip_pvalue,
    render_report,
    summarize_losses,
)


def test_hypothesis_is_on_the_grid_and_alpha_is_exp_minus_t():
    assert HYPOTHESIS_T in T_GRID
    assert HYPOTHESIS_T == pytest.approx(6.552)
    assert alpha_from_t(0.0) == pytest.approx(1.0)
    assert alpha_from_t(6.552) == pytest.approx(math.exp(-6.552))
    assert alpha_from_t(8.0) < alpha_from_t(6.552) < alpha_from_t(4.0)


def test_signflip_known_small_cases():
    # Three equal positive differences: only the all-plus and all-minus
    # assignments match the observed absolute sum. p = 2/8.
    assert paired_signflip_pvalue(np.array([1.0, 1.0, 1.0])) == pytest.approx(0.25)
    # Two opposite differences cancel. Every sign pattern has absolute sum 0.
    assert paired_signflip_pvalue(np.array([1.0, -1.0])) == pytest.approx(1.0)
    assert paired_signflip_pvalue(np.zeros(4)) == pytest.approx(1.0)
    # |1+1+0| = 2. Flipping the zero does nothing, so 4 of 8 patterns tie.
    assert paired_signflip_pvalue(np.array([1.0, 1.0, 0.0])) == pytest.approx(0.5)


def test_signflip_rejects_bad_input():
    with pytest.raises(ValueError):
        paired_signflip_pvalue(np.array([]))
    with pytest.raises(ValueError):
        paired_signflip_pvalue(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        paired_signflip_pvalue(np.array([1.0, math.nan]))
    with pytest.raises(ValueError):
        paired_signflip_pvalue(np.ones(17))


def test_holm_textbook_adjustment():
    # Sorted p: 0.01, 0.03, 0.04 with m = 3.
    # Scaled: 0.03, 0.06, 0.04, then monotonicity lifts the last to 0.06.
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.6, 0.7]) == pytest.approx([1.0, 1.0])
    assert holm_adjust([]) == []


def test_holm_rejects_invalid_p_values():
    with pytest.raises(ValueError):
        holm_adjust([-0.01])
    with pytest.raises(ValueError):
        holm_adjust([1.2])
    with pytest.raises(ValueError):
        holm_adjust([math.nan])


def test_summary_holm_when_reference_is_worse_on_every_seed():
    # Three seeds, identical rows. Reference column T=6.552 is worst.
    # Both contrasts are three equal positive differences, so raw p = 0.25.
    # Holm m = 2 lifts both adjusted p-values to 0.5.
    grid = (0.0, 1.0, 6.552)
    losses = np.tile([0.2, 0.4, 1.2], (3, 1))
    summary = summarize_losses(losses, grid, reference=6.552)
    assert summary["best_t"] == pytest.approx(0.0)
    assert summary["mean_delta_vs_best"] == pytest.approx(1.0)
    assert summary["raw_p"][0] == pytest.approx(0.25)
    assert summary["raw_p"][1] == pytest.approx(0.25)
    assert summary["raw_p"][2] is None
    assert summary["holm_p"][0] == pytest.approx(0.5)
    assert summary["holm_p"][1] == pytest.approx(0.5)
    assert summary["holm_p"][2] is None


def test_report_identifies_itself_as_an_illustrative_rerun():
    losses = np.tile(np.linspace(0.2, 0.5, len(T_GRID)), (4, 1))
    task = Task(
        name="digits",
        hidden_layer_sizes=(4,),
        train_size=8,
        max_iter=10,
        note="synthetic rows for the report test",
    )
    result = {
        "task": task,
        "n_samples": 12,
        "n_features": 4,
        "n_classes": 2,
        "n_test": 4,
        "n_fits": len(T_GRID) * 4,
        "n_capped_by_t": np.zeros(len(T_GRID), dtype=int),
        "summary": summarize_losses(losses),
    }
    text = render_report([result], elapsed_s=0.2)
    assert "NOT the original private experiment" in text
    assert "may differ from the author's report" in text
    assert "4.267459" in text
    assert "experimental target" in text


def test_summary_when_reference_has_the_lowest_mean():
    grid = (0.0, 4.0, 6.552)
    losses = np.tile([1.0, 0.5, 0.1], (4, 1))
    summary = summarize_losses(losses, grid, reference=6.552)
    assert summary["best_index"] == 2
    assert summary["mean_delta_vs_best"] == pytest.approx(0.0)
    assert summary["holm_p"][2] is None
    # The other two contrasts are real members of the family.
    assert summary["holm_p"][0] is not None
    assert 0.0 < summary["holm_p"][0] <= 1.0
