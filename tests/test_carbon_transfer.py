"""Checks for the diagnostic in the 48-page project handoff."""
import numpy as np
import pandas as pd
import pytest

from scripts.carbon_transfer import compare_adjacent, compare_options, summarize


def test_adjacent_never_compares_across_plans():
    a = pd.DataFrame(dict(window="w", step=1, site=1, slot=range(16),
                          actual_kg=np.arange(16.), ci_kg=0., marginal_kg=np.arange(16.),
                          shadow_usd=-np.arange(16.)))
    b = a.assign(site=2, actual_kg=3.)
    data = pd.concat([a, b]).sample(frac=1, random_state=12)
    result = compare_adjacent(data).set_index("signal")
    assert (result.pairs == 30).all()
    assert (result.non_tied == 15).all()
    assert result.loc["ci_kg", "accuracy"] == .5
    assert result.loc["marginal_kg", "accuracy"] == 1.
    assert result.loc["shadow_usd", "accuracy"] == 0.
    with pytest.raises(ValueError):
        compare_adjacent(data.iloc[:-1])


def test_tied_estimate_and_missing_alternative():
    a = pd.DataFrame(dict(signal=[1., 1., 2.], truth=[4., 1., 5.]))
    assert compare_options(a, "truth", "signal") == (1.5, .5)
    with pytest.raises(ValueError):
        compare_options(a.assign(signal=np.nan), "truth", "signal")


def test_reject_incomplete_time_pairs():
    one = pd.DataFrame(dict(window=["a"], step=1, uid=2, site=1, delay=0))
    with pytest.raises(ValueError, match="probe pairs"):
        summarize(one, one, pd.DataFrame())

