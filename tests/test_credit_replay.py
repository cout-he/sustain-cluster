"""Check the offline conditional-moment estimator and disagreement summary."""
import numpy as np
import pandas as pd
import pytest
import torch

from scripts.summarize_credit_replay import conditional_moments, disagreement_pairs, influence, ranking


def test_moments_agree_with_autograd():
    q = torch.tensor([.1, .3, .6], dtype=torch.double)
    cost = torch.tensor([2., 3., 8.], dtype=torch.double)
    proxy = torch.tensor([.5, 4., 7.], dtype=torch.double)
    logits = q.log().requires_grad_()
    advantage = q @ cost - cost
    proxy_adv = q @ proxy - proxy
    probs = logits.softmax(0)
    # Exact Tucker ICML 2018 control variate: E_q[log pi * proxy_adv] - log pi * proxy_adv
    correction = (q * logits.log_softmax(0) * proxy_adv).sum() - logits.log_softmax(0) * proxy_adv
    base = logits.log_softmax(0) * advantage
    def grads(values):
        return torch.stack([torch.autograd.grad(v, logits, retain_graph=True)[0] for v in values])
    raw, corrected = grads(base), grads(base + correction)
    torch.testing.assert_close(q @ raw, q @ corrected)
    result = conditional_moments(q, cost, proxy)
    for name, g in (("base_var", raw), ("cv_var", corrected)):
        assert result[name] == pytest.approx(float(q @ ((g - q @ g)**2).sum(1)))


def test_oracle_noop_reversed_and_offsets():
    q = np.array([.25, .75])
    cost = np.array([2., 6.])
    base = conditional_moments(q, cost, [1., 1.])
    exact = conditional_moments(q, cost + 200., cost)
    reverse = conditional_moments(q, cost, -cost)
    assert exact["cv_var"] == pytest.approx(0.)
    assert exact["proxy_error_sq"] == pytest.approx(0.)
    assert base["cv_var"] == base["base_var"] > 0
    assert reverse["cv_var"] == pytest.approx(4 * base["base_var"])
    assert reverse["grad_dot"] < 0
    with pytest.raises(ValueError):
        conditional_moments(q / 2, cost, cost)
    with pytest.raises(ValueError):
        conditional_moments(q, cost, [1., np.nan])


def test_influence_uses_full_key_and_matches_ties():
    assert ranking([2., 6.], [3., 3.]) == dict(regret=2., hit=.5)
    df = pd.DataFrame([dict(window=w, step=s, uid=1, sample="uniform", target="system_kg",
                            signal=signal, regret=value)
                       for w, s, gap in [("a", 8, 5.), ("a", 20, -2.), ("b", 8, -1.)]
                       for signal, value in [("fixed_kg", 5. + gap), ("marginal_kg", 5.)]])
    g = influence(df)
    assert list(g.without_task) == [-3., 4., 3.]
    assert list(g.without_window) == [-1., -1., 3.]


def test_disagreement_sign_ledger_and_pairing():
    df = pd.DataFrame(dict(window="train", ordinal=2, step=8, uid=9, population=7,
                           rule=["shadow", "nominal"], site=[1, 4], inputs_sha256="same",
                           nominal_usd=[2., 1.], sp_usd=[.5, 1.], duration_min=30,
                           adjusted_usd=[109., 101.], raw_usd=[108., 100.],
                           operating_usd=[98., 100.], tx_usd=0., work_term_usd=1.,
                           soc_term_usd=0., own_sla=0, other_sla=[1, 0], Finished_Tasks=5,
                           Remaining_Backlog_IT_MWh=0., Battery_Final_Stored_kWh=50.,
                           Thermal_Violation_Count=0, Total_CO2_t=[.3, .31]))
    result = disagreement_pairs(df).iloc[0]
    assert result.adjusted_usd == 8
    assert result.co2_kg == pytest.approx(-10.)
    with pytest.raises(ValueError):
        disagreement_pairs(df.assign(inputs_sha256=["x", "y"]))
    with pytest.raises(AssertionError):
        disagreement_pairs(df.assign(other_sla=0))
