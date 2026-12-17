import numpy as np
import pytest

from portfomind import backtest_engine as be, data, metrics, risk


@pytest.fixture(scope="module")
def rets():
    return data.log_returns(data.synthetic_prices(n=800, k=4, seed=1))


def test_no_look_ahead(rets):
    """Gelecekteki getirileri bozmak, o tarihten önceki backtest çıktısını değiştirmemeli."""
    cut = 650
    base, _, _ = be.run(rets, "minvar", window=300, rebalance=21)
    shocked = rets.copy()
    shocked.iloc[cut:] = shocked.iloc[cut:] * -5
    alt, _, _ = be.run(shocked, "minvar", window=300, rebalance=21)
    before = rets.index[cut - 1]
    np.testing.assert_allclose(base.loc[:before].values, alt.loc[:before].values)


def test_costs_reduce_returns(rets):
    a, _, _ = be.run(rets, "mincvar", window=300, cost_bps=0, slippage_bps=0)
    b, _, _ = be.run(rets, "mincvar", window=300, cost_bps=50, slippage_bps=0)
    assert b.sum() < a.sum()


def test_equal_weight_no_cost_matches_drifting_portfolio(rets):
    r, w, _ = be.run(rets, "esit", window=300, rebalance=10**9, cost_bps=0, slippage_bps=0)
    simple = np.expm1(rets.iloc[300:].values)
    wealth = (np.cumprod(1 + simple, axis=0) / 4).sum(axis=1)
    np.testing.assert_allclose(np.exp(r.cumsum().values), wealth, rtol=1e-9)


def test_metrics_signs(rets):
    r = risk.portfolio_returns(rets, np.ones(4) / 4)
    t = metrics.table(r)
    assert t["Maks. düşüş"] <= 0 and t["Yıllık volatilite"] > 0 and t["CVaR %95 (1g)"] > 0


def test_christoffersen_detects_clustering():
    clustered = np.r_[np.zeros(450), np.ones(25), np.zeros(25), np.zeros(500)]
    rng = np.random.default_rng(0)
    iid = (rng.random(1000) < 0.05).astype(int)
    assert risk.christoffersen_ind(clustered)[1] < 0.01
    assert risk.christoffersen_ind(iid)[1] > 0.01


def test_regime_models_and_explain(rets):
    from portfomind import regime
    pr = risk.portfolio_returns(rets, np.ones(4) / 4)
    df = regime.make_features(pr, extra=rets[["A0"]].rename(columns={"A0": "endeks"}))
    model, sc = regime.train_and_evaluate(df, n_splits=3)
    assert {"naif_f1", "xgboost_v1_f1", "xgboost_v2_f1"} <= set(sc)
    pred, s = regime.explain(model, df.drop(columns="hedef_vol").iloc[[-1]])
    assert pred in (0, 1, 2) and len(s) == len(model.feature_names_)
