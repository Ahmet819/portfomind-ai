import numpy as np
import pytest

from portfomind import data, risk, optimize, agent, volatility


@pytest.fixture(scope="module")
def rets():
    return data.log_returns(data.synthetic_prices(n=900, k=4))


def test_var_cvar_ordering(rets):
    pr = risk.portfolio_returns(rets, np.ones(4) / 4)
    assert risk.cvar_historical(pr) >= risk.var_historical(pr) > 0


def test_risk_contributions_sum_to_one(rets):
    rc = risk.risk_contributions(rets.cov().values, [0.1, 0.2, 0.3, 0.4])
    assert abs(rc.sum() - 1) < 1e-9


def test_kupiec_exact_rate_not_rejected():
    _, _, p = risk.kupiec_pof(50, 1000, 0.95)
    assert p > 0.9


def test_optimizers_valid_weights(rets):
    for w in (optimize.min_variance(optimize.shrunk_cov(rets)), optimize.min_cvar(rets)):
        assert abs(w.sum() - 1) < 1e-6 and (w >= -1e-9).all() and (w <= 0.4 + 1e-6).all()


def test_minvar_not_worse_than_equal_in_sample(rets):
    cov = optimize.shrunk_cov(rets)
    w = optimize.min_variance(cov, max_weight=1.0)
    ew = np.ones(4) / 4
    assert w @ cov @ w <= ew @ cov @ ew + 1e-12


def test_agent_report_verified(rets):
    out = agent.run_agent(rets, np.ones(4) / 4, use_llm=False)
    assert out["dogrulama_gecti"], out["uyusmayan"]


def test_verifier_rejects_invented_number(rets):
    tb = agent.Toolbox(rets, np.ones(4) / 4)
    tb.risk_summary()
    ok, bad = agent.verify_report("Portföy riski %37.77 ve beklenen getiri %123.45.", tb.log)
    assert not ok and bad


def test_garch_forecast_positive(rets):
    sig, _ = volatility.forecast_sigma(risk.portfolio_returns(rets, np.ones(4) / 4))
    assert 0 < sig < 0.2


def test_fetch_prices_with_fake_yfinance(monkeypatch):
    """Ağ olmadan veri katmanını sınar: bir sembol ilk denemede boş döner, yeniden denemede gelir."""
    import sys, types
    import pandas as pd
    calls = {}
    idx = pd.bdate_range("2020-01-01", periods=400)

    def download(t, **kw):
        calls[t] = calls.get(t, 0) + 1
        if t == "B" and calls[t] == 1:
            return pd.DataFrame()
        base = {"A": 10.0, "B": 20.0, "GC=F": 1500.0, "USDTRY=X": 30.0}[t]
        return pd.DataFrame({"Close": base * np.exp(np.linspace(0, 0.1, len(idx)))}, index=idx)

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))
    monkeypatch.setattr("time.sleep", lambda s: None)
    df = data.fetch_prices(["A", "B", "GC=F"])
    assert list(df.columns) == ["A", "B", "GC=F"] and len(df) == 400 and calls["B"] == 2
    assert abs(df["GC=F"].iloc[0] - 1500 * 30) < 1e-6
