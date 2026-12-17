"""Senaryo bazlı stres testleri: tarihsel dönemler ve sentetik şoklar."""
import numpy as np
import pandas as pd

HISTORICAL = {
    "2018 kur şoku": ("2018-07-15", "2018-09-15"),
    "2020 pandemi": ("2020-02-15", "2020-04-15"),
    "2021 Aralık kur oynaklığı": ("2021-11-15", "2022-01-15"),
}


def historical_scenarios(returns, weights, scenarios=HISTORICAL):
    w = np.asarray(weights, float)
    out = {}
    for name, (a, b) in scenarios.items():
        seg = returns.loc[a:b]
        if len(seg) > 5:
            pr = seg.values @ w
            wealth = np.exp(np.cumsum(pr))
            out[name] = {"toplam_getiri": float(wealth[-1] - 1),
                         "maks_dusus": float((wealth / np.maximum.accumulate(wealth) - 1).min())}
    return out


def shock_scenario(returns, weights, vol_mult=2.0, corr_to=0.8, alpha=0.95, n=20000, seed=0):
    """Volatiliteyi çarpar ve korelasyonları 'corr_to'ya yaklaştırır; çok değişkenli normal ile VaR/CVaR."""
    rng = np.random.default_rng(seed)
    sd = returns.std().values * vol_mult
    C = returns.corr().values
    C = (1 - 0.5) * C + 0.5 * np.full_like(C, corr_to)
    np.fill_diagonal(C, 1.0)
    cov = np.outer(sd, sd) * C
    sims = rng.multivariate_normal(returns.mean().values, cov, size=n) @ np.asarray(weights, float)
    q = np.quantile(sims, 1 - alpha)
    return {"var_1g": float(-q), "cvar_1g": float(-sims[sims <= q].mean()), "vol_carpani": vol_mult, "korelasyon": corr_to}
