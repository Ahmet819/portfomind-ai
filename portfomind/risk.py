"""Risk ölçütleri: volatilite, VaR, CVaR, Sharpe, maksimum düşüş, risk katkısı, Kupiec testi."""
import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def portfolio_returns(returns, weights):
    w = pd.Series(weights, index=returns.columns) if not isinstance(weights, pd.Series) else weights
    return returns @ w.reindex(returns.columns).fillna(0.0)


def annual_vol(r, periods=TRADING_DAYS):
    return float(r.std(ddof=1) * np.sqrt(periods))


def sharpe(r, rf_annual=0.0, periods=TRADING_DAYS):
    ex = r - rf_annual / periods
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")


def max_drawdown(r):
    wealth = np.exp(r.cumsum())
    return float((wealth / wealth.cummax() - 1).min())


def var_historical(r, alpha=0.95):
    return float(-np.quantile(r, 1 - alpha))


def cvar_historical(r, alpha=0.95):
    q = np.quantile(r, 1 - alpha)
    return float(-r[r <= q].mean())


def var_parametric(r, alpha=0.95):
    return float(-(r.mean() + stats.norm.ppf(1 - alpha) * r.std(ddof=1)))


def var_from_sigma(sigma, alpha=0.95, mu=0.0, dist="normal", nu=6):
    q = stats.norm.ppf(1 - alpha) if dist == "normal" else stats.t.ppf(1 - alpha, nu) * np.sqrt((nu - 2) / nu)
    return -(mu + q * sigma)


def var_monte_carlo(returns, weights, alpha=0.95, n_sims=20000, horizon=1, seed=0):
    """Çok değişkenli (bootstrap) Monte Carlo ile portföy VaR/CVaR."""
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, float)
    R = returns.values
    idx = rng.integers(0, len(R), size=(n_sims, horizon))
    sims = (R[idx] @ w).sum(axis=1)
    q = np.quantile(sims, 1 - alpha)
    return float(-q), float(-sims[sims <= q].mean())


def risk_contributions(cov, weights):
    """Her varlığın toplam portföy varyansına yüzde katkısı (Euler ayrıştırması)."""
    w = np.asarray(weights, float)
    cov = np.asarray(cov)
    port_var = w @ cov @ w
    return (w * (cov @ w)) / port_var


def kupiec_pof(violations, n, alpha=0.95):
    """Kupiec POF testi. Döndürür: (ihlal oranı, LR istatistiği, p-değeri)."""
    p = 1 - alpha
    x = int(violations)
    phat = x / n
    if x == 0:
        lr = -2 * (n * np.log(1 - p))
    elif x == n:
        lr = -2 * (n * np.log(p))
    else:
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - phat) - x * np.log(phat))
    return phat, float(lr), float(1 - stats.chi2.cdf(lr, 1))


def summary(returns, weights, alpha=0.95):
    pr = portfolio_returns(returns, weights)
    mc_var, mc_cvar = var_monte_carlo(returns, list(weights), alpha)
    rc = risk_contributions(returns.cov().values, list(weights))
    return {
        "yillik_volatilite": annual_vol(pr),
        "sharpe": sharpe(pr),
        "maks_dusus": max_drawdown(pr),
        "var_tarihsel_1g": var_historical(pr, alpha),
        "cvar_tarihsel_1g": cvar_historical(pr, alpha),
        "var_parametrik_1g": var_parametric(pr, alpha),
        "var_montecarlo_1g": mc_var,
        "cvar_montecarlo_1g": mc_cvar,
        "risk_katkisi": dict(zip(returns.columns, map(float, rc))),
        "guven_duzeyi": alpha,
    }


def christoffersen_ind(hits):
    """Christoffersen bağımsızlık testi: VaR ihlalleri kümeleniyor mu? (LR, p-değeri)"""
    h = np.asarray(hits, int)
    a, b = h[:-1], h[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    def ll(p, k0, k1):
        p = min(max(p, 1e-12), 1 - 1e-12)
        return k0 * np.log(1 - p) + k1 * np.log(p)
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(len(a), 1)
    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))
