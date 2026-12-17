"""Portföy optimizasyonu: Markowitz (ortalama-varyans), minimum varyans, CVaR minimizasyonu."""
import cvxpy as cp
import numpy as np
from sklearn.covariance import LedoitWolf


def shrunk_cov(returns):
    return LedoitWolf().fit(returns.values).covariance_


def min_variance(cov, max_weight=0.4):
    n = cov.shape[0]
    w = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), [cp.sum(w) == 1, w >= 0, w <= max_weight])
    prob.solve()
    return np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()


def mean_variance(mu, cov, risk_aversion=5.0, max_weight=0.4):
    n = len(mu)
    w = cp.Variable(n)
    obj = cp.Maximize(mu @ w - risk_aversion / 2 * cp.quad_form(w, cp.psd_wrap(cov)))
    cp.Problem(obj, [cp.sum(w) == 1, w >= 0, w <= max_weight]).solve()
    x = np.clip(w.value, 0, None)
    return x / x.sum()


def min_cvar(returns, alpha=0.95, max_weight=0.4):
    """Rockafellar-Uryasev doğrusal programlama ile CVaR minimizasyonu."""
    R = returns.values
    T, n = R.shape
    w, z, u = cp.Variable(n), cp.Variable(), cp.Variable(T)
    cons = [cp.sum(w) == 1, w >= 0, w <= max_weight, u >= 0, u >= -R @ w - z]
    cp.Problem(cp.Minimize(z + cp.sum(u) / ((1 - alpha) * T)), cons).solve()
    x = np.clip(w.value, 0, None)
    return x / x.sum()


def efficient_frontier(mu, cov, points=20, max_weight=0.4):
    n = len(mu)
    lo, hi = float(min(mu)), float(max(mu))
    out = []
    for target in np.linspace(lo, hi, points):
        w = cp.Variable(n)
        p = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))),
                       [cp.sum(w) == 1, w >= 0, w <= max_weight, mu @ w >= target])
        p.solve()
        if w.value is not None:
            x = np.clip(w.value, 0, None)
            out.append((float(np.sqrt(x @ cov @ x)), float(mu @ x)))
    return out


def walk_forward(returns, method="minvar", window=500, rebalance=21, max_weight=0.4):
    """Örneklem dışı test: her yeniden dengelemede yalnız geçmiş veriyle ağırlık hesaplanır."""
    import pandas as pd
    rets, weights = [], []
    for start in range(window, len(returns), rebalance):
        train = returns.iloc[start - window:start]
        test = returns.iloc[start:start + rebalance]
        if method == "minvar":
            w = min_variance(shrunk_cov(train), max_weight)
        elif method == "mincvar":
            w = min_cvar(train, max_weight=max_weight)
        else:
            w = np.ones(returns.shape[1]) / returns.shape[1]
        rets.append(test @ w)
        weights.append(w)
    return pd.concat(rets), np.array(weights)
