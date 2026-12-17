"""Örneklem dışı (walk-forward) portföy backtest motoru.

Kurallar (look-ahead / sızıntı önleme):
- t gününde yeniden dengelemede yalnızca t'den ÖNCEKİ `window` günlük getiriler kullanılır.
- Yeni ağırlıklar t+1 gününden itibaren uygulanır; aradaki günlerde ağırlıklar fiyat hareketiyle kayar (drift).
- İşlem maliyeti + kayma: her yeniden dengelemede devir (turnover) × (maliyet + kayma) getiriden düşülür.
"""
import numpy as np
import pandas as pd

from . import optimize


def target_weights(train, method, max_weight=0.4, risk_aversion=5.0, mu_shrink=0.5):
    n = train.shape[1]
    if method == "esit":
        return np.ones(n) / n
    if method == "minvar":
        return optimize.min_variance(optimize.shrunk_cov(train), max_weight)
    if method == "mincvar":
        return optimize.min_cvar(train, 0.95, max_weight)
    if method == "markowitz":
        # Ortalama getiri tahmini gürültülüdür: büyük-ortalamaya doğru daraltılır (James-Stein benzeri).
        mu = train.mean().values * 252
        mu = mu_shrink * mu + (1 - mu_shrink) * mu.mean()
        return optimize.mean_variance(mu, optimize.shrunk_cov(train) * 252, risk_aversion, max_weight)
    raise ValueError(method)


def run(returns, method, window=504, rebalance=21, cost_bps=10.0, slippage_bps=5.0, max_weight=0.4):
    """Döndürür: (net günlük log getiri Serisi, ağırlık geçmişi DataFrame, toplam devir Serisi)."""
    R = returns.values
    simple = np.expm1(R)
    n_days, n = R.shape
    tc = (cost_bps + slippage_bps) / 1e4
    w = np.zeros(n)
    out, hist, turns = [], [], []
    for t in range(window, n_days):
        if (t - window) % rebalance == 0:
            tgt = target_weights(returns.iloc[t - window:t], method, max_weight)
            turnover = float(np.abs(tgt - w).sum())
            w = tgt
            hist.append(pd.Series(w, index=returns.columns, name=returns.index[t]))
            turns.append((returns.index[t], turnover))
        else:
            turnover = 0.0
        gross = float(w @ simple[t])
        net = gross - turnover * tc
        out.append(np.log1p(net))
        w = w * (1 + simple[t]) / (1 + gross)  # ağırlık kayması
    idx = returns.index[window:]
    return (pd.Series(out, index=idx, name=method), pd.DataFrame(hist),
            pd.Series(dict(turns), name="devir"))


PERIODS = {
    "2018 kur şoku": ("2018-05-01", "2018-12-31"),
    "2020 pandemi": ("2020-02-01", "2020-06-30"),
    "2021-22 kur oynaklığı": ("2021-09-01", "2022-03-31"),
    "2023 sonrası": ("2023-01-01", "2100-01-01"),
}
