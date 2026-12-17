"""Performans ölçütleri (günlük log getiriler üzerinden)."""
import numpy as np
import pandas as pd

P = 252


def cagr(r, periods=P):
    years = len(r) / periods
    return float(np.exp(r.sum()) ** (1 / years) - 1) if years > 0 else float("nan")


def ann_vol(r, periods=P):
    return float(r.std(ddof=1) * np.sqrt(periods))


def sharpe(r, rf_annual=0.0, periods=P):
    ex = r - rf_annual / periods
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")


def sortino(r, rf_annual=0.0, periods=P):
    ex = r - rf_annual / periods
    dd = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    return float(ex.mean() / dd * np.sqrt(periods)) if dd > 0 else float("nan")


def max_drawdown(r):
    w = np.exp(r.cumsum())
    return float((w / w.cummax() - 1).min())


def cvar(r, alpha=0.95):
    q = np.quantile(r, 1 - alpha)
    return float(-r[r <= q].mean())


def table(r, rf_annual=0.0):
    return {"CAGR": cagr(r), "Yıllık volatilite": ann_vol(r), "Sharpe": sharpe(r, rf_annual),
            "Sortino": sortino(r, rf_annual), "Maks. düşüş": max_drawdown(r), "CVaR %95 (1g)": cvar(r)}
