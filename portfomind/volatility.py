"""GARCH / GJR-GARCH volatilite tahmini ve geriye dönük test."""
import numpy as np
import pandas as pd
from arch import arch_model

from .risk import var_from_sigma, kupiec_pof


def fit_garch(r, gjr=True, dist="t"):
    am = arch_model(100 * r, vol="GARCH", p=1, o=1 if gjr else 0, q=1, dist=dist, mean="Constant")
    return am.fit(disp="off")


def forecast_sigma(r, gjr=True):
    res = fit_garch(r, gjr)
    f = res.forecast(horizon=1, reindex=False)
    return float(np.sqrt(f.variance.values[-1, 0]) / 100), res


def rolling_backtest(r, window=500, refit_every=20, alpha=0.95, gjr=True):
    """Kayan pencere ile 1 adım ileri sigma tahmini; GARCH ve tarihsel (window std) karşılaştırması.
    Döndürür: DataFrame [gercek, sigma_garch, sigma_tarihsel, var_garch, var_tarihsel]."""
    r = r.dropna()
    out = []
    res = None
    for i in range(window, len(r)):
        train = r.iloc[i - window:i]
        if res is None or (i - window) % refit_every == 0:
            res = fit_garch(train, gjr)
            params = res.params
        # parametreleri sabit tutup yeni veriyle filtrele
        am = arch_model(100 * train, vol="GARCH", p=1, o=1 if gjr else 0, q=1, dist="t", mean="Constant")
        f = am.fix(params).forecast(horizon=1, reindex=False)
        s_g = float(np.sqrt(f.variance.values[-1, 0]) / 100)
        mu = float(params["mu"]) / 100
        nu = float(params["nu"])
        s_h = float(train.std(ddof=1))
        out.append({
            "tarih": r.index[i], "gercek": float(r.iloc[i]),
            "sigma_garch": s_g, "sigma_tarihsel": s_h,
            "var_garch": float(var_from_sigma(s_g, alpha, mu, "t", nu)),
            "var_tarihsel": float(-np.quantile(train, 1 - alpha)),
        })
    return pd.DataFrame(out).set_index("tarih")


def qlike(realized_sq, sigma):
    s2 = np.asarray(sigma) ** 2
    rs = np.maximum(np.asarray(realized_sq), 1e-12)
    return float(np.mean(rs / s2 - np.log(rs / s2) - 1))


def evaluate_backtest(bt, alpha=0.95):
    n = len(bt)
    res = {"gozlem": n}
    for m in ("garch", "tarihsel"):
        viol = int((bt["gercek"] < -bt[f"var_{m}"]).sum())
        rate, lr, p = kupiec_pof(viol, n, alpha)
        res[m] = {
            "ihlal": viol, "ihlal_orani": rate, "kupiec_p": p,
            "qlike": qlike(bt["gercek"] ** 2, bt[f"sigma_{m}"]),
            "rmse_vol": float(np.sqrt(np.mean((bt["gercek"].abs() - bt[f"sigma_{m}"]) ** 2))),
        }
    return res
