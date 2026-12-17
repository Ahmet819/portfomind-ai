"""Gerçek veriyle geriye dönük testler. Çalıştırma: python backtest.py  (sonuçlar results/ klasörüne yazılır)
--demo ile internetsiz sentetik veriyle çalışır."""
import json
import sys
from pathlib import Path

import numpy as np

from portfomind import data, optimize, risk, volatility, regime, agent

TICKERS = ["XU100.IS", "USDTRY=X", "GC=F", "THYAO.IS", "GARAN.IS", "BIMAS.IS"]


def main(demo=False):
    prices = data.synthetic_prices() if demo else data.fetch_prices(TICKERS, start="2016-01-01")
    rets = data.log_returns(prices)
    n = rets.shape[1]
    ew = np.ones(n) / n
    pr = risk.portfolio_returns(rets, ew)
    out = {"veri": {"varliklar": list(rets.columns), "baslangic": str(rets.index[0].date()),
                    "bitis": str(rets.index[-1].date()), "gozlem": len(rets)}}

    bt = volatility.rolling_backtest(pr, window=500, refit_every=20)
    out["var_backtest_95"] = volatility.evaluate_backtest(bt, 0.95)

    res = {}
    for m in ("esit", "minvar", "mincvar"):
        r, _ = optimize.walk_forward(rets, m, window=500, rebalance=21)
        res[m] = {"yillik_volatilite": risk.annual_vol(r), "cvar_95_1g": risk.cvar_historical(r),
                  "maks_dusus": risk.max_drawdown(r), "sharpe": risk.sharpe(r)}
    out["orneklem_disi_optimizasyon"] = res

    df = regime.make_features(pr)
    _, sc = regime.train_and_evaluate(df)
    out["risk_rejimi_cv"] = sc

    a = agent.run_agent(rets.iloc[-750:], ew)
    out["ajan"] = {"kaynak": a["kaynak"], "dogrulama_gecti": a["dogrulama_gecti"]}

    Path("results").mkdir(exist_ok=True)
    Path("results/backtest_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main(demo="--demo" in sys.argv)
