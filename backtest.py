"""Gerçek veriyle geriye dönük testler.

Çalıştırma:  python backtest.py          (Yahoo Finance, internet gerekir)
             python backtest.py --demo   (sentetik veri, internetsiz)
Çıktılar:    results/backtest_results.json, results/*.png, BACKTEST.md
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from portfomind import agent, backtest_engine as be, data, metrics, regime, risk, volatility

TICKERS = ["XU100.IS", "USDTRY=X", "GC=F", "THYAO.IS", "GARAN.IS", "BIMAS.IS", "TUPRS.IS"]
NAMES = {"XU100.IS": "BIST100", "USDTRY=X": "USD/TRY", "GC=F": "Altın (TL)", "THYAO.IS": "THYAO",
         "GARAN.IS": "GARAN", "BIMAS.IS": "BIMAS", "TUPRS.IS": "TUPRS"}
METHODS = {"esit": "Eşit ağırlık (benchmark)", "minvar": "Minimum varyans", "mincvar": "Minimum CVaR",
           "markowitz": "Markowitz (ort.-varyans)"}
CFG = dict(window=504, rebalance=21, cost_bps=10.0, slippage_bps=5.0, max_weight=0.4)
OUT = Path("results")


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"%{100*x:.2f}"


def main(demo=False):
    OUT.mkdir(exist_ok=True)
    prices = data.synthetic_prices(n=2200, k=6) if demo else data.fetch_prices(TICKERS, start="2016-01-01")
    rets = data.log_returns(prices)
    # USD bazı için kur getirisi ve ABD 13 haftalık hazine bonosu faizi (yıllık, ondalık)
    if demo:
        fx = pd.Series(0.0004, index=rets.index)
        rf_usd = pd.Series(0.02, index=rets.index)
    else:
        fx = np.log(data.fetch_series("USDTRY=X")).diff().reindex(rets.index).fillna(0.0)
        rf_usd = (data.fetch_series("^IRX") / 100).reindex(rets.index).ffill().bfill()
    res = {"olusturma": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "demo": demo,
           "veri": {"varliklar": list(rets.columns), "baslangic": str(rets.index[0].date()),
                    "bitis": str(rets.index[-1].date()), "gun": len(rets)},
           "ayarlar": CFG}

    # 1) Örneklem dışı portföy testi
    series, weights = {}, {}
    for m in METHODS:
        r, w, turn = be.run(rets, m, **CFG)
        series[m], weights[m] = r, w
        res.setdefault("portfoy", {})[m] = {**metrics.table(r), "ort_aylik_devir": float(turn.mean())}
    usd = {}
    for m, r in series.items():
        ru = r - fx.reindex(r.index)
        rf_m = float(rf_usd.reindex(r.index).mean())
        usd[m] = {**metrics.table(ru, rf_annual=rf_m), "rf_ort": rf_m}
    res["portfoy_usd"] = usd
    res["usd_tut_tl_cagr"] = metrics.cagr(fx.iloc[CFG["window"]:])
    res["portfoy_brut_esit"] = metrics.table(be.run(rets, "esit", **{**CFG, "cost_bps": 0, "slippage_bps": 0})[0])

    per = {}
    for name, (a, b) in be.PERIODS.items():
        seg = {m: s.loc[a:b] for m, s in series.items()}
        if len(seg["esit"]) > 20:
            per[name] = {m: {"getiri": float(np.expm1(x.sum())), "maks_dusus": metrics.max_drawdown(x),
                             "volatilite": metrics.ann_vol(x)} for m, x in seg.items()}
    res["donemler"] = per

    # 2) VaR / CVaR geriye dönük testi (eşit ağırlıklı portföy, günlük, 1 adım ileri)
    ew = np.ones(rets.shape[1]) / rets.shape[1]
    pr = risk.portfolio_returns(rets, ew)
    bt = volatility.rolling_backtest(pr, window=500, refit_every=20, alpha=0.95)
    res["var_backtest_95"] = volatility.evaluate_backtest(bt, 0.95)

    # 3) ML risk rejimi (zaman serisi CV, boşluklu)
    extra = pd.DataFrame({"usdtry": fx, "endeks": rets.iloc[:, 0]}, index=rets.index)
    df = regime.make_features(pr, extra=extra)
    _, sc = regime.train_and_evaluate(df)
    res["risk_rejimi_cv"] = sc

    # 4) Ajan doğrulama
    a = agent.run_agent(rets.iloc[-750:], ew, use_llm=False)
    res["ajan"] = {"kaynak": a["kaynak"], "dogrulama_gecti": a["dogrulama_gecti"]}

    (OUT / "backtest_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))

    # Grafikler
    fig, ax = plt.subplots(figsize=(10, 5))
    for m, s in series.items():
        ax.plot(np.exp(s.cumsum()), label=METHODS[m])
    ax.set_title("Örneklem dışı birikimli değer (net, TL)"); ax.set_yscale("log"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "equity.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for m, s in series.items():
        wlt = np.exp(s.cumsum()); ax.plot(wlt / wlt.cummax() - 1, label=METHODS[m])
    ax.set_title("Düşüş (drawdown)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "drawdown.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(bt.index, bt["gercek"], lw=.5, color="gray", label="Gerçekleşen getiri")
    ax.plot(bt.index, -bt["var_garch"], lw=1, label="−VaR %95 (GJR-GARCH-t)")
    ax.plot(bt.index, -bt["var_tarihsel"], lw=1, label="−VaR %95 (tarihsel)")
    hit = bt["gercek"] < -bt["var_garch"]
    ax.scatter(bt.index[hit], bt["gercek"][hit], s=6, color="red", label="GARCH ihlali")
    ax.set_title("VaR geriye dönük testi — eşit ağırlıklı portföy"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "var_backtest.png", dpi=120); plt.close(fig)

    w = weights["minvar"].rename(columns=NAMES)
    fig, ax = plt.subplots(figsize=(10, 4)); ax.stackplot(w.index, w.T.values, labels=w.columns)
    ax.set_title("Minimum varyans ağırlıkları (aylık)"); ax.legend(fontsize=7, loc="upper left"); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(OUT / "weights_minvar.png", dpi=120); plt.close(fig)

    write_report(res)
    print(json.dumps(res, indent=2, ensure_ascii=False, default=float))


def regime_verdict(rc):
    """Kat bazında eşleştirilmiş fark: ortalama fark katlar arası std'nin yarısından (veya 0,01'den) küçükse 'eşit'."""
    best = "xgboost_v2_f1" if rc["xgboost_v2_f1"] >= rc["xgboost_v1_f1"] else "xgboost_v1_f1"
    d = np.array(rc["katlar"][best]) - np.array(rc["katlar"]["naif_f1"])
    name = "v2" if best == "xgboost_v2_f1" else "v1"
    txt = (f"Sonuç: en iyi ML modeli ({name}) ile naif model arasındaki ortalama fark {d.mean():+.3f} "
           f"(katlar arası std {d.std(ddof=1):.3f}, {int((d > 0).sum())}/{len(d)} katta önde). ")
    if abs(d.mean()) < 0.5 * d.std(ddof=1) or abs(d.mean()) < 0.01:
        return txt + ("Fark anlamlı değil: model naif modelle **eşit** performans gösteriyor. 21 günlük ufukta volatilitenin "
                      "kalıcılığı güçlü bir taban çizgisidir; model karar destekte açıklayıcı (SHAP) amaçla kullanılır.")
    return txt + ("Model naif modeli **geçiyor**." if d.mean() > 0 else "Model naif modelin **gerisinde** kalıyor.")


def write_report(res):
    v, p = res["veri"], res["portfoy"]
    L = ["# PortfoMind AI — Backtest Sonuçları", "",
         f"> Otomatik üretildi: {res['olusturma']} · `python backtest.py`" +
         (" · **DEMO (sentetik veri) — gerçek sonuç değildir**" if res["demo"] else ""), "",
         "## Veri ve varsayımlar", "",
         f"- Varlıklar: {', '.join(NAMES.get(x, x) for x in v['varliklar'])} (USD varlıklar USD/TRY ile TL'ye çevrildi)",
         f"- Dönem: {v['baslangic']} – {v['bitis']} ({v['gun']} işlem günü), kaynak: Yahoo Finance (düzeltilmiş kapanış)",
         f"- Eğitim penceresi {res['ayarlar']['window']} gün, yeniden dengeleme {res['ayarlar']['rebalance']} günde bir, "
         f"tek varlık üst sınırı %{100*res['ayarlar']['max_weight']:.0f}, açığa satış yok",
         f"- İşlem maliyeti {res['ayarlar']['cost_bps']:.0f} bp + kayma {res['ayarlar']['slippage_bps']:.0f} bp, devir başına",
         "- Look-ahead önlemi: ağırlıklar yalnızca yeniden dengeleme gününden önceki verilerle hesaplanır, ertesi gün uygulanır; "
         "ağırlıklar dönem içinde fiyatla kayar. TL tablosunda risksiz faiz 0 alınmıştır; USD tablosunda ABD hazine bonosu faizi kullanılır.", "",
         "## 1. Örneklem dışı portföy performansı (net)", "",
         "| Yöntem | CAGR | Volatilite | Sharpe | Sortino | Maks. düşüş | CVaR %95 1g | Ort. devir |",
         "|---|---|---|---|---|---|---|---|"]
    for m, name in METHODS.items():
        x = p[m]
        L.append(f"| {name} | {pct(x['CAGR'])} | {pct(x['Yıllık volatilite'])} | {x['Sharpe']:.2f} | {x['Sortino']:.2f} | "
                 f"{pct(x['Maks. düşüş'])} | {pct(x['CVaR %95 (1g)'])} | {pct(x['ort_aylik_devir'])} |")
    g = res["portfoy_brut_esit"]
    L += ["", f"Not: TL bazındaki getirilerin önemli kısmı enflasyon ve kur artışından gelir; aynı dönemde yalnızca USD tutmak "
          f"TL bazında yıllık {pct(res['usd_tut_tl_cagr'])} getirmiştir. Bu nedenle aşağıdaki USD bazlı tablo daha anlamlıdır.", "",
          "### USD bazında (risksiz faiz: ABD 13 haftalık hazine bonosu, dönem ort. "
          f"{pct(res['portfoy_usd']['esit']['rf_ort'])})", "",
          "| Yöntem | CAGR (USD) | Volatilite | Sharpe | Sortino | Maks. düşüş |", "|---|---|---|---|---|---|"]
    for m, name in METHODS.items():
        x = res["portfoy_usd"][m]
        L.append(f"| {name} | {pct(x['CAGR'])} | {pct(x['Yıllık volatilite'])} | {x['Sharpe']:.2f} | {x['Sortino']:.2f} | {pct(x['Maks. düşüş'])} |")
    L += ["", f"Karşılaştırma: maliyetsiz eşit ağırlık CAGR {pct(g['CAGR'])}, Sharpe {g['Sharpe']:.2f}.", "",
          "![Birikimli değer](results/equity.png)", "", "![Düşüş](results/drawdown.png)", "",
          "![Ağırlıklar](results/weights_minvar.png)", "", "## 2. Dönem bazında sonuçlar", "",
          "| Dönem | " + " | ".join(METHODS.values()) + " |", "|---|" + "---|" * len(METHODS)]
    for d, row in res["donemler"].items():
        L.append(f"| {d} | " + " | ".join(f"{pct(row[m]['getiri'])} / DD {pct(row[m]['maks_dusus'])}" for m in METHODS) + " |")
    vb = res["var_backtest_95"]
    L += ["", "Hücre: dönem getirisi / dönem içi maksimum düşüş.", "",
          f"## 3. VaR ve CVaR geriye dönük testi (%95, 1 gün, {vb['gozlem']} gözlem)", "",
          "| Model | İhlal | İhlal oranı (beklenen %5) | Kupiec p | Christoffersen p | QLIKE | İhlal günü ort. kayıp | İhlal günü ort. CVaR tahmini |",
          "|---|---|---|---|---|---|---|---|"]
    for m, nm in (("garch", "GJR-GARCH(1,1)-t"), ("tarihsel", "Tarihsel simülasyon")):
        x = vb[m]
        L.append(f"| {nm} | {x['ihlal']} | {pct(x['ihlal_orani'])} | {x['kupiec_p']:.3f} | {x['christoffersen_p']:.3f} | "
                 f"{x['qlike']:.3f} | {pct(x['ihlal_gunu_ort_kayip'])} | {pct(x['ihlal_gunu_ort_cvar_tahmini'])} |")
    rc = res["risk_rejimi_cv"]
    L += ["", "p > 0,05: model %5 düzeyinde reddedilmez. QLIKE: düşük daha iyi. CVaR uyumu: son iki sütun birbirine yakınsa "
          "kuyruk kaybı iyi tahmin ediliyor.", "", "![VaR](results/var_backtest.png)", "",
          "## 4. Makine öğrenmesi risk rejimi (21 gün ileri, 3 sınıf)", "",
          "Zaman serisi çapraz doğrulama (5 kat, 21 gün boşluk), makro-F1 (3 sınıf, rastgele tahmin ≈ 0,33):", "",
          "| Model | Ortalama | Katlar |", "|---|---|---|",
          f"| Naif (mevcut volatilite sürer) | {rc['naif_f1']:.3f} | {rc['katlar']['naif_f1']} |",
          f"| XGBoost v1 (temel özellikler) | {rc['xgboost_v1_f1']:.3f} | {rc['katlar']['xgboost_v1_f1']} |",
          f"| XGBoost v2 (+ kur/endeks, ölçekten bağımsız özellikler, naif sınıf, dengeli ağırlık) | {rc['xgboost_v2_f1']:.3f} | {rc['katlar']['xgboost_v2_f1']} |",
          "", regime_verdict(rc), "",
          "## 5. AI Agent doğrulaması", "",
          f"Rapor kaynağı: `{res['ajan']['kaynak']}`, sayısal doğrulama: **{'geçti' if res['ajan']['dogrulama_gecti'] else 'KALDI'}**.", "",
          "## Sınırlamalar", "",
          "- Yahoo Finance resmî olmayan bir kaynaktır; temettü/bölünme düzeltmeleri ve eksik günler hata içerebilir.",
          "- Hayatta kalma yanlılığı: bugün işlem gören hisseler seçilmiştir.",
          "- Vergi, döviz alım-satım makası ve likidite kısıtları modellenmemiştir.",
          "- Geçmiş performans gelecekteki sonuçların göstergesi değildir; bu çalışma yatırım tavsiyesi değildir.", ""]
    Path("BACKTEST.md").write_text("\n".join(L))


if __name__ == "__main__":
    main(demo="--demo" in sys.argv)
