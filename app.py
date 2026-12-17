"""PortfoMind AI - Streamlit prototip arayüzü.  Çalıştırma: streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from portfomind import data, risk, optimize, stress, agent, regime

st.set_page_config(page_title="PortfoMind AI", layout="wide")
st.title("PortfoMind AI · Akıllı Portföy Risk Analizi")
st.caption(agent.DISCLAIMER)

default = "XU100.IS, USDTRY=X, GC=F, THYAO.IS, GARAN.IS, BIMAS.IS"
tickers = [t.strip() for t in st.sidebar.text_input("Varlıklar (Yahoo sembolleri)", default).split(",") if t.strip()]
w_in = st.sidebar.text_input("Ağırlıklar (boş = eşit)", "")
alpha = st.sidebar.select_slider("Güven düzeyi", [0.95, 0.99], 0.95)
start = st.sidebar.date_input("Başlangıç", pd.Timestamp("2017-01-01"))
demo = st.sidebar.checkbox("Sentetik demo verisi (internetsiz)", False)


@st.cache_data(show_spinner="Veri çekiliyor...")
def load(tickers, start, demo):
    return data.synthetic_prices() if demo else data.fetch_prices(tickers, start=str(start))


prices = load(tuple(tickers), start, demo)
rets = data.log_returns(prices)
w = np.array([float(x) for x in w_in.split(",")]) if w_in else np.ones(rets.shape[1])
w = w / w.sum()

s = risk.summary(rets, w, alpha)
c = st.columns(5)
c[0].metric("Yıllık volatilite", f"%{100*s['yillik_volatilite']:.1f}")
c[1].metric("Sharpe", f"{s['sharpe']:.2f}")
c[2].metric("1g VaR (tarihsel)", f"%{100*s['var_tarihsel_1g']:.2f}")
c[3].metric("1g CVaR", f"%{100*s['cvar_tarihsel_1g']:.2f}")
c[4].metric("Maks. düşüş", f"%{100*s['maks_dusus']:.1f}")

t1, t2, t3, t4, t5 = st.tabs(["Risk katkısı", "Volatilite tahmini", "Optimizasyon", "Stres testi", "AI raporu"])
with t1:
    st.plotly_chart(px.bar(x=list(s["risk_katkisi"]), y=list(s["risk_katkisi"].values()),
                           labels={"x": "Varlık", "y": "Risk katkısı"}), use_container_width=True)
    st.plotly_chart(px.imshow(rets.corr(), text_auto=".2f", title="Korelasyon"), use_container_width=True)
with t2:
    from portfomind import volatility
    pr = risk.portfolio_returns(rets, w)
    sig, res = volatility.forecast_sigma(pr)
    st.write(f"GJR-GARCH(1,1) yarın için günlük volatilite tahmini: **%{100*sig:.2f}** "
             f"(tarihsel 1 yıllık: %{100*pr.iloc[-252:].std():.2f})")
    st.line_chart(pd.DataFrame({"GARCH koşullu volatilite": res.conditional_volatility / 100}))
    df = regime.make_features(pr)
    model, sc = regime.train_and_evaluate(df)
    pred, shap_s = regime.explain(model, df.drop(columns="hedef_vol").iloc[[-1]])
    st.write(f"ML risk rejimi tahmini (gelecek 21 gün): **{['düşük','orta','yüksek'][pred]}** · "
             f"CV makro-F1 XGBoost {sc['xgboost_f1']:.2f} / naif {sc['naif_f1']:.2f}")
    st.bar_chart(shap_s.head(8), horizontal=True)
with t3:
    mw = st.slider("Tek varlık üst sınırı", 0.2, 1.0, 0.4, 0.05)
    cov = optimize.shrunk_cov(rets)
    opts = {"Mevcut": w, "Min. varyans": optimize.min_variance(cov, mw), "Min. CVaR": optimize.min_cvar(rets, alpha, mw)}
    tbl = pd.DataFrame({k: pd.Series(v, index=rets.columns) for k, v in opts.items()})
    st.dataframe(tbl.style.format("{:.1%}"))
    comp = {k: risk.summary(rets, v, alpha) for k, v in opts.items()}
    st.dataframe(pd.DataFrame({k: {"Volatilite": v["yillik_volatilite"], "CVaR 1g": v["cvar_tarihsel_1g"],
                                   "Maks. düşüş": v["maks_dusus"]} for k, v in comp.items()}).style.format("{:.2%}"))
    st.caption("Not: ağırlıklar örneklem içi hesaplanır; örneklem dışı başarı için backtest.py sonuçlarına bakın.")
with t4:
    st.json(stress.historical_scenarios(rets, w))
    vm = st.slider("Volatilite çarpanı", 1.0, 4.0, 2.0, 0.5)
    st.json(stress.shock_scenario(rets, w, vol_mult=vm))
with t5:
    out = agent.run_agent(rets, w, alpha)
    st.text(out["rapor"])
    st.caption(f"Kaynak: {out['kaynak']} · Sayısal doğrulama: {'geçti' if out['dogrulama_gecti'] else 'KALDI'}")
