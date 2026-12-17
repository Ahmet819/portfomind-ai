# PortfoMind AI — Akıllı Portföy Risk Analiz ve Optimizasyon Sistemi (MVP)

Bireysel yatırımcının portföy riskini ölçen, tahmin eden, risk-getiri dengesini optimize eden ve sonuçları
açıklanabilir biçimde raporlayan karar destek prototipi. **Yatırım tavsiyesi vermez.**

## Modüller
| Modül | İçerik |
|---|---|
| `portfomind/data.py` | Yahoo Finance veri çekme, temizleme, USD varlıkları TL'ye çevirme |
| `portfomind/risk.py` | Volatilite, Sharpe, maksimum düşüş, tarihsel/parametrik/Monte Carlo VaR-CVaR, risk katkısı, Kupiec testi |
| `portfomind/volatility.py` | GJR-GARCH(1,1)-t volatilite tahmini, kayan pencere VaR geriye dönük testi, QLIKE |
| `portfomind/optimize.py` | Ledoit-Wolf kovaryans, minimum varyans, Markowitz, CVaR minimizasyonu (Rockafellar-Uryasev), etkin sınır, örneklem dışı walk-forward |
| `portfomind/regime.py` | XGBoost ile 21 günlük risk rejimi sınıflandırma, zaman serisi CV, SHAP açıklamaları |
| `portfomind/stress.py` | Tarihsel senaryolar (2018 kur şoku, 2020 pandemi, 2021 Aralık) ve volatilite/korelasyon şokları |
| `portfomind/agent.py` | Araç çağıran karar destek ajanı + **sayısal doğrulama katmanı** (rapordaki her sayı motor çıktısıyla eşleşmeli) |
| `app.py` | Streamlit arayüzü |
| `backtest.py` | Gerçek veriyle tüm geriye dönük testler → `results/backtest_results.json` |

## Kurulum ve çalıştırma
```bash
pip install -r requirements.txt
pytest -q                 # birim testleri
python backtest.py        # gerçek veriyle testler (internet gerekir)
python backtest.py --demo # sentetik veriyle
streamlit run app.py      # arayüz
```
AI raporu için isteğe bağlı: `ANTHROPIC_API_KEY` ortam değişkeni. Anahtar yoksa doğrulanmış şablon rapor kullanılır.

## Durum
- Çalışan: veri hattı, risk ölçütleri, GARCH tahmini ve VaR backtest, üç optimizasyon yöntemi ve walk-forward testi,
  ML rejim modeli + SHAP, stres testleri, doğrulamalı ajan, Streamlit arayüzü, 8 birim testi.
- Geliştirilecek: TCMB EVDS/FRED makro değişkenleri, Christoffersen testi, kullanıcı testleri, kalıcı kullanıcı hesabı.

## Veri kaynakları ve sınırlamalar
Yahoo Finance verisi resmî olmayan bir arayüzle, yalnızca araştırma amacıyla kullanılır. Ticari kullanımda lisanslı
veri sağlayıcıya geçilecektir. Geçmiş performans gelecekteki sonuçların göstergesi değildir.

Geliştirici: Ahmet Yılmaz — Hacettepe Üniversitesi Matematik
