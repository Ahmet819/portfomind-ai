# PortfoMind AI — Backtest Sonuçları

> Otomatik üretildi: 2026-12-17 14:03 UTC · `python backtest.py`

## Veri ve varsayımlar

- Varlıklar: BIST100, USD/TRY, Altın (TL), THYAO, GARAN, BIMAS, TUPRS (USD varlıklar USD/TRY ile TL'ye çevrildi)
- Dönem: 2016-01-05 – 2026-12-17 (2856 işlem günü), kaynak: Yahoo Finance (düzeltilmiş kapanış)
- Eğitim penceresi 504 gün, yeniden dengeleme 21 günde bir, tek varlık üst sınırı %40, açığa satış yok
- İşlem maliyeti 10 bp + kayma 5 bp, devir başına
- Look-ahead önlemi: ağırlıklar yalnızca yeniden dengeleme gününden önceki verilerle hesaplanır, ertesi gün uygulanır; ağırlıklar dönem içinde fiyatla kayar. Risksiz faiz 0 alınmıştır (Sharpe/Sortino TL bazında mutlak getiriyle).

## 1. Örneklem dışı portföy performansı (net)

| Yöntem | CAGR | Volatilite | Sharpe | Sortino | Maks. düşüş | CVaR %95 1g | Ort. devir |
|---|---|---|---|---|---|---|---|
| Eşit ağırlık (benchmark) | %44.13 | %20.46 | 1.79 | 2.71 | %-22.40 | %2.76 | %6.58 |
| Minimum varyans | %41.30 | %15.99 | 2.16 | 3.24 | %-23.30 | %2.13 | %8.20 |
| Minimum CVaR | %41.53 | %16.28 | 2.13 | 3.21 | %-26.06 | %2.09 | %12.12 |
| Markowitz (ort.-varyans) | %43.65 | %20.17 | 1.80 | 2.72 | %-28.84 | %2.62 | %19.44 |

Karşılaştırma: maliyetsiz eşit ağırlık CAGR %44.30, Sharpe 1.79.

![Birikimli değer](results/equity.png)

![Düşüş](results/drawdown.png)

![Ağırlıklar](results/weights_minvar.png)

## 2. Dönem bazında sonuçlar

| Dönem | Eşit ağırlık (benchmark) | Minimum varyans | Minimum CVaR | Markowitz (ort.-varyans) |
|---|---|---|---|---|
| 2018 kur şoku | %11.56 / DD %-10.86 | %25.49 / DD %-11.12 | %26.85 / DD %-11.60 | %24.27 / DD %-13.88 |
| 2020 pandemi | %3.21 / DD %-21.33 | %13.10 / DD %-11.74 | %14.36 / DD %-8.34 | %28.43 / DD %-8.22 |
| 2021-22 kur oynaklığı | %73.71 / DD %-20.17 | %63.74 / DD %-23.30 | %66.92 / DD %-26.06 | %63.96 / DD %-28.84 |
| 2023 sonrası | %359.80 / DD %-15.12 | %309.41 / DD %-10.82 | %315.43 / DD %-10.43 | %292.34 / DD %-15.73 |

Hücre: dönem getirisi / dönem içi maksimum düşüş.

## 3. VaR ve CVaR geriye dönük testi (%95, 1 gün, 2356 gözlem)

| Model | İhlal | İhlal oranı (beklenen %5) | Kupiec p | Christoffersen p | QLIKE | İhlal günü ort. kayıp | İhlal günü ort. CVaR tahmini |
|---|---|---|---|---|---|---|---|
| GJR-GARCH(1,1)-t | 122 | %5.18 | 0.693 | 0.497 | 1.712 | %2.63 | %2.46 |
| Tarihsel simülasyon | 128 | %5.43 | 0.341 | 0.002 | 1.779 | %2.67 | %2.67 |

p > 0,05: model %5 düzeyinde reddedilmez. QLIKE: düşük daha iyi. CVaR uyumu: son iki sütun birbirine yakınsa kuyruk kaybı iyi tahmin ediliyor.

![VaR](results/var_backtest.png)

## 4. Makine öğrenmesi risk rejimi (21 gün ileri, 3 sınıf)

Zaman serisi çapraz doğrulama (5 kat, 21 gün boşluk) makro-F1: **XGBoost 0.326**, naif model (mevcut volatilite sürer) 0.382.

## 5. AI Agent doğrulaması

Rapor kaynağı: `sablon`, sayısal doğrulama: **geçti**.

## Sınırlamalar

- Yahoo Finance resmî olmayan bir kaynaktır; temettü/bölünme düzeltmeleri ve eksik günler hata içerebilir.
- Hayatta kalma yanlılığı: bugün işlem gören hisseler seçilmiştir.
- Vergi, döviz alım-satım makası ve likidite kısıtları modellenmemiştir.
- Geçmiş performans gelecekteki sonuçların göstergesi değildir; bu çalışma yatırım tavsiyesi değildir.
