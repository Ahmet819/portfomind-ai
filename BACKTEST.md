# PortfoMind AI — Backtest Sonuçları

> Otomatik üretildi: 2026-12-28 13:01 UTC · `python backtest.py`

## Veri ve varsayımlar

- Varlıklar: BIST100, USD/TRY, Altın (TL), THYAO, GARAN, BIMAS, TUPRS (USD varlıklar USD/TRY ile TL'ye çevrildi)
- Dönem: 2016-01-05 – 2026-12-28 (2863 işlem günü), kaynak: Yahoo Finance (düzeltilmiş kapanış)
- Eğitim penceresi 504 gün, yeniden dengeleme 21 günde bir, tek varlık üst sınırı %40, açığa satış yok
- İşlem maliyeti 10 bp + kayma 5 bp, devir başına
- Look-ahead önlemi: ağırlıklar yalnızca yeniden dengeleme gününden önceki verilerle hesaplanır, ertesi gün uygulanır; ağırlıklar dönem içinde fiyatla kayar. TL tablosunda risksiz faiz 0 alınmıştır; USD tablosunda ABD hazine bonosu faizi kullanılır.

## 1. Örneklem dışı portföy performansı (net)

| Yöntem | CAGR | Volatilite | Sharpe | Sortino | Maks. düşüş | CVaR %95 1g | Ort. devir |
|---|---|---|---|---|---|---|---|
| Eşit ağırlık (benchmark) | %44.11 | %20.43 | 1.79 | 2.71 | %-22.40 | %2.76 | %6.55 |
| Minimum varyans | %41.25 | %15.97 | 2.16 | 3.24 | %-23.30 | %2.13 | %8.17 |
| Minimum CVaR | %41.49 | %16.26 | 2.13 | 3.22 | %-26.06 | %2.09 | %12.04 |
| Markowitz (ort.-varyans) | %43.65 | %20.14 | 1.80 | 2.72 | %-28.84 | %2.62 | %19.29 |

Not: TL bazındaki getirilerin önemli kısmı enflasyon ve kur artışından gelir; aynı dönemde yalnızca USD tutmak TL bazında yıllık %31.91 getirmiştir. Bu nedenle aşağıdaki USD bazlı tablo daha anlamlıdır.

### USD bazında (risksiz faiz: ABD 13 haftalık hazine bonosu, dönem ort. %2.67)

| Yöntem | CAGR (USD) | Volatilite | Sharpe | Sortino | Maks. düşüş |
|---|---|---|---|---|---|
| Eşit ağırlık (benchmark) | %9.25 | %23.20 | 0.27 | 0.37 | %-42.61 |
| Minimum varyans | %7.09 | %14.99 | 0.28 | 0.38 | %-28.93 |
| Minimum CVaR | %7.26 | %13.65 | 0.32 | 0.44 | %-27.52 |
| Markowitz (ort.-varyans) | %8.91 | %18.11 | 0.32 | 0.46 | %-27.83 |

Karşılaştırma: maliyetsiz eşit ağırlık CAGR %44.28, Sharpe 1.79.

![Birikimli değer](results/equity.png)

![Düşüş](results/drawdown.png)

![Ağırlıklar](results/weights_minvar.png)

## 2. Dönem bazında sonuçlar

| Dönem | Eşit ağırlık (benchmark) | Minimum varyans | Minimum CVaR | Markowitz (ort.-varyans) |
|---|---|---|---|---|
| 2018 kur şoku | %11.56 / DD %-10.86 | %25.49 / DD %-11.12 | %26.85 / DD %-11.60 | %24.27 / DD %-13.88 |
| 2020 pandemi | %3.21 / DD %-21.33 | %13.10 / DD %-11.74 | %14.36 / DD %-8.34 | %28.43 / DD %-8.22 |
| 2021-22 kur oynaklığı | %73.71 / DD %-20.17 | %63.74 / DD %-23.30 | %66.92 / DD %-26.06 | %63.96 / DD %-28.84 |
| 2023 sonrası | %363.81 / DD %-15.12 | %312.00 / DD %-10.82 | %318.18 / DD %-10.43 | %296.42 / DD %-15.73 |

Hücre: dönem getirisi / dönem içi maksimum düşüş.

## 3. VaR ve CVaR geriye dönük testi (%95, 1 gün, 2363 gözlem)

| Model | İhlal | İhlal oranı (beklenen %5) | Kupiec p | Christoffersen p | QLIKE | İhlal günü ort. kayıp | İhlal günü ort. CVaR tahmini |
|---|---|---|---|---|---|---|---|
| GJR-GARCH(1,1)-t | 122 | %5.16 | 0.718 | 0.492 | 1.701 | %2.63 | %2.48 |
| Tarihsel simülasyon | 128 | %5.42 | 0.359 | 0.002 | 1.778 | %2.67 | %2.67 |

p > 0,05: model %5 düzeyinde reddedilmez. QLIKE: düşük daha iyi. CVaR uyumu: son iki sütun birbirine yakınsa kuyruk kaybı iyi tahmin ediliyor.

![VaR](results/var_backtest.png)

## 4. Makine öğrenmesi risk rejimi (21 gün ileri, 3 sınıf)

Zaman serisi çapraz doğrulama (5 kat, 21 gün boşluk), makro-F1 (3 sınıf, rastgele tahmin ≈ 0,33):

| Model | Ortalama | Katlar |
|---|---|---|
| Naif (mevcut volatilite sürer) | 0.352 | [0.311, 0.355, 0.351, 0.448, 0.293] |
| XGBoost v1 (temel özellikler) | 0.325 | [0.292, 0.301, 0.207, 0.466, 0.358] |
| XGBoost v2 (+ kur/endeks, ölçekten bağımsız özellikler, naif sınıf, dengeli ağırlık) | 0.344 | [0.333, 0.381, 0.315, 0.439, 0.25] |

Sonuç: en iyi ML modeli (v2) ile naif model arasındaki ortalama fark -0.008 (katlar arası std 0.032, 2/5 katta önde). Fark anlamlı değil: model naif modelle **eşit** performans gösteriyor. 21 günlük ufukta volatilitenin kalıcılığı güçlü bir taban çizgisidir; model karar destekte açıklayıcı (SHAP) amaçla kullanılır.

## 5. AI Agent doğrulaması

Rapor kaynağı: `sablon`, sayısal doğrulama: **geçti**.

## Sınırlamalar

- Yahoo Finance resmî olmayan bir kaynaktır; temettü/bölünme düzeltmeleri ve eksik günler hata içerebilir.
- Hayatta kalma yanlılığı: bugün işlem gören hisseler seçilmiştir.
- Vergi, döviz alım-satım makası ve likidite kısıtları modellenmemiştir.
- Geçmiş performans gelecekteki sonuçların göstergesi değildir; bu çalışma yatırım tavsiyesi değildir.
