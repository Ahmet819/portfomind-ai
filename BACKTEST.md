# PortfoMind AI — Backtest Sonuçları

> Otomatik üretildi: 2026-12-21 11:46 UTC · `python backtest.py`

## Veri ve varsayımlar

- Varlıklar: BIST100, USD/TRY, Altın (TL), THYAO, GARAN, BIMAS, TUPRS (USD varlıklar USD/TRY ile TL'ye çevrildi)
- Dönem: 2016-01-05 – 2026-12-21 (2858 işlem günü), kaynak: Yahoo Finance (düzeltilmiş kapanış)
- Eğitim penceresi 504 gün, yeniden dengeleme 21 günde bir, tek varlık üst sınırı %40, açığa satış yok
- İşlem maliyeti 10 bp + kayma 5 bp, devir başına
- Look-ahead önlemi: ağırlıklar yalnızca yeniden dengeleme gününden önceki verilerle hesaplanır, ertesi gün uygulanır; ağırlıklar dönem içinde fiyatla kayar. TL tablosunda risksiz faiz 0 alınmıştır; USD tablosunda ABD hazine bonosu faizi kullanılır.

## 1. Örneklem dışı portföy performansı (net)

| Yöntem | CAGR | Volatilite | Sharpe | Sortino | Maks. düşüş | CVaR %95 1g | Ort. devir |
|---|---|---|---|---|---|---|---|
| Eşit ağırlık (benchmark) | %44.37 | %20.45 | 1.80 | 2.72 | %-22.40 | %2.76 | %6.55 |
| Minimum varyans | %41.40 | %15.98 | 2.17 | 3.25 | %-23.30 | %2.13 | %8.17 |
| Minimum CVaR | %41.67 | %16.28 | 2.14 | 3.22 | %-26.06 | %2.09 | %12.04 |
| Markowitz (ort.-varyans) | %43.73 | %20.16 | 1.80 | 2.73 | %-28.84 | %2.62 | %19.29 |

Not: TL bazındaki getirilerin önemli kısmı enflasyon ve kur artışından gelir; aynı dönemde yalnızca USD tutmak TL bazında yıllık %31.93 getirmiştir. Bu nedenle aşağıdaki USD bazlı tablo daha anlamlıdır.

### USD bazında (risksiz faiz: ABD 13 haftalık hazine bonosu, dönem ort. %2.67)

| Yöntem | CAGR (USD) | Volatilite | Sharpe | Sortino | Maks. düşüş |
|---|---|---|---|---|---|
| Eşit ağırlık (benchmark) | %9.43 | %23.22 | 0.27 | 0.38 | %-42.61 |
| Minimum varyans | %7.18 | %15.01 | 0.28 | 0.39 | %-28.93 |
| Minimum CVaR | %7.38 | %13.67 | 0.33 | 0.45 | %-27.52 |
| Markowitz (ort.-varyans) | %8.94 | %18.13 | 0.33 | 0.47 | %-27.83 |

Karşılaştırma: maliyetsiz eşit ağırlık CAGR %44.54, Sharpe 1.80.

![Birikimli değer](results/equity.png)

![Düşüş](results/drawdown.png)

![Ağırlıklar](results/weights_minvar.png)

## 2. Dönem bazında sonuçlar

| Dönem | Eşit ağırlık (benchmark) | Minimum varyans | Minimum CVaR | Markowitz (ort.-varyans) |
|---|---|---|---|---|
| 2018 kur şoku | %11.56 / DD %-10.86 | %25.49 / DD %-11.12 | %26.85 / DD %-11.60 | %24.27 / DD %-13.88 |
| 2020 pandemi | %3.21 / DD %-21.33 | %13.10 / DD %-11.74 | %14.36 / DD %-8.34 | %28.43 / DD %-8.22 |
| 2021-22 kur oynaklığı | %73.71 / DD %-20.17 | %63.74 / DD %-23.30 | %66.92 / DD %-26.06 | %63.96 / DD %-28.84 |
| 2023 sonrası | %368.34 / DD %-15.12 | %313.08 / DD %-10.82 | %320.32 / DD %-10.43 | %295.53 / DD %-15.73 |

Hücre: dönem getirisi / dönem içi maksimum düşüş.

## 3. VaR ve CVaR geriye dönük testi (%95, 1 gün, 2358 gözlem)

| Model | İhlal | İhlal oranı (beklenen %5) | Kupiec p | Christoffersen p | QLIKE | İhlal günü ort. kayıp | İhlal günü ort. CVaR tahmini |
|---|---|---|---|---|---|---|---|
| GJR-GARCH(1,1)-t | 122 | %5.17 | 0.700 | 0.495 | 1.710 | %2.63 | %2.46 |
| Tarihsel simülasyon | 128 | %5.43 | 0.346 | 0.002 | 1.778 | %2.67 | %2.67 |

p > 0,05: model %5 düzeyinde reddedilmez. QLIKE: düşük daha iyi. CVaR uyumu: son iki sütun birbirine yakınsa kuyruk kaybı iyi tahmin ediliyor.

![VaR](results/var_backtest.png)

## 4. Makine öğrenmesi risk rejimi (21 gün ileri, 3 sınıf)

Zaman serisi çapraz doğrulama (5 kat, 21 gün boşluk), makro-F1 (3 sınıf, rastgele tahmin ≈ 0,33):

| Model | Ortalama | Katlar |
|---|---|---|
| Naif (mevcut volatilite sürer) | 0.352 | [0.312, 0.349, 0.351, 0.454, 0.294] |
| XGBoost v1 (temel özellikler) | 0.321 | [0.293, 0.282, 0.205, 0.48, 0.344] |
| XGBoost v2 (+ kur/endeks, ölçekten bağımsız özellikler, naif sınıf, dengeli ağırlık) | 0.362 | [0.333, 0.392, 0.315, 0.463, 0.305] |

Sonuç: en iyi ML modeli (v2) ile naif model arasındaki ortalama fark +0.010 (katlar arası std 0.029, 4/5 katta önde). Fark anlamlı değil: model naif modelle **eşit** performans gösteriyor. 21 günlük ufukta volatilitenin kalıcılığı güçlü bir taban çizgisidir; model karar destekte açıklayıcı (SHAP) amaçla kullanılır.

## 5. AI Agent doğrulaması

Rapor kaynağı: `sablon`, sayısal doğrulama: **geçti**.

## Sınırlamalar

- Yahoo Finance resmî olmayan bir kaynaktır; temettü/bölünme düzeltmeleri ve eksik günler hata içerebilir.
- Hayatta kalma yanlılığı: bugün işlem gören hisseler seçilmiştir.
- Vergi, döviz alım-satım makası ve likidite kısıtları modellenmemiştir.
- Geçmiş performans gelecekteki sonuçların göstergesi değildir; bu çalışma yatırım tavsiyesi değildir.
