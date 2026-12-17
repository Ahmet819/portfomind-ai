# PortfoMind AI

**Akıllı Portföy Risk Analiz ve Optimizasyon Sistemi** · Turkcell *Yarının Teknoloji Liderleri 2027* başvuru projesi
(Tema: Yapay Zekâ, Veri Bilimi ve Akıllı Sistemler)

[![Testler](https://github.com/Ahmet819/portfomind-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/Ahmet819/portfomind-ai/actions/workflows/tests.yml)
[![Gerçek veri backtest](https://github.com/Ahmet819/portfomind-ai/actions/workflows/backtest.yml/badge.svg)](https://github.com/Ahmet819/portfomind-ai/actions/workflows/backtest.yml)

PortfoMind AI, bireysel yatırımcının portföyünü açık piyasa verileriyle analiz eden; riskini ölçen ve tahmin eden,
risk-getiri dengesini optimize eden ve sonuçları **açıklanabilir** biçimde raporlayan bir karar destek sistemidir.
Al-sat tavsiyesi vermez.

📊 **Gerçek veriyle backtest sonuçları: [BACKTEST.md](BACKTEST.md)** — her hafta GitHub Actions ile yeniden üretilir.

---

## Problem
Bireysel yatırımcılar portföy riskini çoğunlukla geçmiş getiriye bakarak değerlendirir. Oysa getiriler normal
dağılmaz, volatilite zamanla değişir ve kümelenir, kriz dönemlerinde varlıklar arası korelasyon artar. Türkiye'de
kur şokları bu etkiyi büyütür. PortfoMind AI ileriye dönük risk tahmini, optimizasyon ve açıklanabilirliği tek bir
araçta birleştirir.

## Mimari

```
            ┌──────────────┐   ┌───────────────────────────────────────────┐   ┌──────────────┐
 Kullanıcı ─▶ Portföy girdisi├──▶│ Analitik motor                            │──▶│ Streamlit UI │
            │ varlık, ağırlık│  │  risk.py        VaR/CVaR, Sharpe, MDD,     │   │  app.py      │
            └──────────────┘   │                 risk katkısı, Kupiec,     │   └──────▲───────┘
                  ▲            │                 Christoffersen            │          │
 Yahoo Finance ──▶│ data.py    │  volatility.py  GJR-GARCH(1,1)-t tahmini  │   ┌──────┴───────┐
 (TL dönüşümü)    │            │  optimize.py    MinVar, Markowitz, MinCVaR│──▶│ agent.py     │
                  │            │  regime.py      XGBoost rejim + SHAP      │   │ araç çağıran │
                  │            │  stress.py      tarihsel + şok senaryosu  │   │ ajan +       │
                  │            │  backtest_engine.py  walk-forward, maliyet│   │ sayı doğrul. │
                  │            └───────────────────────────────────────────┘   └──────────────┘
```

| Modül | Görev |
|---|---|
| `portfomind/data.py` | Yahoo Finance'ten düzeltilmiş kapanış, eksik gün düzeltmesi, USD varlıkların TL'ye çevrilmesi |
| `portfomind/risk.py` | Volatilite, Sharpe, maksimum düşüş; tarihsel / parametrik / Monte Carlo VaR-CVaR; Euler risk katkısı; Kupiec ve Christoffersen testleri |
| `portfomind/metrics.py` | CAGR, Sortino dahil performans tablosu |
| `portfomind/volatility.py` | GJR-GARCH(1,1) Student-t; kayan pencere VaR/CVaR backtest; QLIKE |
| `portfomind/optimize.py` | Ledoit-Wolf kovaryans; minimum varyans; Markowitz; Rockafellar-Uryasev CVaR minimizasyonu; etkin sınır |
| `portfomind/backtest_engine.py` | Örneklem dışı walk-forward; işlem maliyeti + kayma; ağırlık kayması |
| `portfomind/regime.py` | 21 gün ileri risk rejimi (düşük/orta/yüksek) XGBoost sınıflandırması; boşluklu zaman serisi CV; SHAP |
| `portfomind/stress.py` | 2018 kur şoku, 2020 pandemi, 2021 Aralık senaryoları; volatilite/korelasyon şoku |
| `portfomind/agent.py` | Hesaplama motorunun araçlarını çağıran karar destek ajanı; rapordaki **her sayı** araç çıktısıyla doğrulanır, uyuşmazsa rapor reddedilir |

## Yöntemler ve neden kullanıldıkları
- **GJR-GARCH(1,1)-t:** volatilite kümelenmesini ve kötü haberin volatiliteyi daha çok artırdığı asimetriyi modeller; kalın kuyruklar için Student-t.
- **VaR / CVaR:** belirli güven düzeyinde olası kayıp ve o eşiğin ötesindeki ortalama kayıp. Tarihsel, parametrik, Monte Carlo ve GARCH tabanlı olarak hesaplanır; Kupiec (ihlal oranı) ve Christoffersen (ihlal kümelenmesi) testleriyle doğrulanır.
- **Ledoit-Wolf daraltması:** örnek kovaryansın tahmin hatasını azaltır, optimizasyonu kararlı kılar.
- **Markowitz / minimum varyans / minimum CVaR:** risk profiline göre ağırlık. Getiri tahmini gürültülü olduğundan Markowitz'te ortalama getiriler daraltılır.
- **XGBoost + SHAP:** gelecek dönemin risk rejimini tahmin eder ve hangi değişkenin (kısa/uzun dönem volatilite, momentum, düşüş) tahmini yönlendirdiğini gösterir. Naif modelle karşılaştırılır.
- **Doğrulamalı AI Agent:** LLM yalnızca motorun çıktısını yorumlar. Hesaplanmamış bir sayı üretirse rapor reddedilir ve şablon rapora dönülür.

## Kurulum
```bash
git clone https://github.com/Ahmet819/portfomind-ai && cd portfomind-ai
pip install -r requirements.txt
pytest -q                  # birim testleri
python backtest.py         # gerçek veriyle backtest → BACKTEST.md, results/
python backtest.py --demo  # internetsiz, sentetik veriyle
streamlit run app.py       # arayüz
```
İsteğe bağlı: `ANTHROPIC_API_KEY` ortam değişkeni ayarlıysa ajan LLM ile rapor yazar; yoksa doğrulanmış şablon rapor kullanılır.
API anahtarları depoya **eklenmez**.

## Veri kaynakları
| Kaynak | Kullanım | Erişim koşulu |
|---|---|---|
| Yahoo Finance (`yfinance`) | BIST hisseleri, BIST100, USD/TRY, altın | Resmî olmayan arayüz, yalnızca araştırma amaçlı |
| TCMB EVDS | Faiz, enflasyon (planlanan) | Ücretsiz üyelik + API anahtarı |
| FRED | Küresel makro göstergeler (planlanan) | Ücretsiz API anahtarı |
| Borsa İstanbul | Gerçek zamanlı veri | Lisanslı; ticari aşamada |

Ham veri dosyaları depoya konmaz; her çalıştırmada yeniden çekilir.

## Başvuru dokümanı ile uyum
| Başvuru dokümanındaki özellik | Durum | Kod |
|---|---|---|
| Veri hattı, TL dönüşümü | ✅ | `data.py` |
| Volatilite, VaR/CVaR, Sharpe, maksimum düşüş, risk katkısı | ✅ | `risk.py`, `metrics.py` |
| GARCH volatilite tahmini | ✅ | `volatility.py` |
| Markowitz, minimum varyans, CVaR optimizasyonu, Ledoit-Wolf | ✅ | `optimize.py` |
| Monte Carlo simülasyonu ve stres testleri | ✅ | `risk.py`, `stress.py` |
| XGBoost risk rejimi + SHAP | ✅ | `regime.py` |
| Doğrulamalı AI Agent | ✅ | `agent.py` |
| Kupiec ve Christoffersen geriye dönük testleri | ✅ | `risk.py`, `volatility.py` |
| Gerçek veriyle backtest raporu | ✅ otomatik | `backtest.py`, [BACKTEST.md](BACKTEST.md) |
| TCMB EVDS / FRED makro özellikleri | 🔜 Şubat 2027 | — |
| Kullanıcı testleri (SUS) | 🔜 Nisan-Mayıs 2027 | — |

## Geliştirme süreci
- `main` her zaman çalışır durumdadır. Yeni özellikler `dev` veya `feature/*` dallarında geliştirilir ve pull request ile birleştirilir.
- Her push ve pull request'te [Testler](.github/workflows/tests.yml) iş akışı birim testlerini ve uçtan uca demo backtest'i çalıştırır. Testleri geçmeyen kod `main`'e alınmaz.
- [Gerçek veri backtest](.github/workflows/backtest.yml) her pazartesi çalışır ve sonuçları depoya yazar.

## Sınırlamalar
Geçmiş performans gelecekteki sonuçların göstergesi değildir. Yahoo Finance verisi hata içerebilir; hayatta kalma
yanlılığı, vergi ve likidite kısıtları modellenmemiştir. Ayrıntılar: [BACKTEST.md](BACKTEST.md).

---
Geliştirici: **Ahmet Yılmaz** — Hacettepe Üniversitesi Matematik · Bu yazılım yatırım tavsiyesi değildir.
