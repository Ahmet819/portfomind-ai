"""Veri katmanı: fiyat çekme, temizleme, TL'ye dönüştürme."""
import numpy as np
import pandas as pd

USD_ASSETS_DEFAULT = {"GC=F", "SPY"}


def _download_one(yf, ticker, start, end, retries=3):
    import time
    for attempt in range(retries):
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        if df is not None and len(df) and "Close" in df:
            s = df["Close"]
            s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
            s = s.dropna()
            if len(s) > 20:
                return s.rename(ticker)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{ticker} için veri indirilemedi ({retries} deneme)")


def fetch_prices(tickers, start="2016-01-01", end=None, to_try=True, usd_assets=USD_ASSETS_DEFAULT):
    """Yahoo Finance'tan düzeltilmiş kapanış fiyatlarını sembol sembol çeker (araştırma amaçlı).
    Paralel indirmede yfinance önbelleği kilitlenebildiği için sıralı indirme ve yeniden deneme kullanılır."""
    import yfinance as yf
    need = list(tickers) + (["USDTRY=X"] if to_try and any(t in usd_assets for t in tickers)
                            and "USDTRY=X" not in tickers else [])
    df = pd.concat([_download_one(yf, t, start, end) for t in need], axis=1)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = clean_prices(df)
    if len(df) < 300:
        raise RuntimeError(f"Temizleme sonrası yetersiz veri: {len(df)} gün")
    if to_try:
        for t in tickers:
            if t in usd_assets:
                df[t] = df[t] * df["USDTRY=X"]
    return df[list(tickers)]


def fetch_series(ticker, start="2016-01-01", end=None):
    """Tek bir seriyi (ör. ^IRX faiz, USDTRY=X) indirir."""
    import yfinance as yf
    s = _download_one(yf, ticker, start, end)
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s


def clean_prices(df, max_gap=5):
    """Tatil/eksik günleri sınırlı ileri doldurma ile düzeltir, tamamen boş satırları atar."""
    df = df.sort_index().ffill(limit=max_gap).dropna(how="any")
    return df[(df > 0).all(axis=1)]


def log_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()


def synthetic_prices(n=1500, k=5, seed=0):
    """Testler için GARCH benzeri volatilite kümelenmesi olan sentetik fiyatlar."""
    rng = np.random.default_rng(seed)
    corr = 0.3 * np.ones((k, k)) + 0.7 * np.eye(k)
    L = np.linalg.cholesky(corr)
    omega, a, b = 2e-6, 0.08, 0.9
    s2 = np.full(k, omega / (1 - a - b))
    r = np.zeros((n, k))
    for t in range(n):
        z = L @ rng.standard_t(6, size=k) / np.sqrt(1.5)
        r[t] = 0.0003 + np.sqrt(s2) * z
        s2 = omega + a * r[t] ** 2 + b * s2
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=[f"A{i}" for i in range(k)])
