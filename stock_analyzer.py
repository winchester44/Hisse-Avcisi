import os
import re
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup
from deep_translator import GoogleTranslator
from price_guard import clean_prices
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from stratejiler import tl_faiz
try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False

warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────────────────────
# YARDIMCI FONKSİYONLAR
# ──────────────────────────────────────────────────────────────────────────────

def _is_truthy_env(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _build_user_error(message, source="System"):
    return {
        "title": message,
        "label": "neutral",
        "polarity": 0.0,
        "link": "#",
        "source": source,
    }


_CRYPTO_SUFFIXES = ('-USD', '-USDT', '-USDC', '-EUR', '-TRY', '-BTC', '-ETH')
_CRYPTO_BARE = {'BTC', 'ETH', 'BNB', 'SOL', 'XRP', 'ADA', 'DOGE', 'AVAX', 'MATIC',
                'DOT', 'LTC', 'TRX', 'LINK', 'SHIB'}


def detect_market_type(ticker_symbol: str) -> str:
    """Ticker sembolünden piyasa tipini otomatik algılar: 'us' | 'bist' | 'crypto'

    Alt-dize yerine sonek/tam eşleşme kullanılır; böylece SOLV, ADAP, ETHE gibi
    ABD hisseleri yanlışlıkla kripto sayılmaz.
    """
    t = (ticker_symbol or '').upper().strip()
    if t.endswith('.IS'):
        return 'bist'
    if t.endswith(_CRYPTO_SUFFIXES) or t in _CRYPTO_BARE or '/' in t:
        return 'crypto'
    return 'us'


def currency_label(ticker_symbol: str) -> str:
    """Arayüzde gösterilecek para birimi: BIST için 'TL', diğerleri için '$'."""
    return 'TL' if detect_market_type(ticker_symbol) == 'bist' else '$'


@st.cache_data(ttl=3600, show_spinner=False)
def usdtry_change(start, end) -> float:
    """İki tarih arasında USD/TRY kurunun oransal değişimi (0.40 = %40). Veri yoksa NaN.

    TL getirileri yüksek enflasyonda yanıltıcıdır; USD bazında getiri = (1 + r_TL) / (1 + bu) - 1.
    """
    start, end = pd.Timestamp(start).tz_localize(None), pd.Timestamp(end).tz_localize(None)
    try:
        fx = yf.download("USDTRY=X", start=start - pd.Timedelta(days=10), end=end + pd.Timedelta(days=2),
                         interval="1d", progress=False, auto_adjust=False)
        if isinstance(fx.columns, pd.MultiIndex):
            fx.columns = fx.columns.droplevel(-1)
        close = fx['Close'].dropna()
        close.index = close.index.tz_localize(None)
        a, b = close[:start], close[:end]
        if a.empty or b.empty:
            return float('nan')
        return float(b.iloc[-1] / a.iloc[-1] - 1)
    except Exception:
        return float('nan')


@st.cache_data(ttl=3600, show_spinner=False)
def cash_returns(dates, currency) -> "pd.Series | None":
    """Paranın faizde durması hâlinde her tarihe kadar kazanılan getiri (önceki tarihten bu yana). Veri yoksa None.

    TL: TCMB politika faizinin %80'i (stratejiler.tl_faiz). $: 13 haftalık ABD hazine bonosu (^IRX).
    """
    idx = pd.DatetimeIndex(dates).tz_localize(None)
    if currency == 'TL':
        out = pd.Series(tl_faiz(idx), index=idx)
    else:
        try:
            irx = yf.download("^IRX", start=idx[0] - pd.Timedelta(days=10), end=idx[-1] + pd.Timedelta(days=2),
                              interval="1d", progress=False, auto_adjust=False)
            if isinstance(irx.columns, pd.MultiIndex):
                irx.columns = irx.columns.droplevel(-1)
            rate = irx['Close'].dropna()
            rate.index = rate.index.tz_localize(None)
            rate = rate.reindex(rate.index.union(idx)).ffill().reindex(idx)
            if rate.isna().any():
                return None
            days = np.r_[0, np.diff(idx.values).astype('timedelta64[D]').astype(int)]
            out = pd.Series(np.expm1(np.log1p(rate.values / 100) * days / 365), index=idx)
        except Exception:
            return None
    out.iloc[0] = 0.0
    return out


def performance_metrics(values: pd.Series, currency: str) -> dict:
    """Günlük değer serisinden (fiyat ya da portföy) yıllık ölçüler.

    Yıllık getiri bileşiktir. Sharpe ve Sortino paranın faizde kazanacağı getirinin (cash_returns) üstünü
    ölçer; faiz verisi yoksa sıfır alınır ve 'cash_annual' None olur. Yıldaki gün sayısı veriden çıkar
    (borsa ~252, kripto ~365).
    """
    values = values.dropna()
    rets = values.pct_change().dropna()
    years = max((values.index[-1] - values.index[0]).days / 365.25, 1 / 365.25)
    per_year = len(rets) / years
    cash = cash_returns(tuple(values.index), currency)
    excess = rets - cash.values[1:] if cash is not None else rets
    ann_ret = float((values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1)
    down = float(np.sqrt((excess.clip(upper=0) ** 2).mean()))
    dd = (values / values.cummax() - 1) * 100
    max_dd = float(dd.min())
    return {"rets": rets, "years": years, "ann_ret": ann_ret, "ann_vol": float(rets.std() * per_year ** 0.5),
            "sharpe": float(excess.mean() / excess.std() * per_year ** 0.5) if excess.std() > 0 else 0.0,
            "sortino": float(excess.mean() / down * per_year ** 0.5) if down > 0 else 0.0,
            "drawdown": dd, "max_dd": max_dd, "calmar": ann_ret / abs(max_dd / 100) if max_dd else 0.0,
            "win_rate": float((rets > 0).mean() * 100),
            "cash_annual": float((1 + cash).prod() ** (1 / years) - 1) if cash is not None else None}


def yahoo_news_items(ticker_symbol: str, limit: int = 10) -> list:
    """yfinance haberlerini eski ve yeni (content=...) formatlarından normalize eder.

    Dönüş: [{'title', 'link', 'publisher', 'published_ts'}]  (hata olursa boş liste)
    """
    try:
        raw = yf.Ticker(ticker_symbol).news or []
    except Exception:
        return []
    items = []
    for n in raw[:limit]:
        c = n.get('content') if isinstance(n.get('content'), dict) else n
        title = c.get('title') or n.get('title') or ''
        link = (n.get('link')
                or ((c.get('canonicalUrl') or {}).get('url'))
                or ((c.get('clickThroughUrl') or {}).get('url')) or '')
        publisher = n.get('publisher') or ((c.get('provider') or {}).get('displayName')) or ''
        ts = n.get('providerPublishTime') or 0
        if not ts and c.get('pubDate'):
            try:
                ts = int(pd.Timestamp(c['pubDate']).timestamp())
            except Exception:
                ts = 0
        if title:
            items.append({'title': title, 'link': link, 'publisher': publisher, 'published_ts': ts})
    return items


# ──────────────────────────────────────────────────────────────────────────────
# FINBERT PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_sentiment_pipeline():
    from transformers import pipeline
    model_name = os.getenv("FINBERT_MODEL_NAME", "ProsusAI/finbert")
    offline_mode = _is_truthy_env("FINBERT_OFFLINE_ONLY") or _is_truthy_env("TRANSFORMERS_OFFLINE")
    if offline_mode:
        model_path = os.getenv("FINBERT_LOCAL_PATH", "").strip()
        if model_path:
            return pipeline("sentiment-analysis", model=model_path, local_files_only=True)
        return pipeline("sentiment-analysis", model=model_name, local_files_only=True)
    return pipeline("sentiment-analysis", model=model_name)


# ──────────────────────────────────────────────────────────────────────────────
# VERİ ÇEKME
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=900)
def fetch_data(ticker_symbol, period="2y"):
    """Borsa veya Kripto verilerini ceker. BIST hisseleri icin otomatik .IS dener."""
    def _download_with_retry(sym, period, retries=3):
        """yfinance 1.2.0 intermittent TypeError icin retry wrapper."""
        import time
        for attempt in range(retries):
            try:
                df = yf.download(sym, period=period, interval="1d", progress=False)
                if df is not None:
                    return df
            except TypeError:
                if attempt < retries - 1:
                    time.sleep(0.5)
                else:
                    raise
        return pd.DataFrame()

    df = _download_with_retry(ticker_symbol, period)

    if df.empty and "." not in ticker_symbol:
        bist_symbol = ticker_symbol + ".IS"
        df = _download_with_retry(bist_symbol, period)
        if not df.empty:
            ticker_symbol = bist_symbol

    if df.empty:
        raise ValueError(f"'{ticker_symbol}' icin veri bulunamadi.")

    if isinstance(df.columns, pd.MultiIndex):
        if 'Ticker' in df.columns.names:
            df.columns = df.columns.droplevel('Ticker')
        else:
            df.columns = df.columns.droplevel(1)

    # Gun ici eksik/islenmemis yfinance verilerinde kapanis NaN olabiliyor
    if 'Close' in df.columns:
        df.dropna(subset=['Close'], inplace=True)

    return clean_prices(df), ticker_symbol


@st.cache_data(ttl=1800)
def get_stock_info(ticker_symbol: str) -> dict:
    """Hissenin temel finansal rasyolarını (F/K, PD/DD, ROE, Borç vb.) çeker ve önbelleğe alır."""
    try:
        t = yf.Ticker(ticker_symbol)
        return normalize_info(t.info or {})
    except Exception:
        return {}


def _fx_rate(base: str, quote: str):
    """1 birim base kaç quote eder. Bulunamazsa None."""
    try:
        close = yf.Ticker(f"{base}{quote}=X").history(period="5d")['Close'].dropna()
        return float(close.iloc[-1]) if len(close) else None
    except Exception:
        return None


def normalize_info(info: dict, fx=_fx_rate) -> dict:
    """Yahoo temel verisindeki iki birim tuzağını giderir.

    1) dividendYield yüzde olarak gelir (0.33 = %0,33); diğer oranlar gibi kesre çevrilir.
    2) Bilanço para birimi fiyatınkinden farklıysa (THYAO: bilanço USD, fiyat TRY) Yahoo PD/DD ve F/S'yi
       kuru hesaba katmadan böler. Kurla düzeltilir; kur yoksa değer silinir (yanlış sayı gösterilmez).
    """
    out = dict(info)
    if out.get('dividendYield') is not None:
        out['dividendYield'] = out['dividendYield'] / 100.0
    price_cur, book_cur = out.get('currency'), out.get('financialCurrency')
    if price_cur and book_cur and price_cur != book_cur:
        rate = fx(book_cur, price_cur)
        for key in ('priceToBook', 'priceToSalesTrailing12Months'):
            if out.get(key) is not None:
                out[key] = out[key] / rate if rate else None
        for key in ('enterpriseValue', 'enterpriseToEbitda', 'enterpriseToRevenue'):
            out[key] = None  # piyasa değeri ile borç farklı para biriminde toplanmış
    return out


# ──────────────────────────────────────────────────────────────────────────────
# TEKNİK İNDİKATÖRLER (GENİŞLETİLMİŞ)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def calculate_technical_indicators(df):
    """
    Gelişmiş teknik indikatörler.
    Yeni: ADX, Stochastic, Volume Spike (Z-score), Gap Pct, Open-Close Pct,
          Return_3D, Return_10D, HighLow Range.
    """
    close  = df['Close']
    volume = df['Volume']
    high   = df['High']
    low    = df['Low']
    open_  = df['Open']

    # ── 1. Hareketli Ortalamalar ─────────────────────────────────────────────
    df['SMA_20']  = close.rolling(window=20).mean()
    df['SMA_50']  = close.rolling(window=50).mean()
    df['SMA_200'] = close.rolling(window=200).mean()
    df['EMA_12']  = close.ewm(span=12, adjust=False).mean()
    df['EMA_26']  = close.ewm(span=26, adjust=False).mean()

    # ── 2. MACD ──────────────────────────────────────────────────────────────
    df['MACD']        = df['EMA_12'] - df['EMA_26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # ── 3. RSI (Wilder alpha = 1/14) ─────────────────────────────────────────
    delta    = close.diff()
    up       = delta.clip(lower=0)
    down     = -1 * delta.clip(upper=0)
    # Fix #6: Wilder RSI doğru alpha = 1/14 (ewm span=14 ile eşdeğer)
    ema_up   = up.ewm(alpha=1/14, adjust=False).mean()
    ema_down = down.ewm(alpha=1/14, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + ema_up / ema_down.replace(0, np.nan)))

    # ── 4. Bollinger Bandı ───────────────────────────────────────────────────
    df['BB_Middle'] = close.rolling(window=20).mean()
    std             = close.rolling(window=20).std()
    df['BB_Upper']  = df['BB_Middle'] + (std * 2)
    df['BB_Lower']  = df['BB_Middle'] - (std * 2)

    # ── 5. ATR ───────────────────────────────────────────────────────────────
    high_low   = high - low
    high_close = np.abs(high - close.shift())
    low_close  = np.abs(low - close.shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR']  = true_range.rolling(14).mean()

    # ── 6. OBV & VWAP ────────────────────────────────────────────────────────
    direction   = np.sign(close.diff().fillna(0))
    df['OBV']   = (direction * volume).cumsum()
    typical     = (high + low + close) / 3
    df['VWAP']  = (typical * volume).cumsum() / volume.cumsum()

    # ── 7. Momentum / Getiri ─────────────────────────────────────────────────
    df['Return_1D']     = close.pct_change()
    df['Return_3D']     = close.pct_change(3)
    df['Return_5D']     = close.pct_change(5)
    df['Return_10D']    = close.pct_change(10)
    df['Return_20D']    = close.pct_change(20)
    df['Volatility_20'] = df['Return_1D'].rolling(20).std()
    df['Trend_Strength']   = (df['SMA_20'] - df['SMA_50']) / df['SMA_50'].replace(0, np.nan)
    df['Price_vs_SMA20']   = (close - df['SMA_20']) / df['SMA_20'].replace(0, np.nan)
    df['Price_vs_SMA50']   = (close - df['SMA_50']) / df['SMA_50'].replace(0, np.nan)
    bb_range               = (df['BB_Upper'] - df['BB_Lower']).replace(0, np.nan)
    df['BB_Position']      = (close - df['BB_Lower']) / bb_range
    df['Volume_Ratio']     = volume / volume.rolling(20).mean().replace(0, np.nan)
    df['ATR_Pct']          = df['ATR'] / close.replace(0, np.nan)

    # ── 8. ADX (Average Directional Index — Wilder RMA) ─────────────────────
    # Fix #5: Gerçek Wilder smoothing (RMA) kullanılıyor; ewm(alpha=1/14) değil
    def _wilder_smooth(series: pd.Series, period: int = 14) -> pd.Series:
        """Wilder smoothing (RMA): s[i] = s[i-1] * (1 - 1/p) + val[i] * (1/p)"""
        result = np.full(len(series), np.nan)
        vals = series.values
        # İlk geçerli pencereyi bul
        first_valid = pd.Series(vals).first_valid_index()
        if first_valid is None:
            return pd.Series(result, index=series.index)
        start = first_valid + period - 1
        if start >= len(vals):
            return pd.Series(result, index=series.index)
        # Fix: İlk değer ORTALAMA olmalı (sum değil) — Wilder'ın orijinal tanımı
        result[start] = np.nanmean(vals[first_valid:start+1])
        alpha = 1.0 / period
        for i in range(start + 1, len(vals)):
            if np.isnan(vals[i]):
                result[i] = result[i - 1]
            else:
                result[i] = result[i - 1] * (1 - alpha) + vals[i] * alpha
        return pd.Series(result, index=series.index)

    high_chg  = high.diff()
    low_chg   = -low.diff()
    plus_dm   = high_chg.where((high_chg > low_chg) & (high_chg > 0), 0.0)
    minus_dm  = low_chg.where((low_chg > high_chg) & (low_chg > 0), 0.0)
    atr14     = _wilder_smooth(true_range, 14).replace(0, np.nan)
    plus_dm14 = _wilder_smooth(plus_dm, 14)
    minus_dm14= _wilder_smooth(minus_dm, 14)
    df['Plus_DI']  = 100 * plus_dm14  / atr14
    df['Minus_DI'] = 100 * minus_dm14 / atr14
    di_sum    = (df['Plus_DI'] + df['Minus_DI']).replace(0, np.nan)
    dx        = np.abs(df['Plus_DI'] - df['Minus_DI']) / di_sum * 100
    # Note: pass dx directly; _wilder_smooth carries prev value on NaN
    df['ADX'] = _wilder_smooth(dx, 14)

    # ── 9. Stochastic Oscillator (%K / %D) ───────────────────────────────────
    low14      = low.rolling(14).min()
    high14     = high.rolling(14).max()
    df['Stoch_K'] = 100 * (close - low14) / (high14 - low14).replace(0, np.nan)
    df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

    # ── 10. Volume Spike (Z-score) ────────────────────────────────────────────
    vol_mean          = volume.rolling(20).mean()
    vol_std           = volume.rolling(20).std().replace(0, np.nan)
    df['Volume_Spike'] = (volume - vol_mean) / vol_std

    # ── 11. Gap & Open-Close İlişkisi ────────────────────────────────────────
    df['Gap_Pct']           = (open_ - close.shift(1)) / close.shift(1).replace(0, np.nan)
    df['OpenClose_Pct']     = (close - open_) / open_.replace(0, np.nan)
    df['HighLow_Range_Pct'] = (high - low) / open_.replace(0, np.nan)

    # ── 12. Yeni İndikatörler (Fix #12) ─────────────────────────────────────
    # Williams %R (14 periyot)
    low14_wr  = low.rolling(14).min()
    high14_wr = high.rolling(14).max()
    df['Williams_R'] = -100 * (high14_wr - close) / (high14_wr - low14_wr).replace(0, np.nan)

    # CCI — Commodity Channel Index (20 periyot)
    tp_cci        = (high + low + close) / 3
    tp_sma        = tp_cci.rolling(20).mean()
    tp_mad        = tp_cci.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    df['CCI']     = (tp_cci - tp_sma) / (0.015 * tp_mad.replace(0, np.nan))

    # VWAP Sapması — günlük fiyatın kümülatif VWAP'tan sapması
    df['VWAP_Dev'] = (close - df['VWAP']) / df['VWAP'].replace(0, np.nan)

    # 52 Hafta Yüksek/Düşük Mesafesi (momentum faktörü)
    high52 = high.rolling(252).max()
    low52  = low.rolling(252).min()
    df['Dist_52W_High'] = (close - high52) / high52.replace(0, np.nan)   # negatif: tepeden uzaklık
    df['Dist_52W_Low']  = (close - low52)  / low52.replace(0, np.nan)    # pozitif: dipten uzaklık

    # Hacim Ağırlıklı RSI
    vol_weight    = volume / volume.rolling(14).mean().replace(0, np.nan)
    vw_up         = (delta.clip(lower=0) * vol_weight)
    vw_down       = (-delta.clip(upper=0) * vol_weight)
    vw_ema_up     = vw_up.ewm(alpha=1/14, adjust=False).mean()
    vw_ema_down   = vw_down.ewm(alpha=1/14, adjust=False).mean()
    df['Vol_RSI'] = 100 - (100 / (1 + vw_ema_up / vw_ema_down.replace(0, np.nan)))

    # ── 12. ASO (Average Sentiment Oscillator) ───────────────────────────────
    # Matriks Indicator Builder formülünden Python'a çevrildi.
    # İki katmanlı boğa/ayı baskısı ölçer: mum-içi (intrabar) + dönemsel (group)
    aso_length = 20

    # Mum-içi aralık
    intrarange = high - low
    # Fix #3: Doji mumda 0/1 yerine NaN kullan; anlamsız değer üretimi önlenir
    K1 = intrarange.where(intrarange > 0, np.nan)

    # Dönemsel (group) aralık
    grouplow   = low.rolling(aso_length).min()
    grouphigh  = high.rolling(aso_length).max()
    groupopen  = open_.shift(aso_length - 1)
    grouprange = grouphigh - grouplow
    K2 = grouprange.where(grouprange > 0, np.nan)

    # Boğa gücü
    intrabarbulls = (((close - low) + (high - open_)) / 2 * 100) / K1
    groupbulls    = (((close - grouplow) + (grouphigh - groupopen)) / 2 * 100) / K2

    # Ayı gücü
    intrabarbears = (((high - close) + (open_ - low)) / 2 * 100) / K1
    groupbears    = (((grouphigh - close) + (groupopen - grouplow)) / 2 * 100) / K2

    # Mode=0: İkisinin ortalaması (hem mum-içi hem dönemsel)
    temp_bulls = (intrabarbulls + groupbulls) / 2
    temp_bears = (intrabarbears + groupbears) / 2

    # SMA ile düzleştirme
    df['ASO_Bulls'] = temp_bulls.rolling(aso_length).mean()
    df['ASO_Bears'] = temp_bears.rolling(aso_length).mean()
    df['ASO_Diff']  = df['ASO_Bulls'] - df['ASO_Bears']

    # Cross sinyali: Bulls Bears'ı yukarı keserse +1, aşağı keserse -1
    aso_prev_diff = df['ASO_Diff'].shift(1)
    df['ASO_Cross'] = np.where(
        (aso_prev_diff <= 0) & (df['ASO_Diff'] > 0),  1,   # Bullish cross
        np.where(
            (aso_prev_diff >= 0) & (df['ASO_Diff'] < 0), -1,  # Bearish cross
            0
        )
    )

    return df


# ──────────────────────────────────────────────────────────────────────────────
# GÖRELİ GÜÇ (RELATIVE STRENGTH VS BENCHMARK INDEX)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def add_relative_strength(df: pd.DataFrame, ticker_symbol: str) -> pd.DataFrame:
    """
    Hissenin benchmark (SPY / XU100.IS / BTC-USD) karşısındaki göreli gücünü hesaplar.
    Başarısız olursa RS sütunlarını 0 ile doldurur (sessizce).
    Benchmark, df'nin tamamını kapsayacak kadar geriden indirilir; kısa kalırsa sütunların
    çoğu NaN olur ve train_ml_model bu özellikleri eler.
    """
    bench_ticker = {'bist': 'XU100.IS', 'crypto': 'BTC-USD'}.get(
        detect_market_type(ticker_symbol), 'SPY')

    try:
        bench_start = (pd.Timestamp(df.index[0]) - pd.Timedelta(days=45)).strftime('%Y-%m-%d')
        raw = None
        for _attempt in range(3):   # yfinance 1.2.0 intermittent TypeError icin retry
            try:
                raw = yf.download(bench_ticker, start=bench_start, interval='1d', progress=False)
                if raw is not None and not raw.empty:
                    break
            except (TypeError, Exception):
                import time; time.sleep(0.5)
        if raw is None or raw.empty:
            raise ValueError("Benchmark verisi alinamadi")
        if isinstance(raw.columns, pd.MultiIndex):
            if 'Ticker' in raw.columns.names:
                raw.columns = raw.columns.droplevel('Ticker')
            else:
                raw.columns = raw.columns.droplevel(1)
        # Benchmark'ın kapalı olduğu günlerde son kapanış geçerlidir (ffill yalnızca geriye bakar)
        bench_close  = clean_prices(raw)['Close'].reindex(df.index, method='ffill')
        bench_ret_20 = bench_close.pct_change(20)
        bench_ret_5  = bench_close.pct_change(5)
        df['RS_Index']       = df['Close'].pct_change(20) - bench_ret_20
        df['RS_Index_Short'] = df['Close'].pct_change(5)  - bench_ret_5
    except Exception:
        df['RS_Index']       = 0.0
        df['RS_Index_Short'] = 0.0
    return df


# ──────────────────────────────────────────────────────────────────────────────
# MAKİNE ÖĞRENMESİ — WALK-FORWARD + PIYASA BAZLI MODEL
# ──────────────────────────────────────────────────────────────────────────────

# Piyasaya göre varsayılan parametreler
_MARKET_DEFAULTS = {
    'us':     {'horizon': 5, 'threshold': 0.02, 'n_est': 200, 'depth': 8},
    'bist':   {'horizon': 5, 'threshold': 0.03, 'n_est': 200, 'depth': 8},
    'crypto': {'horizon': 3, 'threshold': 0.03, 'n_est': 200, 'depth': 10},
}

# Her piyasaya özel feature ağırlık seti
_FEATURE_SETS = {
    'base': [
        'SMA_20', 'SMA_50', 'RSI', 'MACD', 'MACD_Signal', 'ATR', 'OBV',
        'Return_1D', 'Return_3D', 'Return_5D', 'Return_10D', 'Return_20D',
        'Volatility_20', 'Trend_Strength', 'Price_vs_SMA20', 'Price_vs_SMA50',
        'BB_Position', 'Volume_Ratio', 'ATR_Pct',
        'ADX', 'Stoch_K', 'Stoch_D',
        'Volume_Spike',
        'ASO_Bulls', 'ASO_Bears', 'ASO_Diff', 'ASO_Cross',  # ASO sentiment
        # Fix #12: Yeni indikatörler
        'Williams_R', 'CCI', 'VWAP_Dev',
        'Dist_52W_High', 'Dist_52W_Low',
        'Vol_RSI',
    ],
    'gap': ['Gap_Pct', 'OpenClose_Pct', 'HighLow_Range_Pct'],   # BIST & kripto için önemli
    'rs':  ['RS_Index', 'RS_Index_Short'],                        # Benchmark RS (varsa)
}


# Arayüz donmasın diye bir çekirdek boşta bırakılır
_N_JOBS = max(1, (os.cpu_count() or 2) - 1)


@st.cache_data(ttl=900)
def train_ml_model(df, horizon: int = 5, threshold: float = 0.02, market_type: str = 'us',
                   validate: bool = True, return_details: bool = False):
    """
    RF + ExtraTrees (+LightGBM) walk-forward ensemble tahmini.

    Dönüş: (yükseliş olasılığı %, OOS doğruluk %). return_details=True ise sözlük döner:
    naif taban doğruluğu, pozitif oranı, "yükselir" denen OOS günlerdeki isabet.

    Olasılık, walk-forward katlarının OOS tahminleriyle isotonic regresyon ile kalibre
    edilir; yeterli OOS örneği yoksa ham ensemble skoru döner (calibrated=False).
    Ham skor sınıf ağırlıklandırması yüzünden %50'ye doğru şişiktir, olasılık gibi okunmamalı.

    validate=False: walk-forward doğrulama atlanır, yalnızca son model eğitilip
    ham skor döner (doğruluk = NaN). Taramalarda ~10 kat daha hızlıdır.
    """
    ml_df = df.copy()

    # ── Lag Features ekle (momentum hafızası için) ─────────────────────────
    _lag_source_cols = ['RSI', 'MACD', 'Volume_Ratio', 'ADX', 'Stoch_K', 'ATR_Pct']
    for col in _lag_source_cols:
        if col in ml_df.columns:
            for lag in [1, 3, 5]:
                ml_df[f'{col}_lag{lag}'] = ml_df[col].shift(lag)

    # ── Feature seti ─────────────────────────────────────────────────────────
    features = list(_FEATURE_SETS['base'])
    features += _FEATURE_SETS['gap']          # Tüm piyasalar için faydalı
    # RS feature varsa ekle (add_relative_strength çağrılmışsa bulunur)
    rs_available = [f for f in _FEATURE_SETS['rs'] if f in ml_df.columns]
    features += rs_available
    # Lag features ekle
    lag_features = [f'{col}_lag{lag}' for col in _lag_source_cols
                    for lag in [1, 3, 5] if f'{col}_lag{lag}' in ml_df.columns]
    features += lag_features

    # Yalnızca df'te var olan feature'ları kullan ve çok fazla NaN barındıranları ele (kısa seriler için, örn. Dist_52W_High)
    features = [f for f in features if f in ml_df.columns and ml_df[f].isna().sum() < 0.5 * len(ml_df)]

    # ── Hedef Değişken: horizon gün içinde threshold üstü getiri ─────────────
    # "Yarın artar mı?" → "N gün içinde %X+ hareket eder mi?"
    future_return = ml_df['Close'].shift(-horizon) / ml_df['Close'] - 1
    ml_df['Target'] = np.where(future_return > threshold, 1, 0)
    ml_df.loc[future_return.isna(), 'Target'] = np.nan

    ml_df = ml_df.dropna(subset=features).copy()

    if len(ml_df) < 60:
        raise ValueError("ML modeli için yeterli temiz veri yok. En az 60 satır gerekli.")

    # Son gün için tahmin verisi
    prediction_data = ml_df[features].iloc[-1].values.reshape(1, -1)

    ml_df = ml_df.iloc[:-horizon]          # son horizon satır hedef bilinemiyor
    ml_df = ml_df.dropna(subset=['Target'])

    if len(ml_df) < 50:
        raise ValueError("ML eğitimi için yeterli geçmiş veri yok.")

    X = ml_df[features]
    y = ml_df['Target']

    if y.nunique() < 2:
        raise ValueError("ML modeli eğitilemiyor; tüm eğitim verisi tek yönlü.")

    # ── Model parametreleri (piyasaya göre) ──────────────────────────────────
    cfg = _MARKET_DEFAULTS.get(market_type, _MARKET_DEFAULTS['us'])
    n_est = cfg['n_est']
    depth = cfg['depth']

    # Doğrulama katlarında yarı sayıda ağaç: doğruluk tahmini için yeterli, ~2x hızlı.
    # Son (tahmin) modeli tam ağaç sayısıyla eğitilir.
    fold_n_est = max(60, n_est // 2)

    def _make_rf(n=n_est):
        return RandomForestClassifier(
            n_estimators=n, max_depth=depth, min_samples_leaf=4,
            class_weight='balanced_subsample', random_state=42, n_jobs=_N_JOBS)

    def _make_et(n=n_est):
        return ExtraTreesClassifier(
            n_estimators=n, max_depth=depth, min_samples_leaf=4,
            class_weight='balanced', random_state=42, n_jobs=_N_JOBS)

    def _make_lgbm(n=n_est):
        if not _LGBM_AVAILABLE:
            return None
        return lgb.LGBMClassifier(
            n_estimators=n, max_depth=depth, min_child_samples=4,
            class_weight='balanced', random_state=42, n_jobs=_N_JOBS,
            verbosity=-1, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)

    # ── Walk-Forward Validation (rolling window) ──────────────────────────────
    if market_type == 'crypto':
        TRAIN_WINDOW = min(126, int(len(X) * 0.6))
    else:
        TRAIN_WINDOW = min(252, int(len(X) * 0.6))
    TEST_WINDOW  = max(10, min(21, int(len(X) * 0.1)))

    fold_scores = []
    # OOS kayıtları: kalibrasyon ve naif taban karşılaştırması için
    oos_probs, oos_true, oos_naive = [], [], []

    def _record_oos(avg_prob, y_tr, y_te):
        # Naif tahmin: eğitim penceresindeki çoğunluk sınıfını her gün söylemek
        oos_probs.extend(np.asarray(avg_prob, dtype=float))
        oos_true.extend(y_te.astype(int).values)
        oos_naive.extend([int(y_tr.mean() >= 0.5)] * len(y_te))

    def _safe_prob_up(model, X_input) -> np.ndarray:
        classes = list(model.classes_)
        probs   = model.predict_proba(X_input)
        if 1 not in classes:
            return np.zeros(probs.shape[0])
        if 0 not in classes:
            return np.ones(probs.shape[0])
        return probs[:, classes.index(1)]

    # ── Walk-Forward Validation ───────────────────────────────────────────────
    idx = TRAIN_WINDOW
    lgbm_model = _make_lgbm()

    # Purge boşluğu: eğitim penceresinin son `horizon` satırının hedefi test
    # dönemindeki fiyatlara bakar; bu satırlar atılmazsa OOS doğruluk şişer.
    purge = max(1, int(horizon))
    while validate and idx + TEST_WINDOW <= len(X):
        X_tr = X.iloc[idx - TRAIN_WINDOW : idx - purge]
        y_tr = y.iloc[idx - TRAIN_WINDOW : idx - purge]
        X_te = X.iloc[idx : idx + TEST_WINDOW]
        y_te = y.iloc[idx : idx + TEST_WINDOW]

        # Test penceresinin tek sınıf olması sorun değil (doğruluk yine ölçülür);
        # bu pencereleri atlamak sessiz dönemleri testten çıkarıp sonucu çarpıtır.
        if y_tr.nunique() < 2:
            idx += TEST_WINDOW
            continue

        rf = _make_rf(fold_n_est)
        et = _make_et(fold_n_est)
        rf.fit(X_tr, y_tr)
        et.fit(X_tr, y_tr)

        if lgbm_model is not None:
            lgbm_fold = _make_lgbm(fold_n_est)
            try:
                lgbm_fold.fit(X_tr, y_tr)
                lgbm_prob = _safe_prob_up(lgbm_fold, X_te)
                avg_prob  = (_safe_prob_up(rf, X_te) + _safe_prob_up(et, X_te) + lgbm_prob) / 3
            except Exception:
                avg_prob  = (_safe_prob_up(rf, X_te) + _safe_prob_up(et, X_te)) / 2
        else:
            avg_prob  = (_safe_prob_up(rf, X_te) + _safe_prob_up(et, X_te)) / 2

        ensemble_pred = (avg_prob >= 0.5).astype(int)
        fold_scores.append(accuracy_score(y_te, ensemble_pred))
        _record_oos(avg_prob, y_tr, y_te)
        idx += TEST_WINDOW

    if validate and not fold_scores:
        cv_splits = min(5, max(3, len(X) // 40))
        tscv = TimeSeriesSplit(n_splits=cv_splits, gap=purge)
        for tr_idx, te_idx in tscv.split(X):
            X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
            y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
            if y_tr.nunique() < 2:
                continue
            rf = _make_rf(fold_n_est)
            et = _make_et(fold_n_est)
            rf.fit(X_tr, y_tr)
            et.fit(X_tr, y_tr)

            if _LGBM_AVAILABLE:
                try:
                    lgbm_ts = _make_lgbm(fold_n_est)
                    lgbm_ts.fit(X_tr, y_tr)
                    lgbm_prob = _safe_prob_up(lgbm_ts, X_te)
                    avg_prob  = (_safe_prob_up(rf, X_te) + _safe_prob_up(et, X_te) + lgbm_prob) / 3
                except Exception:
                    avg_prob = (_safe_prob_up(rf, X_te) + _safe_prob_up(et, X_te)) / 2
            else:
                avg_prob = (_safe_prob_up(rf, X_te) + _safe_prob_up(et, X_te)) / 2
            fold_scores.append(accuracy_score(y_te, (avg_prob >= 0.5).astype(int)))
            _record_oos(avg_prob, y_tr, y_te)

    if validate and not fold_scores:
        raise ValueError("ML çapraz doğrulama için yeterli sınıf çeşitliliği bulunamadı.")

    rf_final = _make_rf()
    et_final = _make_et()
    rf_final.fit(X, y)
    et_final.fit(X, y)

    rf_up = _safe_prob_up(rf_final, prediction_data)[0]
    et_up = _safe_prob_up(et_final, prediction_data)[0]

    lgbm_up = 0.0
    n_models = 2
    if _LGBM_AVAILABLE:
        try:
            lgbm_final = _make_lgbm()
            lgbm_final.fit(X, y)
            lgbm_up = _safe_prob_up(lgbm_final, prediction_data)[0]
            n_models = 3
        except Exception:
            pass

    raw_up   = float((rf_up + et_up + lgbm_up) / n_models)
    accuracy = float(np.mean(fold_scores) * 100) if fold_scores else float('nan')

    p_oos = np.asarray(oos_probs, dtype=float)
    t_oos = np.asarray(oos_true, dtype=int)
    calibrated = False
    up_probability = raw_up * 100
    # Doğrulama katları yarı sayıda ağaçla eğitildi; son modelin skoru bu eğriye
    # yaklaşık olarak oturur. En az 100 OOS gün ve iki sınıf yoksa kalibre edilmez.
    if len(p_oos) >= 100 and len(np.unique(t_oos)) == 2:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip')
        iso.fit(p_oos, t_oos)
        up_probability = float(iso.predict([raw_up])[0]) * 100
        calibrated = True

    if not return_details:
        return up_probability, accuracy

    details = {
        'up_prob': up_probability,
        'raw_up_prob': raw_up * 100,
        'calibrated': calibrated,
        'accuracy': accuracy,
        'baseline_accuracy': float('nan'),
        'base_rate': float(y.mean() * 100),
        'precision_up': float('nan'),
        'n_up_calls': 0,
        'oos_base_rate': float('nan'),
        'n_oos': int(len(p_oos)),
    }
    if len(p_oos):
        up_calls = p_oos >= 0.5
        details.update({
            # Fold doğrulukları gün sayısıyla orantılı olduğu için havuzlanmış taban da karşılaştırılabilir
            'baseline_accuracy': float((np.asarray(oos_naive) == t_oos).mean() * 100),
            'precision_up': float(t_oos[up_calls].mean() * 100) if up_calls.any() else float('nan'),
            'n_up_calls': int(up_calls.sum()),
            'oos_base_rate': float(t_oos.mean() * 100),
        })
    return details


def get_risk_management(current_price, atr_value):
    """ATR tabanlı dinamik stop-loss ve take-profit hesaplar."""
    stop_loss   = current_price - (1.5 * atr_value)
    take_profit = current_price + (2.0 * atr_value)
    return stop_loss, take_profit


SCREEN_MAX_RSI = 70.0
SCREEN_VALIDATE = 10  # tarama sonunda geçmiş sınaması yapılan en yüksek skorlu hisse sayısı


def _validate_champions(champions, histories, market_type):
    """En yüksek skorlu hisselerde modeli geçmişte sınar; naif tahmini geçemeyen güvenilir sayılmaz.

    Ölçüt tek hisse sayfasıyla aynıdır: doğruluk naif tahminden en az 3 puan yüksek ve olasılık kalibre.
    """
    champions = sorted(champions, key=lambda c: -c["Prob"])[:SCREEN_VALIDATE]
    cfg = _MARKET_DEFAULTS.get(market_type, _MARKET_DEFAULTS['us'])

    def one(c):
        c.update({"Reliable": False, "Accuracy": None, "Baseline": None})
        try:
            r = train_ml_model(histories[c["Ticker"]], horizon=cfg['horizon'], threshold=cfg['threshold'],
                               market_type=market_type, return_details=True)
            c.update({"Accuracy": r["accuracy"], "Baseline": r["baseline_accuracy"],
                      "Reliable": bool(r["calibrated"] and r["accuracy"] - r["baseline_accuracy"] >= 3)})
        except Exception:
            pass  # sınanamayan hisse güvenilir sayılmaz

    with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as ex:
        list(ex.map(one, champions))
    return champions


SCAN_WORKERS = 4  # modeller de çok çekirdekli çalıştığı için düşük tutulur


def _ml_scan(tickers, histories, min_prob, market_type):
    """Hisseleri paralel olarak hızlı ML elemesinden geçirir. Dönüş: (adaylar, hatalar)."""
    def one(t):
        try:
            return fast_ml_filter(histories[t], min_prob=min_prob, market_type=market_type)
        except Exception as exc:
            return False, 0, 0, str(exc)

    with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as ex:
        rows = list(zip(tickers, ex.map(one, tickers)))
    champions = [{"Ticker": t, "Prob": prob, "RSI": rsi, "Price": float(histories[t]['Close'].iloc[-1])}
                 for t, (ok, prob, rsi, _) in rows if ok]
    return champions, [f"{t}: {err}" for t, (*_, err) in rows if err]


def fast_ml_filter(df, min_prob=52.0, market_type='us'):
    """Tarama için hızlı ML filtresi: walk-forward doğrulama yapılmaz (validate=False)."""
    try:
        df = calculate_technical_indicators(df)
        ml_features = ['SMA_20', 'SMA_50', 'RSI', 'MACD', 'MACD_Signal', 'ATR', 'OBV',
                       'ADX', 'Stoch_K', 'Stoch_D', 'Gap_Pct', 'OpenClose_Pct', 'Volume_Spike']
        available   = [f for f in ml_features if f in df.columns]
        df_clean    = df.dropna(subset=available)
        if df_clean.empty:
            return False, 0, 0, "Temiz teknik veri bulunamadi."
        last_rsi = df_clean['RSI'].iloc[-1]
        if last_rsi >= SCREEN_MAX_RSI:
            return False, 0, last_rsi, None  # aşırı alım bölgesi: modele gerek yok
        cfg       = _MARKET_DEFAULTS.get(market_type, _MARKET_DEFAULTS['us'])
        up_prob, _ = train_ml_model(df, horizon=cfg['horizon'], threshold=cfg['threshold'],
                                    market_type=market_type, validate=False)
        return (True, up_prob, last_rsi, None) if up_prob >= min_prob else (False, up_prob, last_rsi, None)
    except Exception as exc:
        return False, 0, 0, str(exc)


def _batch_history(tickers, period="2y"):
    """Birden çok sembolün günlük geçmişini TEK yfinance isteğiyle (paralel thread'lerle) indirir.

    Dönüş: {ticker: DataFrame}. Toplu indirmede eksik kalan semboller fetch_data ile tek tek denenir.
    """
    out = {}
    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        return out
    try:
        raw = yf.download(tickers, period=period, interval="1d", group_by="ticker",
                          threads=True, progress=False)
        for t in tickers:
            try:
                sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                sub = sub.dropna(subset=['Close'])
                if not sub.empty:
                    out[t] = clean_prices(sub)
            except Exception:
                pass
    except Exception:
        pass
    for t in tickers:
        if t not in out:
            try:
                out[t], _ = fetch_data(t, period=period)
            except Exception:
                pass
    return out


def _bist_fundamentals(bp, symbol, pe_max=None, market_cap_min=None):
    """borsapy (İş Yatırım) ile tek BIST hissesinin F/K, piyasa değeri ve ortaklık oranları.

    Dönüş: (geçti_mi, veri). İstenen filtre veri olmadığı için uygulanamazsa hisse geçmiş sayılmaz ve
    veri['Hata'] dolar. fast_info kullanılmaz: aynı dört sayı için hisse başına üç ayrı istek yapıyor.
    """
    data = {"Yabancı Oranı": "%-"}
    if bp is None:
        return True, data
    try:
        m = bp.Ticker(symbol)._get_isyatirim().get_company_metrics(symbol)
        pe, mcap = m.get("pe_ratio"), m.get("market_cap") or 0
        if pe_max and (pe is None or pe > pe_max or pe <= 0):
            return False, data
        if market_cap_min and mcap < market_cap_min * 1e6:
            return False, data
        data["Yabancı Oranı"] = f"%{m['foreign_ratio']:.2f}" if m.get("foreign_ratio") else "%-"
        data["Halka Açıklık"] = f"%{m['free_float']:.2f}" if m.get("free_float") else "%-"
        data["F/K"] = f"{pe:.2f}" if pe else "N/A"
    except Exception as exc:
        data["Hata"] = f"temel veri alınamadı ({str(exc)[:60]})"
        return not (pe_max or market_cap_min), data
    return True, data


def _last_dividend(bp, symbol) -> str:
    try:
        divs = bp.Ticker(symbol).dividends
        return f"{divs['Amount'].iloc[0]:.2f} TL" if divs is not None and not divs.empty else "Yok"
    except Exception:
        return "Bilinmiyor"


def screen_bist_stocks(index_name='XU100', max_price=500.0, min_prob=52.0, pe_max=None, market_cap_min=None):
    """BIST endeks bileşenlerini canlı çeker ve gelişmiş filtrelerle tarar.

    Hız: temel veriler paralel, fiyat geçmişi tek toplu istekle çekilir; ML yalnızca
    tahmin modunda (walk-forward doğrulamasız) çalışır.

    Dönüş: (champions, scan_errors, notice)  — notice, endeks listesi
    alınamadığında kullanıcıya gösterilecek uyarı ya da None.
    """
    scan_errors, notice = [], None
    _fallback = ['THYAO', 'TUPRS', 'ASELS', 'KCHOL', 'GARAN', 'EREGL', 'ISCTR']
    bp = None
    try:
        import borsapy as bp
        idx = bp.Index(index_name)
        bist_universe = idx.component_symbols
        if not bist_universe:
            raise ValueError("endeks bileşen listesi boş döndü")
    except Exception as e:
        bist_universe = _fallback
        notice = (f"{index_name} bileşen listesi alınamadı ({str(e)[:80]}). Endeks yerine yalnızca "
                  f"{len(_fallback)} büyük BIST hissesi tarandı. Tam tarama için 'borsapy' paketini kurun.")
    if (pe_max or market_cap_min) and bp is None:
        notice = (notice or "") + " F/K ve piyasa değeri filtreleri 'borsapy' olmadan uygulanamıyor."

    # 1) Fiyat geçmişi tek toplu istekle; fiyat filtresi ağ isteği yapan adımlardan önce uygulanır
    histories = _batch_history([f"{s}.IS" for s in bist_universe], period="2y")
    affordable = []
    for s in bist_universe:
        hist = histories.get(f"{s}.IS")
        if hist is None or hist.empty:
            scan_errors.append(f"{s}: veri yok")
        elif 0 < float(hist['Close'].iloc[-1]) <= max_price:
            affordable.append(s)

    # 2) Temel veriler paralel
    with ThreadPoolExecutor(max_workers=8) as ex:
        fundamentals = dict(zip(affordable, ex.map(
            lambda s: _bist_fundamentals(bp, s, pe_max, market_cap_min), affordable)))
    scan_errors += [f"{s}: {d['Hata']}" for s, (_, d) in fundamentals.items() if d.get("Hata")]
    passed = [f"{s}.IS" for s in affordable if fundamentals[s][0]]

    # 3) Hızlı ML elemesi, ardından en yüksek skorluların geçmiş sınaması
    champions, ml_errors = _ml_scan(passed, histories, min_prob, 'bist')
    champions = _validate_champions(champions, histories, 'bist')
    with ThreadPoolExecutor(max_workers=8) as ex:
        divs = list(ex.map(lambda c: _last_dividend(bp, c["Ticker"].removesuffix(".IS")), champions))
    for c, div in zip(champions, divs):
        c["Borsapy"] = {"Son Temettü": div, **fundamentals[c["Ticker"].removesuffix(".IS")][1]}
    return champions, scan_errors + ml_errors, notice


# Finviz erişilemezse taranacak yedek evren (yüksek likiditeli ABD hisseleri)
_US_FALLBACK_UNIVERSE = [
    'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'TSLA', 'AMD', 'INTC', 'NFLX',
    'JPM', 'BAC', 'WFC', 'XOM', 'CVX', 'PFE', 'KO', 'PEP', 'DIS', 'NKE',
    'F', 'GM', 'T', 'VZ', 'UBER', 'PLTR', 'SOFI', 'NIO', 'SNAP', 'RIVN',
]


def _price_filter_ok(price: float, price_filter: str) -> bool:
    """'Under $5' / 'Over $10' / 'Any' biçimindeki Finviz fiyat filtresini uygular."""
    m = re.match(r'(Under|Over)\s*\$(\d+(?:\.\d+)?)', price_filter or '')
    if not m:
        return True
    limit = float(m.group(2))
    return price < limit if m.group(1) == 'Under' else price > limit


def screen_us_stocks(price_filter='Under $5', sector_filter='Any', min_prob=52.0, limit=50):
    """ABD hisselerini Finviz ile filtreler; Finviz erişilemezse yedek evrene geçer.

    Dönüş: (champions, scan_errors, notice)  — notice, kullanıcıya gösterilecek
    önemli bilgi (örn. Finviz engeli) ya da None.
    """
    notice = None
    try:
        from finvizfinance.screener.overview import Overview
        foverview = Overview()
        f_dict = {'Price': price_filter}
        if sector_filter != 'Any': f_dict['Sector'] = sector_filter
        foverview.set_filter(filters_dict=f_dict)
        df_fv   = foverview.screener_view(limit=limit, verbose=0)
        tickers = df_fv['Ticker'].head(limit).tolist()
    except Exception as exc:
        tickers = list(_US_FALLBACK_UNIVERSE)
        notice = (f"Finviz şu an erişilemiyor ({str(exc)[:80]}). Yedek listedeki "
                  f"{len(tickers)} büyük ABD hissesi tarandı"
                  + ("; sektör filtresi bu modda uygulanamıyor." if sector_filter != 'Any' else "."))

    histories = _batch_history(tickers, period="2y")
    scan_errors, passed = [], []
    for t in tickers:
        hist = histories.get(t)
        if hist is None or hist.empty:
            scan_errors.append(f"{t}: veri yok")
        elif not notice or _price_filter_ok(float(hist['Close'].iloc[-1]), price_filter):
            passed.append(t)
    champions, ml_errors = _ml_scan(passed, histories, min_prob, 'us')
    return _validate_champions(champions, histories, 'us'), scan_errors + ml_errors, notice


def calculate_portfolio_optimization(tickers, period="1y"):
    """Maksimum Sharpe ve minimum varyans portföylerini sayısal eniyileme ile bulur (aynı veri aynı sonucu verir).

    Grafikteki 5000 rastgele dağılım yalnızca görseldir.

    Yalnızca bütün sembollerin fiyatı olan ortak günler kullanılır. 'return' geçmişin bileşik
    getirisinin yıllığa çevrilmiş hali, 'period_return' ise dönemde gerçekleşen bileşik getiridir
    (ağırlıklar her gün sabit tutulur, işlem maliyeti yoktur). İkisi de tahmin değildir.
    """
    closes = {}
    for t in tickers:
        t_fmt = t.upper().strip()
        try:
            df, final_t = fetch_data(t_fmt, period=period)
            if not df.empty:
                closes[final_t] = df['Close']
        except Exception: continue
    valid_tickers = list(closes)
    if len(valid_tickers) < 2:
        return {"error": "Portföy analizi için en az 2 geçerli hisse/kripto sembolü gereklidir.", "valid_tickers": valid_tickers}
    # Önce ortak günlere inilir, sonra getiri hesaplanır. Ters sırada, borsaların farklı
    # tatil günlerindeki fiyat hareketleri kaybolur ve dönem getirisi yanlış çıkar.
    prices  = pd.DataFrame(closes).dropna()
    returns = prices.pct_change().dropna()
    if len(returns) < 20:
        return {"error": "Sembollerin ortak fiyat geçmişi çok kısa (en az 20 işlem günü gerekir).", "valid_tickers": valid_tickers}
    years        = (prices.index[-1] - prices.index[0]).days / 365.25
    per_year     = len(returns) / years
    mean_returns = returns.mean() * per_year
    cov_matrix   = returns.cov() * per_year
    n_ports      = 5000
    results      = np.zeros((3, n_ports))
    period_rets  = np.zeros(n_ports)
    weights_rec  = []
    rng          = np.random.default_rng(0)
    from scipy.optimize import minimize
    mu, cov      = mean_returns.values, cov_matrix.values
    # Risksiz getiri: sepet tümüyle TL ise TL faizi, değilse ABD hazine bonosu
    cash         = cash_returns(tuple(prices.index), 'TL' if all(detect_market_type(t) == 'bist' for t in valid_tickers) else '$')
    risk_free    = float(cash.sum() / years) if cash is not None else 0.0
    equal        = np.full(len(valid_tickers), 1 / len(valid_tickers))

    def _solve(objective):
        r = minimize(objective, equal, method='SLSQP', bounds=[(0, 1)] * len(equal),
                     constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1}, options={'ftol': 1e-10})
        w = np.clip(r.x, 0, None)
        return w / w.sum()

    solved = [_solve(lambda w: -(w @ mu - risk_free) / np.sqrt(w @ cov @ w)),
              _solve(lambda w: (w @ cov @ w) * 100)]
    for i in range(n_ports):
        w = solved[i] if i < 2 else rng.dirichlet(np.ones(len(valid_tickers)))
        weights_rec.append(w)
        period_rets[i] = np.prod(1 + returns.values @ w) - 1
        results[0, i] = (1 + period_rets[i]) ** (1 / years) - 1
        results[1, i] = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
        results[2, i] = (np.sum(mean_returns * w) - risk_free) / results[1, i]

    def _portfolio(k):
        return {"return": results[0, k], "period_return": period_rets[k], "volatility": results[1, k],
                "sharpe": results[2, k], "weights": dict(zip(valid_tickers, weights_rec[k]))}

    return {
        "valid_tickers": valid_tickers, "results": results, "risk_free": risk_free,
        "start": prices.index[0], "end": prices.index[-1], "years": years, "n_days": len(returns),
        # Verisi en geç başlayan sembol: ortak dönemi kısaltan odur
        "shortest_ticker": max(closes, key=lambda t: closes[t].index[0]),
        "max_sharpe": _portfolio(np.argmax(results[2])),
        "min_vol": _portfolio(np.argmin(results[1])),
    }


def calculate_fibonacci_and_patterns(df):
    from scipy.signal import argrelextrema
    recent_df = df.iloc[-100:] if len(df) > 100 else df
    max_price = recent_df['High'].max()
    min_price = recent_df['Low'].min()
    diff      = max_price - min_price
    fib_levels = {"100% (Tepe)": max_price, "78.6%": max_price - 0.214 * diff, "61.8% (Altın Oran)": max_price - 0.382 * diff, "50.0%": max_price - 0.5 * diff, "38.2%": max_price - 0.618 * diff, "23.6%": max_price - 0.764 * diff, "0% (Dip)": min_price}
    prices, patterns = recent_df['Close'].values, []
    peaks, troughs = argrelextrema(prices, np.greater, order=5)[0], argrelextrema(prices, np.less, order=5)[0]
    if len(peaks) >= 2:
        if abs(prices[peaks[-2]] - prices[peaks[-1]]) / prices[peaks[-2]] < 0.02: patterns.append("**Olası İkili Tepe Formasyonu**")
    if len(troughs) >= 2:
        if abs(prices[troughs[-2]] - prices[troughs[-1]]) / prices[troughs[-2]] < 0.02: patterns.append("**Olası İkili Dip Formasyonu**")
    if not patterns: patterns.append("Keskin bir formasyon tespit edilmedi.")
    return fib_levels, patterns


def fetch_kap_news_rss(ticker):
    url = f"https://news.google.com/rss/search?q={ticker.replace('.IS', '')}+site:kap.org.tr&hl=tr&gl=TR&ceid=TR:tr"
    news_list = []
    try:
        r = requests.get(url, timeout=5)
        root = ET.fromstring(r.content)
        for item in root.findall('.//item')[:10]: news_list.append({"title": item.find('title').text, "link": item.find('link').text, "source": "KAP"})
    except: pass
    return news_list

def fetch_tradingview_news(ticker):
    url = f"https://news.google.com/rss/search?q={ticker.replace('.IS', '')}+site:tradingview.com&hl=tr&gl=TR&ceid=TR:tr"
    news_list = []
    try:
        r = requests.get(url, timeout=5)
        root = ET.fromstring(r.content)
        for item in root.findall('.//item')[:10]: news_list.append({"title": item.find('title').text, "link": item.find('link').text, "source": "TradingView"})
    except: pass
    return news_list

def fetch_midas_news(ticker):
    url = f"https://news.google.com/rss/search?q={ticker.replace('.IS', '')}+site:getmidas.com&hl=tr&gl=TR&ceid=TR:tr"
    news_list = []
    try:
        r = requests.get(url, timeout=5)
        root = ET.fromstring(r.content)
        for item in root.findall('.//item')[:10]: news_list.append({"title": item.find('title').text, "link": item.find('link').text, "source": "Midas"})
    except: pass
    return news_list

@st.cache_data(ttl=1800, show_spinner=False)
def get_finbert_sentiment(ticker_symbol):
    """FinBERT duygu analizi — paralel çeviri + toplu (batch) inference.

    Dönüş: (skor, haberler). Haber yoksa skor None; hata olursa RuntimeError.
    30 dk önbelleklidir: aynı hisse için haber çekme/çeviri/model tekrar çalışmaz.
    """
    all_news = []
    if ".IS" in ticker_symbol: all_news.extend(fetch_kap_news_rss(ticker_symbol))
    all_news.extend(fetch_tradingview_news(ticker_symbol))
    all_news.extend(fetch_midas_news(ticker_symbol))
    # Yahoo başta: çeviri gerektirmez ve aşağıdaki 15 haber sınırında kesilmez
    all_news = [{"title": item['title'], "link": item['link'], "source": "Yahoo Finance"}
                for item in yahoo_news_items(ticker_symbol, limit=5)] + all_news
    if not all_news: return None, []
    try:
        pipe = get_sentiment_pipeline()
        articles_to_process = all_news[:15]  # biraz daha geniş havuz al

        # Bütün başlıklar tek istekte çevrilir; ayrı ayrı istek Google'ın saniyede 5 sınırına takılıyordu.
        # Yahoo başlıkları zaten İngilizcedir; çeviri reddedilirse skor yalnızca onlardan hesaplanır.
        english = [{**a, '_translated': a['title']} for a in articles_to_process if a['source'] == "Yahoo Finance"]
        foreign = [a for a in articles_to_process if a['source'] != "Yahoo Finance"]
        translated_articles, skipped = list(english), 0
        if foreign:
            titles = [" ".join(a['title'].split()) for a in foreign]
            try:
                lines = (GoogleTranslator(source="auto", target="en").translate("\n".join(titles)) or "").split("\n")
                if len(lines) != len(titles):
                    raise RuntimeError("çeviri satırları başlıklarla eşleşmedi")
                translated_articles += [{**a, '_translated': t.strip()} for a, t in zip(foreign, lines)
                                        if len(t.strip()) > 2]
            except Exception:
                skipped = len(foreign)

        if not translated_articles:
            raise RuntimeError("haber başlıkları çevrilemedi (Google çeviri istekleri reddediyor olabilir)")

        # ── Toplu (batch) FinBERT inference ──────────────────────────────
        translated_texts = [a['_translated'] for a in translated_articles]
        # HuggingFace pipeline batch çağrısı — tek seferde tüm listeyi işle
        batch_results = pipe(translated_texts, batch_size=len(translated_texts))

        total_score, analyzed_items = 0, []
        for article, res in zip(translated_articles, batch_results):
            pol = (1 if res['label'] == 'positive' else -1 if res['label'] == 'negative' else 0) * res['score']
            total_score += pol
            analyzed_items.append({
                "title": article['title'],
                "label": res['label'],
                "polarity": pol,
                "link": article['link'],
                "source": article['source'],
                "skipped": skipped,  # çevrilemediği için skora katılmayan haber sayısı
            })

        return total_score / len(analyzed_items), analyzed_items
    except Exception as exc:
        # Hata nötr skor gibi gösterilmez; istisna st.cache_data'ya da yazılmaz, sonraki deneme yeniden çalışır.
        raise RuntimeError(f"Haber duygusu hesaplanamadı: {exc}") from exc

def screen_tefas_funds(fund_type="YAT", min_return_1y=50.0):
    """TEFAS'ta işlem gören fonları son 1 yıllık getiriye göre süzer. Dönüş: (tablo, hata metni ya da None).

    borsapy 0.6.0 TEFAS'ın kapattığı eski adresi kullandığı için resmî sitenin güncel servisi doğrudan çağrılır.
    """
    import requests
    payload = {"fonTipi": fund_type, "dil": "TR", "calismaTipi": 2,
               **{f"donemGetiri{p}": "1" for p in ("1a", "3a", "6a", "yb", "1y", "3y", "5y")}}
    try:
        r = requests.post("https://www.tefas.gov.tr/api/funds/fonGetiriBazliBilgiGetir", json=payload,
                          headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"}, timeout=30)
        if r.status_code == 429:
            return pd.DataFrame(), "TEFAS çok sık istek aldığını bildirdi. Bir dakika sonra yeniden deneyin."
        r.raise_for_status()
        body = r.json()
        if body.get("errorMessage"):
            return pd.DataFrame(), f"TEFAS hata döndürdü: {body['errorMessage']}"
        df = pd.DataFrame(body.get("resultList") or [])
        if df.empty:
            return pd.DataFrame(), "TEFAS boş liste döndürdü."
        cols = {"fonKodu": "Fon Kodu", "fonUnvan": "Fon Adı", "fonTurAciklama": "Tür", "riskDegeri": "Risk (1-7)",
                "getiri1a": "1A Getiri (%)", "getiri1y": "1Y Getiri (%)", "getiri3y": "3Y Getiri (%)"}
        df = df[df["tefasDurum"] == True].rename(columns=cols)[list(cols.values())]  # noqa: E712
        for c in list(cols.values())[4:]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[df["1Y Getiri (%)"] >= min_return_1y]
        return df.sort_values("1Y Getiri (%)", ascending=False).reset_index(drop=True), None
    except Exception as e:
        return pd.DataFrame(), f"TEFAS verisi alınamadı: {e}"

