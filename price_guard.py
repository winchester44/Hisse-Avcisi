"""
price_guard.py — Veri sağlayıcıdan gelen bozuk mumları temizler.

Yahoo zaman zaman eksi/sıfır fiyat ya da tek mumluk sıçrama döndürür. Tek bir bozuk mum
göstergeleri, sinyalleri ve simülasyon bakiyesini bozar; bu yüzden fiyat indiren her
fonksiyon çıktısını buradan geçirir. Streamlit'e bağlı değildir.
"""
import numpy as np
import pandas as pd

_OHLC = ["Open", "High", "Low", "Close"]
SPIKE = 2.5  # komşularından bu kat uzaklaşıp hemen geri dönen fiyat gerçek hareket sayılmaz


def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Bozuk mumları atar ya da düzeltir. Düzeltilen mum sayısı df.attrs['bozuk_mum'] içindedir.

    - Atılır: fiyatı eksik, sıfır ya da eksi olan; yükseği düşüğünden küçük olan; kapanışı iki
      komşusundan SPIKE kattan fazla uzaklaşıp ertesi mumda geri dönen satır.
    - Kırpılır: gövdesi normal, fitili SPIKE kattan uzun olan mumun fitili gövdeye çekilir.

    Geri dönmeyen sert hareketlere (haber, bölünme, çöküş) dokunulmaz. Son mumun sıçrama olup
    olmadığı henüz bilinemeyeceği için o da olduğu gibi kalır.
    """
    if df is None or df.empty or not set(_OHLC) <= set(df.columns):
        return df
    n0 = len(df)
    p = df[_OHLC].astype(float)
    ok = np.isfinite(p).all(axis=1) & (p > 0).all(axis=1) & (p["High"] >= p["Low"])
    out = df[ok].copy()

    c = out["Close"].astype(float)
    prev, nxt = c.shift(1), c.shift(-1)
    neighbours_agree = (nxt / prev).between(0.8, 1.25)
    ratio = c / prev
    out = out[~(neighbours_agree & ((ratio > SPIKE) | (ratio < 1 / SPIKE)))].copy()

    top = out[["Open", "Close"]].max(axis=1)
    bottom = out[["Open", "Close"]].min(axis=1)
    long_up, long_down = out["High"] > SPIKE * top, out["Low"] < bottom / SPIKE
    out["High"] = out["High"].where(~long_up, top)
    out["Low"] = out["Low"].where(~long_down, bottom)

    out.attrs["bozuk_mum"] = int(n0 - len(out) + (long_up | long_down).sum())
    return out


def fix_jumps(df, limit=0.25):
    """Günlük fiyat sınırını aşan kalıcı sıçramaları düzeltilmemiş bölünme/bedelsiz sayar ve önceki fiyatları ölçekler.

    Yalnızca günlük fiyat sınırı olan BIST hisseleri içindir; ABD hissesi ve kriptoda böyle hareketler gerçektir.
    Düzeltilen sıçrama sayısı df.attrs["sicrama"] içindedir.
    """
    df = df.copy()
    oran = (df["Close"] / df["Close"].shift()).values
    gun = np.flatnonzero(np.abs(oran - 1) > limit)
    acilis = (df["Open"] / df["Close"].shift()).values
    carpan = np.ones(len(df))
    for i in gun:
        carpan[:i] *= acilis[i] if abs(acilis[i] - 1) > limit else oran[i]
    for k in ("Open", "High", "Low", "Close"):
        df[k] = df[k] * carpan
    df.attrs["sicrama"] = len(gun)
    return df
