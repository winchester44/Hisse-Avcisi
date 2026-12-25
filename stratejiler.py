"""
stratejiler.py — Araştırmalarda adı geçen stratejilerin aynı kurallarla karşılaştırılması.

Ayarlar yayımlanmış standart değerlerdir, veriye göre seçilmedi. Karar t günü kapanışında verilir, işlem
t+1 açılışında yapılır. Her alım ve satımda komisyon ile ATR'ye bağlı kayma düşülür. Streamlit bağımlılığı yoktur.
"""
import numpy as np
import pandas as pd

KOMISYON, KAYMA = 0.001, 0.1


def _ay_sonu(idx):
    ay = idx.to_period("M")
    return np.r_[ay[1:] != ay[:-1], False]


def _durum(gir, cik):
    """Giriş ve çıkış koşullarından 'elde tut' durumunu üretir."""
    out, v = np.zeros(len(gir), bool), False
    for i, (g, c) in enumerate(zip(np.asarray(gir), np.asarray(cik))):
        v = not c if v else bool(g)
        out[i] = v
    return out


def _aylik(kosul, idx):
    """Koşula yalnızca ay sonunda bakar, kararı bir sonraki ay sonuna kadar korur."""
    s = pd.Series(np.where(_ay_sonu(idx), np.asarray(kosul, float), np.nan), index=idx)
    return s.ffill().fillna(0).values > 0


def atr_yuzde(d, n=14):
    onceki = d.Close.shift()
    tr = pd.concat([d.High - d.Low, (d.High - onceki).abs(), (d.Low - onceki).abs()], axis=1).max(axis=1)
    return (tr.rolling(n).mean() / d.Close).fillna(0.0)


def tek_hisse_stratejileri(d):
    """{ad: her gün kapanışında 'elde olsun mu' dizisi}"""
    c, idx = d.Close, d.index
    o5, o50, o200 = (c.rolling(n).mean() for n in (5, 50, 200))
    fark = c.diff()
    yuk = fark.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    dus = (-fark.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    rsi2 = 100 * yuk / (yuk + dus).replace(0, np.nan)
    return {
        "200 gün trend (ayda bir bak)": _aylik(c > o200, idx),
        "12 ay momentum (ayda bir bak)": _aylik(c > c.shift(252), idx),
        "Altın kesişim 50/200": (o50 > o200).values,
        "Donchian 55/20 kırılım": _durum(c >= c.rolling(55).max(), c <= c.rolling(20).min()),
        "RSI-2 dip alımı": _durum((rsi2 < 10) & (c > o200), c > o5),
    }


def uygula(d, elde, faiz=None, komisyon=KOMISYON, kayma=KAYMA):
    """Günlük getiri dizisi. faiz: nakitteyken kazanılan günlük oran (dizi ya da None)."""
    o, c = d.Open.values, d.Close.values
    mal = np.r_[0.0, (komisyon + kayma * atr_yuzde(d).values)[:-1]]
    yeni = np.r_[False, np.asarray(elde, bool)[:-1]]
    eski = np.r_[False, yeni[:-1]]
    co = np.r_[c[0], c[:-1]]
    g = np.zeros(len(c)) if faiz is None else np.asarray(faiz, float).copy()
    g = np.where(yeni & eski, c / co - 1, g)
    g = np.where(yeni & ~eski, c / o * (1 - mal) - 1, g)
    g = np.where(~yeni & eski, o / co * (1 - mal) - 1, g)
    return pd.Series(g, index=d.index)


SKORLAR = {
    "Momentum 12-1 (en güçlü 5)": lambda c: c.shift(21) / c.shift(252),
    "52 hafta zirvesine yakın 5": lambda c: c / c.rolling(252).max(),
    "Düşük oynaklık (en sakin 5)": lambda c: -c.pct_change(fill_method=None).rolling(252).std(),
    "3 yılın kaybedenleri (5)": lambda c: -c / c.shift(756),
    "Hepsi eşit ağırlık": lambda c: c * 0 + 1,
}


def sepet(G, skor, bas, adet=5, komisyon=KOMISYON, kayma=KAYMA):
    """Ay sonunda skoru en yüksek hisselere eşit ağırlık; işlem ertesi açılışta. (günlük getiri, yıllık devir)"""
    C, O = (pd.DataFrame({t: d[k] for t, d in G.items()}).sort_index() for k in ("Close", "Open"))
    A = pd.DataFrame({t: atr_yuzde(d) for t, d in G.items()}).reindex(C.index).ffill().fillna(0)
    S = skor(C)
    if adet < C.shape[1]:
        S = S.where(C.shift(252).notna())
    acik = O.notna() & C.notna()
    Cf = C.ffill()
    ay, w, out, devir = _ay_sonu(C.index), np.zeros(C.shape[1]), [], 0.0
    gun = np.flatnonzero(C.index >= bas)
    for i in gun:
        cp, o, c = Cf.values[i - 1], np.where(acik.values[i], O.values[i], Cf.values[i - 1]), Cf.values[i]
        g1 = np.where(w > 0, o / cp - 1, 0.0)
        e = 1 + (w * g1).sum()
        w = w * (1 + g1) / e
        if ay[i - 1] or i == gun[0]:
            s = np.where(acik.values[i], S.values[i - 1], np.nan)
            sec = np.argsort(-np.nan_to_num(s, nan=-np.inf))[:min(adet, int(np.isfinite(s).sum()))]
            h = np.zeros_like(w)
            h[sec] = 1 / max(len(sec), 1)
            fark = np.abs(h - w)
            e *= 1 - (fark * (komisyon + kayma * A.values[i - 1])).sum()
            devir += fark.sum() / 2
            w = h
        g2 = np.where(w > 0, c / o - 1, 0.0)
        e2 = 1 + (w * g2).sum()
        w = w * (1 + g2) / e2
        out.append(e * e2 - 1)
    return pd.Series(out, index=C.index[gun]), devir / (len(gun) / 252)


# TCMB bir hafta vadeli repo faizi (yürürlük tarihi, %). Kaynak: tcmb.gov.tr "1 Hafta Repo". Karar çıktıkça ekleyin.
# 2011-2018 arasında fiilî fonlama faizi zaman zaman bu orandan yüksekti; o yıllarda faiz getirisi düşük görünür.
TCMB_FAIZ = {
    "2010-05-20": 7, "2010-12-17": 6.5, "2011-01-21": 6.25, "2011-08-05": 5.75, "2012-12-19": 5.5, "2013-04-17": 5,
    "2013-05-17": 4.5, "2014-01-29": 10, "2014-05-23": 9.5, "2014-06-25": 8.75, "2014-07-18": 8.25, "2015-01-21": 7.75,
    "2015-02-25": 7.5, "2016-11-25": 8, "2018-06-01": 16.5, "2018-06-08": 17.75, "2018-09-14": 24, "2019-07-26": 19.75,
    "2019-09-13": 16.5, "2019-10-25": 14, "2019-12-13": 12, "2020-01-17": 11.25, "2020-02-20": 10.75, "2020-03-18": 9.75,
    "2020-04-23": 8.75, "2020-05-22": 8.25, "2020-09-25": 10.25, "2020-11-20": 15, "2020-12-25": 17, "2021-03-19": 19,
    "2021-09-24": 18, "2021-10-22": 16, "2021-11-19": 15,
    "2021-12-17": 14, "2022-08-19": 13, "2022-09-23": 12, "2022-10-21": 10.5, "2022-11-25": 9, "2023-02-24": 8.5,
    "2023-06-23": 15, "2023-07-21": 17.5, "2023-08-25": 25, "2023-09-22": 30, "2023-10-27": 35, "2023-11-24": 40,
    "2023-12-22": 42.5, "2024-01-26": 45, "2024-03-22": 50, "2024-12-27": 47.5, "2025-01-24": 45, "2025-03-07": 42.5,
    "2025-04-18": 46, "2025-07-25": 43, "2025-09-12": 40.5, "2025-10-24": 39.5, "2025-12-12": 38, "2026-01-23": 37,
    "2026-10-23": 36,
}


def tl_faiz(idx, pay=0.80):
    """Para piyasası fonu varsayımı: vergi ve gider sonrası politika faizinin %80'i. İşlem günü başına getiri."""
    f = pd.Series({pd.Timestamp(k): float(v) for k, v in TCMB_FAIZ.items()})
    oran = f.reindex(idx.union(f.index)).ffill().reindex(idx).fillna(0).values / 100 * pay
    gun = np.r_[1, np.diff(idx.values).astype("timedelta64[D]").astype(int)]
    return np.expm1(np.log1p(oran) * gun / 365)


def ozet(g):
    """Günlük getiriden toplam %, yıllık %, Sharpe, en büyük düşüş %."""
    e = (1 + g).cumprod()
    s = g.std()
    return {"toplam": (e.iloc[-1] - 1) * 100, "yillik": (e.iloc[-1] ** (252 / len(g)) - 1) * 100,
            "sharpe": g.mean() / s * 252 ** 0.5 if s > 0 else 0.0, "dusus": (e / e.cummax().clip(lower=1) - 1).min() * 100}
