"""
sistem_testi.py — Hisse Avcısı'nı gerçek BIST verisiyle sınar.

Çalıştırma:  SISTEM_TESTI.bat  (çift tık)  ya da  python sistem_testi.py
Sonuç:       sistem_testi_sonuc.txt  (aynı klasöre yazılır)

Uygulamanın dosyalarını değiştirmez, emir göndermez. Testler:
  1. Geleceği görme   : geçmişteki bir günün sinyali, sonraki veri silinince değişiyor mu?
  2. Kontrol deneyi   : ML rastgele fiyatta başarı göstermemeli, içine kural gömülü fiyatta bulmalı.
  3. ML tahmini       : naif tahminle karşılaştırma ve AUC (0,50 = yazı tura).
  4. Quant-AI sinyali : canlı 12 oylu sinyal; al-tut ve rastgele zamanlama ile karşılaştırma.
  5. Kronos           : geçmişte yön isabeti (model ilk seferde indirilir).
  6. Gün içi (ORB)    : son 60 gün, komisyonlu ve komisyonsuz.
  7. Farklı stratejiler: trend, momentum, dip alımı vb.; al-tut ve TL faizle karşılaştırma.
"""
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
KLASOR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KLASOR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import roc_auc_score

import quant_ai_engine as qa
import stock_analyzer as sa
import stratejiler as sj
from backtest_engine import BacktestEngine
from price_guard import clean_prices

HISSELER = ["AKBNK", "ARCLK", "ASELS", "BIMAS", "EKGYO", "ENKAI", "EREGL", "FROTO", "GARAN", "HEKTS",
            "ISCTR", "KCHOL", "KRDMD", "MGROS", "PETKM", "PGSUS", "SAHOL", "SASA", "SISE", "TCELL",
            "THYAO", "TOASO", "TTKOM", "TUPRS", "YKBNK"]
ML_HISSE = ["THYAO", "ASELS", "GARAN", "EREGL", "BIMAS", "KCHOL", "SISE", "TUPRS", "PETKM", "SASA"]
KRONOS_HISSE = ["THYAO", "ASELS", "GARAN", "EREGL", "BIMAS"]
KOMISYON, KAYMA = 0.001, 0.10
rng = np.random.default_rng(7)
_satirlar = []


def yaz(s=""):
    print(s, flush=True)
    _satirlar.append(str(s))
    with open(os.path.join(KLASOR, "sistem_testi_sonuc.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_satirlar) + "\n")


def temizle(d):
    d = clean_prices(d[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna())
    d = d[~d.index.duplicated()]
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    return d


def veri_indir(period="5y"):
    out = {}
    for t in HISSELER:
        for _ in range(3):
            try:
                d = yf.download(t + ".IS", period=period, interval="1d", auto_adjust=True, progress=False)
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                d = temizle(d)
                if len(d) >= 600:
                    out[t] = d
                break
            except Exception:
                time.sleep(2)
    return out


def simule(o, h, l, c, al, sat, sl, tp, atr):
    """BacktestEngine kurallarının hızlı kopyası; yalnızca rastgele zamanlama denemeleri için."""
    n, nakit, adet, stop, hedef, gun = len(c), 1.0, 0.0, np.nan, np.nan, 0
    for i in range(n - 1):
        ac, kay = o[i + 1], (atr[i] / c[i] if atr[i] > 0 else 0) * KAYMA
        if adet > 0:
            gun += 1
            if atr[i] > 0:
                stop = np.nanmax([stop, c[i] - 2.5 * atr[i]])
            px = (ac if sat[i] or gun >= 60 else min(ac, stop) if l[i + 1] <= stop
                  else max(ac, hedef) if h[i + 1] >= hedef else None)
            if px is not None:
                nakit, adet = adet * px * (1 - kay) * (1 - KOMISYON), 0.0
                continue
        if al[i] and adet == 0 and not (ac >= tp[i] or ac <= sl[i]):
            adet, nakit, gun = nakit * (1 - KOMISYON) / (ac * (1 + kay)), 0.0, 0
            stop, hedef = sl[i], tp[i]
            px = min(ac, stop) if l[i + 1] <= stop else max(ac, hedef) if h[i + 1] >= hedef else None
            if px is not None:
                nakit, adet = adet * px * (1 - kay) * (1 - KOMISYON), 0.0
    return nakit + adet * c[-1] * (1 - KOMISYON)


def test_gelecek(G):
    yaz("\n1) GELECEĞİ GÖRME")
    fark = 0
    for t in list(G)[:5]:
        F = sa.calculate_technical_indicators(G[t].copy())
        for k in rng.choice(np.arange(560, len(F) - 1), 6, replace=False):
            C = sa.calculate_technical_indicators(G[t].iloc[:k + 1].copy())
            a = qa.run_quant_ai_analysis(F.iloc[:k + 1])["_detail"]["votes"]
            b = qa.run_quant_ai_analysis(C)["_detail"]["votes"]
            sayi = C.select_dtypes("number").columns
            fark += a != b or not np.allclose(F[sayi].iloc[k].astype(float), C[sayi].iloc[-1].astype(float),
                                              rtol=1e-8, equal_nan=True)
    yaz(f"   {'GEÇTİ' if not fark else 'KALDI'}: 30 kontrolün {fark} tanesinde fark var.")


_kayit = {}


class _Izle(sa.IsotonicRegression):
    """Walk-forward test tahminlerini yakalar (AUC hesabı için)."""
    def fit(self, p, t, **kw):
        _kayit["p"], _kayit["t"] = np.array(p), np.array(t)
        return super().fit(p, t, **kw)


def ml_olc(d):
    c = sa._MARKET_DEFAULTS["bist"]
    _kayit.clear()
    egit = getattr(sa.train_ml_model, "__wrapped__", sa.train_ml_model)
    r = egit(sa.calculate_technical_indicators(d.copy()), horizon=c["horizon"], threshold=c["threshold"],
             market_type="bist", return_details=True)
    return r["accuracy"], r["baseline_accuracy"], roc_auc_score(_kayit["t"], _kayit["p"])


def sentetik(getiri, idx):
    n = len(idx)
    c = 100 * np.exp(np.cumsum(getiri))
    o = np.r_[100, c[:-1]] * np.exp(rng.normal(0, .003, n))
    w = np.abs(rng.normal(0, .006, (2, n)))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * (1 + w[0]), "Low": np.minimum(o, c) * (1 - w[1]),
                         "Close": c, "Volume": rng.lognormal(16, .3, n)}, index=idx)


def test_ml(G):
    sa.IsotonicRegression = _Izle
    idx = max(G.values(), key=len).index
    n = len(idx)
    yaz("\n2) KONTROL DENEYİ (ML)")
    m, b, u = ml_olc(sentetik(rng.normal(.0004, .02, n), idx))
    yaz(f"   Rastgele fiyat   : model %{m:.1f}, naif %{b:.1f}, AUC {u:.2f}  (beklenen: AUC 0,50 civarı)")
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = .85 * x[i - 1] + rng.normal(0, .03)
    m, b, u = ml_olc(sentetik(np.diff(x, prepend=0), idx))
    yaz(f"   Kural gömülü fiyat: model %{m:.1f}, naif %{b:.1f}, AUC {u:.2f}  (beklenen: AUC 0,65 üstü)")
    yaz("\n3) ML TAHMİNİ (5 günde %3+ yükselir mi, walk-forward)")
    R = []
    for t in [x for x in ML_HISSE if x in G]:
        try:
            m, b, u = ml_olc(G[t])
            R.append((m, b, u))
            yaz(f"   {t:6s} model %{m:.1f}  naif %{b:.1f}  AUC {u:.2f}")
        except Exception as e:
            yaz(f"   {t:6s} ölçülemedi: {e}")
    if R:
        A = np.array(R)
        yaz(f"   ORTALAMA model %{A[:, 0].mean():.1f}  naif %{A[:, 1].mean():.1f}  AUC {A[:, 2].mean():.2f}"
            f"  | naifi geçen {int((A[:, 0] > A[:, 1]).sum())}/{len(A)}")


def test_quant(G):
    yaz("\n4) QUANT-AI CANLI SİNYALİ (komisyon %0,1 + kayma)")
    H, ger, tut, olay = {}, [], [], []
    for t, d in G.items():
        F = sa.calculate_technical_indicators(d.copy())
        r = BacktestEngine(F, start=F.index[280], commission_pct=KOMISYON, slippage_factor=KAYMA).run()
        S = r["signals_df"]
        F = F.loc[S.index]
        o, h, l, c = (F[k].values for k in ("Open", "High", "Low", "Close"))
        al, sat = (S["Sinyal"] == "BUY").values, (S["Sinyal"] == "SELL").values
        e = r["final_capital"] / r["initial_capital"]
        H[t] = (o, h, l, c, al, sat, F.ATR.values)
        kontrol = simule(o, h, l, c, al, sat, S["Stop-Loss"].values, S["Take-Profit"].values, F.ATR.values)
        assert abs(kontrol / e - 1) < 1e-3, f"{t}: hızlı kopya motorla uyuşmuyor"
        ger.append(e)
        tut.append(c[-1] / c[0])
        x = pd.DataFrame({"s": S["Sinyal"], "r": (F.Close.shift(-20) / F.Open.shift(-1) - 1) * 100}).dropna()
        olay.append(x)
        yaz(f"   {t:6s} strateji {(e - 1) * 100:+7.1f}%  al-tut {(c[-1] / c[0] - 1) * 100:+8.1f}%  "
            f"işlem {r['total_trades']:3d}")
    ger, tut = np.array(ger), np.array(tut)
    nul = []
    for _ in range(200):  # aynı sinyaller, rastgele zamanda; bütün hisselerde aynı kaydırma
        u, q = rng.uniform(.05, .95), []
        for (o, h, l, c, al, sat, atr) in H.values():
            k = int(u * len(c))
            ral, rsat = np.roll(al, k), np.roll(sat, k)
            q.append(np.log(simule(o, h, l, c, ral, rsat, c - 2 * atr, c + 3 * atr, atr)))
        nul.append(np.mean(q))
    f = lambda v: (np.exp(v) - 1) * 100
    yaz(f"   TİPİK SONUÇ strateji %{f(np.log(ger).mean()):.1f} | al-tut %{f(np.log(tut).mean()):.1f} | "
        f"rastgele zamanlama %{f(np.mean(nul)):.1f} (%5-%95: {f(np.percentile(nul, 5)):.1f}, {f(np.percentile(nul, 95)):.1f})")
    yaz(f"   Al-tutu geçen: {int((ger > tut).sum())}/{len(ger)} | "
        f"rastgele denemelerin %{np.mean(np.array(nul) < np.log(ger).mean()) * 100:.0f} kadarını geçti (anlamlı olması için %95+)")
    X = pd.concat(olay).groupby("s").r.agg(["count", "mean"])
    yaz("   Sinyalden sonraki 20 günde ortalama getiri: "
        + ", ".join(f"{ad} %{X.loc[k, 'mean']:.2f} ({int(X.loc[k, 'count'])} gün)"
                    for k, ad in (("BUY", "AL"), ("HOLD", "BEKLE"), ("SELL", "SAT")) if k in X.index))


def test_kronos(G):
    yaz("\n5) KRONOS (5 günlük yön)")
    from ai_integrations import run_kronos_backtest
    for t in [x for x in KRONOS_HISSE if x in G]:
        r = run_kronos_backtest(G[t], horizon=5)
        if "n" not in r:
            yaz(f"   {t:6s} {r.get('error', r.get('no_data'))}")
            if "error" in r:
                break
            continue
        yaz(f"   {t:6s} isabet %{r['hit_pct']:.1f}  naif %{r['baseline_pct']:.1f}  | hata {r['mae_pct']:.1f} puan, "
            f"'değişmez' varsayımı {r['naive_mae_pct']:.1f}  | {'güvenilir' if r['reliable'] else 'güvenilir değil'}")


def test_orb():
    yaz("\n6) GÜN İÇİ ORB (son 60 gün, 5 dakikalık bar)")
    import day_trade_toolkit as dt
    T = {0.0: [], 0.1: []}
    for t in HISSELER[:12]:
        try:
            d = dt.fetch_intraday(dt.normalize_ticker(t, "bist"), "bist", "60d")
            if d is None or d.empty:
                continue
            for k in T:
                x, _ = dt.orb_backtest(d, "bist", commission_pct=k)
                if len(x):
                    T[k].append(x.R)
        except Exception as e:
            yaz(f"   {t}: {e}")
    if not T[0.1]:
        yaz("   5 dakikalık veri gelmedi, ölçülemedi.")
    for k, v in T.items():
        if v:
            r = pd.concat(v)
            yaz(f"   komisyon %{k}: {len(r)} işlem, işlem başına ortalama {r.mean():+.3f}R, kazanan %{(r > 0).mean() * 100:.0f}")


def test_stratejiler(G):
    bas = pd.Timestamp("2021-12-20")
    G = {t: d for t, d in G.items() if (d.index < bas).sum() >= 260}
    if not G:
        raise ValueError("2021 öncesi verisi olan hisse yok")
    son = max(d.index[-1] for d in G.values())
    orta = bas + (son - bas) / 2
    yaz(f"\n7) FARKLI STRATEJİLER ({len(G)} hisse, {bas:%d.%m.%Y} – {son:%d.%m.%Y}, komisyon %0,1 + kayma, nakit TL faizde)")
    gun = pd.DatetimeIndex(sorted(set().union(*(d.index[d.index >= bas] for d in G.values()))))
    f = pd.Series(sj.tl_faiz(gun), index=gun)

    def satir(ad, g, ek=""):
        o, a, b = sj.ozet(g), sj.ozet(g[g.index < orta]), sj.ozet(g[g.index >= orta])
        yaz(f"   {ad:31s} toplam %{o['toplam']:7.0f}  en büyük düşüş %{o['dusus']:4.0f}  "
            f"ilk yarı %{a['toplam']:6.0f}  ikinci yarı %{b['toplam']:6.0f}  {ek}")

    satir("TL para piyasası (hiç hisse yok)", f)
    P = {t: {"Al-tut": np.ones(len(d), bool), **sj.tek_hisse_stratejileri(d)} for t, d in G.items()}
    taban = None
    for ad in next(iter(P.values())):
        kasa, son_d = {}, {}
        for t, d in G.items():
            m = d.index >= bas
            g = sj.uygula(d[m], P[t][ad][m], sj.tl_faiz(d.index[m]))
            kasa[t], son_d[t] = (1 + g).cumprod(), (1 + g).prod()
        e = pd.DataFrame(kasa).ffill().fillna(1.0).mean(axis=1)
        taban = taban or son_d
        gecen = "" if ad == "Al-tut" else f"al-tutu geçen {sum(son_d[t] > taban[t] for t in G)}/{len(G)}, "
        satir(ad, e.div(e.shift(fill_value=1.0)) - 1, f"{gecen}faizi geçen {sum(v > (1 + f).prod() for v in son_d.values())}/{len(G)}")
    for ad, skor in sj.SKORLAR.items():
        g, devir = sj.sepet(G, skor, bas, 999 if ad.startswith("Hepsi") else 5)
        satir(ad, g, f"yılda {devir:.1f} kez portföy değişimi")
    yaz("   Hisseler bugünden seçildiği için al-tut ve sepet sonuçları olduğundan iyi görünür. 11 satırın en iyisini")
    yaz("   seçmek şans payı taşır: iki yarıda da faizi geçmeyen satıra güvenmeyin.")


if __name__ == "__main__":
    t0 = time.time()
    yaz(f"HİSSE AVCISI SİSTEM TESTİ — {pd.Timestamp.now():%d.%m.%Y %H:%M}")
    G = veri_indir()
    if not G:
        yaz("Fiyat verisi indirilemedi. İnternet bağlantısını kontrol edip tekrar deneyin.")
        sys.exit(1)
    yaz(f"{len(G)} BIST hissesi, {min(d.index[0] for d in G.values()):%d.%m.%Y} – {max(d.index[-1] for d in G.values()):%d.%m.%Y}")
    for ad, fn in (("Gelecek", lambda: test_gelecek(G)), ("ML", lambda: test_ml(G)), ("Quant-AI", lambda: test_quant(G)),
                   ("Kronos", lambda: test_kronos(G)), ("ORB", test_orb),
                   ("Strateji", lambda: test_stratejiler(veri_indir("10y")))):
        try:
            fn()
        except Exception as e:
            yaz(f"   {ad} testi tamamlanamadı: {type(e).__name__}: {e}")
    yaz(f"\nBitti ({(time.time() - t0) / 60:.0f} dk). Geçmiş sonuçlar geleceği garanti etmez; yatırım tavsiyesi değildir.")
