"""
abd_testi.py — Araştırmalarda adı geçen kurallar ABD borsasında gerçekten çalışıyor mu?

Çalıştırma:  ABD_TESTI.bat  (çift tık)  ya da  python abd_testi.py
Sonuç:       abd_testi_sonuc.txt  (aynı klasöre yazılır)

  1. Endeks kuralları : SPY (1993'ten beri) ve QQQ (1999'dan beri) üzerinde trend, momentum, dip alımı, takvim vb.
  2. Faktör fonları   : momentum, kalite, değer ve düşük oynaklık ETF'leri ile SPY.
  3. Momentum sepeti  : yaklaşık 150 hisse, son 12 ayın en güçlü 20'si; şans testiyle.
Ayarlar yayımlanmış standart değerlerdir. Karar t günü kapanışında, işlem t+1 açılışındadır. Emir göndermez.
Geçme ölçütleri sonuç görülmeden önce yazıldı (bkz. endeks_karari ve momentum_testi.karar).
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

import momentum_testi as mt
import stratejiler as sj
from price_guard import clean_prices

MASRAF = 0.001       # ETF'lerde her alım ve satımda %0,1 (komisyon, makas ve kur farkı için)
DENEME = 1000        # rastgele zamanlama denemesi

# 2005 civarında büyük olan şirketler. Sonradan gerileyenler de bilerek listededir; bugünün kazananları seçilmedi.
HISSELER = """
AAPL ABT ADBE ADI ADM ADP AEP AFL AIG ALL AMAT AMGN AMZN AON APA APD AVY AXP BA BAC BAX BBY BDX BEN BK BMY BSX C CAG CAH
CAT CCL CI CL CLX CMCSA CMI COF COP COST CPB CSCO CSX CTAS CVS CVX D DD DE DHR DIS DOV DUK EA EBAY ECL ED EIX EMN EMR
EOG ETN ETR EXC F FCX FDX FITB GD GE GILD GIS GLW GPC GPS GS GWW HAL HAS HD HIG HON HPQ HSY HUM IBM INTC INTU IP ITW JCI
JNJ JPM KEY KLAC KMB KO KR LEG LEN LLY LMT LOW LUV M MAR MAS MCD MCK MDT MET MMC MMM MO MRK MS MSFT MU NEE NEM NKE NOC
NSC NTRS NUE NVDA NWL OMC ORCL OXY PAYX PCAR PEP PFE PG PGR PH PNC PPG PRU QCOM RF ROK SBUX SHW SLB SO SPG STT SYK SYY T
TGT TJX TMO TRV TXN UNH UNP UPS USB VFC VLO VZ WFC WHR WM WMB WMT WY XOM XRX YUM ZION
""".split()

_satirlar = []


def yaz(s=""):
    print(s, flush=True)
    _satirlar.append(str(s))
    with open(os.path.join(KLASOR, "abd_testi_sonuc.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_satirlar) + "\n")


def indir(t, bas="1990-01-01"):
    for _ in range(3):
        try:
            d = yf.download(t, start=bas, interval="1d", auto_adjust=True, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            if d.index.tz is not None:
                d.index = d.index.tz_localize(None)
            if t.startswith("^"):
                return d["Close"].dropna()
            d = clean_prices(d[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna())
            if len(d):
                return d[~d.index.duplicated()]
        except Exception:
            time.sleep(2)
    return None


def bono_faizi(irx):
    """13 haftalık ABD hazine bonosu; işlem günü başına getiri döndüren fonksiyon."""
    def f(idx):
        r = irx.reindex(irx.index.union(idx)).ffill().bfill().reindex(idx).clip(lower=0).values / 100
        gun = np.r_[1, np.diff(idx.values).astype("timedelta64[D]").astype(int)]
        return np.expm1(np.log1p(r) * gun / 365)
    return f


def oynat(O, C, W, faiz, masraf=MASRAF):
    """Ağırlıklı günlük getiri. W: t kapanışındaki hedef ağırlıklar (gün x varlık), t+1 açılışında uygulanır.

    Yalnızca hedef değiştiğinde işlem yapılır; arada ağırlık fiyatla kayar. Kalan nakit faizdedir.
    """
    O, C, W = (np.asarray(x, float).reshape(len(faiz), -1) for x in (O, C, W))
    w, g = np.zeros(W.shape[1]), np.zeros(len(faiz))
    for t in range(1, len(faiz)):
        a = np.where(w > 0, O[t] / C[t - 1] - 1, 0.0)
        e = 1 + (w * a).sum() + (1 - w.sum()) * faiz[t]
        w = w * (1 + a) / e
        if t == 1 or (np.abs(W[t - 1] - W[t - 2]) > 1e-9).any():
            e *= 1 - np.abs(W[t - 1] - w).sum() * masraf
            w = W[t - 1].copy()
        b = np.where(w > 0, C[t] / O[t] - 1, 0.0)
        e2 = 1 + (w * b).sum()
        w = w * (1 + b) / e2
        g[t] = e * e2 - 1
    return g


def gece_tut(d, faiz, masraf=MASRAF):
    """Her kapanışta al, ertesi açılışta sat."""
    g = d.Open.values / np.r_[d.Close.values[0], d.Close.values[:-1]] * (1 - masraf) ** 2 - 1
    g[0] = 0.0
    return g


def endeks_kurallari(d):
    """{ad: her gün kapanışında hedef hisse ağırlığı (0-1)}"""
    idx, c = d.index, d.Close
    ay = idx.to_period("M")
    son = sj._ay_sonu(idx)
    kacinci = pd.Series(1, index=idx).groupby(ay).cumsum().values            # ayın kaçıncı işlem günü
    # Ay dönümü: ayın son günü ile ilk 3 günü. Takvim önceden bilindiği için gelecek bilgisi değildir.
    son_onceki = np.r_[son[1:], False]
    donum = son_onceki | son | (kacinci <= 2)
    oy = c.pct_change().rolling(21).std() * 252 ** 0.5
    hedef = (oy.rolling(252).mean().shift(1) / oy).clip(upper=1).fillna(1)
    hedef = pd.Series(np.where(son, hedef, np.nan), index=idx).ffill().fillna(1).values
    kis = np.isin((idx + pd.offsets.BDay(1)).month, [11, 12, 1, 2, 3, 4])
    return {
        **{k: np.asarray(v, float) for k, v in sj.tek_hisse_stratejileri(d).items() if "Donchian" not in k},
        "Oynaklık artınca azalt": hedef,
        "Kasım-Nisan tut, yaz sat": kis.astype(float),
        "Ay dönümü (4 gün)": donum.astype(float),
    }


def sharpe(g, f):
    x = np.asarray(g) - np.asarray(f)
    return x.mean() / x.std() * 252 ** 0.5 if x.std() > 0 else 0.0


def yillik(g):
    return (np.prod(1 + np.asarray(g)) ** (252 / len(g)) - 1) * 100


def dusus(g):
    e = np.r_[1.0, np.cumprod(1 + np.asarray(g))]
    return (e / np.maximum.accumulate(e) - 1).min() * 100


def endeks_testi(ad, d, faiz_fn, rng):
    """Tabloyu yazar; {kural: ölçümler} döndürür. İlk 252 gün göstergelerin ısınması içindir."""
    f = faiz_fn(d.index)
    v = slice(252, None)
    orta = 252 + (len(d) - 252) // 2
    yaz(f"\n   {ad}: {d.index[252]:%d.%m.%Y} – {d.index[-1]:%d.%m.%Y}")
    G = {"Al-tut": oynat(d.Open, d.Close, np.ones(len(d)), f)}
    K = endeks_kurallari(d)
    G.update({k: oynat(d.Open, d.Close, w, f) for k, w in K.items()})
    G["Gece tut, gündüz sat"] = gece_tut(d, f)
    out = {}
    for k, g in G.items():
        o = {"yil": yillik(g[v]), "dusus": dusus(g[v]), "sh": sharpe(g[v], f[v]),
             "sh1": sharpe(g[252:orta], f[252:orta]), "sh2": sharpe(g[orta:], f[orta:]), "sans": np.nan}
        ek = ""
        if k in K:
            w = K[k]
            o["islem"] = np.abs(np.diff(w[v])).sum() / 2 / (len(w[v]) / 252)
            # Aynı kararlar, rastgele kaydırılmış tarihlerde: zamanlama şanstan iyi mi?
            kay = rng.integers(60, len(d) - 312, DENEME)
            brut = [_hizli(d, np.r_[w[:252], np.roll(w[v], s)], f)[v] for s in kay]
            o["sans"] = np.mean([sharpe(b, f[v]) < sharpe(_hizli(d, w, f)[v], f[v]) for b in brut]) * 100
            ek = f"yılda {o['islem']:4.1f} alım   şansı geçme %{o['sans']:3.0f}"
        yaz(f"   {k:29s} yıllık %{o['yil']:5.1f}   en büyük düşüş %{o['dusus']:4.0f}   Sharpe {o['sh']:5.2f} "
            f"(ilk yarı {o['sh1']:5.2f}, ikinci {o['sh2']:5.2f})   {ek}")
        out[k] = o
    return out


def _hizli(d, w, f):
    """Şans testi için vektörel yaklaşık hesap (ağırlık kayması yok sayılır)."""
    o, c = d.Open.values, d.Close.values
    yeni = np.r_[0.0, w[:-1]]
    eski = np.r_[0.0, yeni[:-1]]
    cp = np.r_[c[0], c[:-1]]
    g = (1 + eski * (o / cp - 1) + (1 - eski) * f) * (1 - np.abs(yeni - eski) * MASRAF) * (1 + yeni * (c / o - 1)) - 1
    g[0] = 0.0
    return g


def endeks_karari(S, Q):
    yaz("\n   KARAR (ölçütler sonuç görülmeden önce belirlendi)")
    yaz("   Kalıcı üstünlük = SPY ve QQQ'da, iki yarıda da Sharpe al-tut'tan yüksek ve zamanlama şansın %95'inden iyi")
    yaz("   Getiri artışı   = SPY ve QQQ'da yıllık getiri al-tut'tan yüksek")
    yaz("   Düşüşü azaltma  = SPY ve QQQ'da en büyük düşüş al-tut'tan en az dörtte bir sığ (kısmen nakitte durmanın sonucudur)")
    for k in S:
        if k == "Al-tut":
            continue
        risk = all(o[k][s] > o["Al-tut"][s] for o in (S, Q) for s in ("sh1", "sh2")) and all(
            not o[k]["sans"] < 95 for o in (S, Q))
        artis = all(o[k]["yil"] > o["Al-tut"]["yil"] for o in (S, Q))
        sig = all(o[k]["dusus"] > 0.75 * o["Al-tut"]["dusus"] for o in (S, Q))
        yaz(f"   {k:29s} kalıcı üstünlük: {'GEÇTİ' if risk else 'KALDI'}   getiri artışı: {'GEÇTİ' if artis else 'KALDI'}"
            f"   düşüşü azaltma: {'GEÇTİ' if sig else 'KALDI'}")


def ikili_momentum(D, faiz_fn):
    """Ay sonunda: SPY'nin 12 aylık getirisi faizi geçiyorsa SPY ile EFA'dan güçlü olanı, geçmiyorsa tahvil (AGG)."""
    C, O = (pd.DataFrame({t: D[t][k] for t in ("SPY", "EFA", "AGG")}).dropna() for k in ("Close", "Open"))
    f = faiz_fn(C.index)
    r = C / C.shift(252) - 1
    rf = pd.Series((1 + pd.Series(f, index=C.index)).cumprod()).pct_change(252)
    W = np.zeros(C.shape)
    ac = r.SPY > rf
    W[:, 0], W[:, 1], W[:, 2] = ac & (r.SPY >= r.EFA), ac & (r.EFA > r.SPY), ~ac
    W = pd.DataFrame(np.where(sj._ay_sonu(C.index)[:, None] & r.notna().all(axis=1).values[:, None], W, np.nan)).ffill().fillna(0).values
    g = oynat(O, C, W, f)
    b = oynat(O.SPY, C.SPY, np.ones(len(C)), f)
    return g, b, f, C.index


def faktor_testi(D, faiz_fn):
    yaz("\n2) HAZIR FAKTÖR FONLARI (gerçek fon getirisi, SPY ile aynı tarihlerde)")
    for t, ad in (("MTUM", "momentum"), ("QUAL", "kalite"), ("VLUE", "değer"), ("USMV", "düşük oynaklık")):
        if D.get(t) is None:
            yaz(f"   {t}: veri inmedi")
            continue
        x = pd.DataFrame({"a": D[t].Close, "b": D["SPY"].Close}).dropna().pct_change().dropna()
        f = faiz_fn(x.index)
        z = (x.a - x.b).resample("ME").sum()
        orta = len(x) // 2
        yaz(f"   {t} ({ad:14s}) {x.index[0]:%m.%Y}'den beri yıllık %{yillik(x.a):5.1f}, SPY %{yillik(x.b):5.1f}   "
            f"düşüş %{dusus(x.a):4.0f} / %{dusus(x.b):4.0f}   Sharpe {sharpe(x.a, f):.2f} / {sharpe(x.b, f):.2f}   "
            f"farkta t = {z.mean() / z.std() * len(z) ** 0.5:5.2f}   "
            f"SPY'yi geçtiği yarı: {int(yillik(x.a[:orta]) > yillik(x.b[:orta])) + int(yillik(x.a[orta:]) > yillik(x.b[orta:]))}/2")


def main():
    t0 = time.time()
    yaz(f"ABD KURAL TESTİ — {pd.Timestamp.now():%d.%m.%Y %H:%M}")
    D = {t: indir(t) for t in ("SPY", "QQQ", "EFA", "AGG", "MTUM", "QUAL", "VLUE", "USMV")}
    irx = indir("^IRX")
    if D["SPY"] is None or D["QQQ"] is None or irx is None:
        yaz("SPY, QQQ ya da bono faizi indirilemedi. İnternet bağlantısını kontrol edip tekrar deneyin.")
        return
    faiz_fn = bono_faizi(irx)
    rng = np.random.default_rng(1)

    yaz("\n1) ENDEKS KURALLARI (temettü dahil, her işlemde %0,1 masraf, nakit bono faizinde, vergi hariç)")
    S = endeks_testi("SPY (S&P 500)", D["SPY"], faiz_fn, rng)
    Q = endeks_testi("QQQ (Nasdaq 100)", D["QQQ"], faiz_fn, rng)
    endeks_karari(S, Q)
    if D["EFA"] is not None and D["AGG"] is not None:
        g, b, f, idx = ikili_momentum(D, faiz_fn)
        g, b, f, idx = (x[252:] for x in (g, b, f, idx))
        o = len(g) // 2
        yaz(f"\n   İkili momentum (SPY / yurt dışı / tahvil), {idx[0]:%d.%m.%Y}'den beri: yıllık %{yillik(g):.1f}, "
            f"SPY %{yillik(b):.1f}   düşüş %{dusus(g):.0f} / %{dusus(b):.0f}")
        yaz(f"   Sharpe {sharpe(g, f):.2f} / {sharpe(b, f):.2f}   (ilk yarı {sharpe(g[:o], f[:o]):.2f} / {sharpe(b[:o], f[:o]):.2f}, "
            f"ikinci yarı {sharpe(g[o:], f[o:]):.2f} / {sharpe(b[o:], f[o:]):.2f})")

    faktor_testi(D, faiz_fn)

    yaz("\n3) MOMENTUM SEPETİ (son 12 ayın, son ay hariç, en güçlü 20 hissesi; ayda bir değişim)")
    G = {}
    for k, t in enumerate(HISSELER, 1):
        print(f"\r   indiriliyor {k}/{len(HISSELER)}  {t:6s}", end="", flush=True)
        d = indir(t, "2002-06-01")
        if d is not None and len(d) >= 300:
            G[t] = d
    print("\r" + " " * 50 + "\r", end="")
    yaz(f"   {len(G)}/{len(HISSELER)} hisse indi")
    if len(G) >= 100:
        mt.yaz, mt.ADET, mt.TAVAN, mt.BASLANGIC = yaz, 20, np.inf, pd.Timestamp("2004-01-01")
        mt.calistir(G, faiz_fn=faiz_fn, faiz_adi="ABD hazine bonosu")
    else:
        yaz("   Yeterli hisse inmedi, bu bölüm atlandı.")
    yaz("\nEksik kalan: borsadan çıkan hisseler Yahoo'da yok (3. bölüm biraz iyimserdir); vergi ve dolar/TL kuru hesaba katılmadı.")
    yaz(f"Bitti ({(time.time() - t0) / 60:.0f} dk). Geçmiş sonuçlar geleceği garanti etmez; yatırım tavsiyesi değildir.")


if __name__ == "__main__":
    main()
