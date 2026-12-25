"""
momentum_testi.py — "En güçlü 5 hisse" kuralının üstünlüğü gerçek mi, şans mı?

Çalıştırma:  MOMENTUM_TESTI.bat  (çift tık)  ya da  python momentum_testi.py
Sonuç:       momentum_testi_sonuc.txt  (aynı klasöre yazılır)

Kural: ay sonunda, son 12 ayda (son ay hariç) en çok yükselen 5 hisse ertesi açılışta eşit ağırlıkla alınır.
Uygulamanın dosyalarını değiştirmez, emir göndermez. Geçme ölçütleri sonuç görülmeden önce yazıldı (bkz. karar()).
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

import stratejiler as sj
from price_guard import clean_prices, fix_jumps

BASLANGIC = pd.Timestamp("2012-01-01")
LIKIT = 100          # o ayın en çok işlem gören 100 hissesi (geçmiş 6 ay; bugünün listesi değil)
ADET = 5
DENEME = 5000        # rastgele sepet sayısı
TAVAN = 0.095        # ertesi açılış tavandaysa alım yapılamaz, sıradaki hisseye geçilir

# Uzun süredir işlem gören hisseler. Sonradan gerileyenler de bilerek listededir.
HISSELER = """
AEFES AFYON AGESA AKBNK AKCNS AKENR AKFGY AKGRT AKSA AKSEN AKSGY ALARK ALBRK ALCTL ALGYO ALKIM ANELE ANHYT ANSGR ARCLK
ARENA ASELS ASUZU AYEN AYGAZ BAGFS BANVT BIMAS BIZIM BJKAS BRISA BRSAN BUCIM BURCE CCOLA CEMTS CIMSA CLEBI CRFSA DEVA
DOAS DOHOL ECILC ECZYT EGEEN EKGYO ENKAI EREGL FENER FROTO GARAN GLYHO GOLTS GOODY GSDHO GSRAY GUBRF HALKB HEKTS HLGYO
HURGZ ICBCT IHEVA IHLAS INDES ISCTR ISDMR ISFIN ISGYO ISMEN IZMDC KAREL KARSN KARTN KATMR KCHOL KLGYO KLMSN KONYA KORDS
KRDMD LOGO METRO MGROS NETAS NTHOL NUHCM ODAS OTKAR OYAKC PARSN PETKM PETUN PGSUS PNSUT PRKME QNBTR RYSAS SAHOL SARKY
SASA SELEC SISE SKBNK SNGYO TATGD TAVHL TCELL THYAO TKFEN TMSN TOASO TRGYO TSKB TSPOR TTKOM TTRAK TUKAS TUPRS TURSG
ULKER VAKBN VAKKO VESBE VESTL VKGYO YATAS YKBNK ZOREN
""".split()

_satirlar = []


def yaz(s=""):
    print(s, flush=True)
    _satirlar.append(str(s))
    with open(os.path.join(KLASOR, "momentum_testi_sonuc.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_satirlar) + "\n")


def veri_indir():
    G, duzeltilen, yok = {}, 0, []
    for k, t in enumerate(HISSELER, 1):
        print(f"\r   indiriliyor {k}/{len(HISSELER)}  {t:6s}", end="", flush=True)
        for _ in range(3):
            try:
                d = yf.download(t + ".IS", start=BASLANGIC - pd.DateOffset(months=18), interval="1d",
                                auto_adjust=True, progress=False)
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                d = clean_prices(d[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna())
                d = d[~d.index.duplicated()]
                if d.index.tz is not None:
                    d.index = d.index.tz_localize(None)
                d = fix_jumps(d)
                duzeltilen += d.attrs["sicrama"]
                if len(d) >= 300:
                    G[t] = d
                break
            except Exception:
                time.sleep(2)
        if t not in G:
            yok.append(t)
    print("\r" + " " * 50 + "\r", end="")
    return G, duzeltilen, yok


def tablo(G):
    """Aylık karar tabloları: P (ay sonu kapanışları), R (açılıştan açılışa aylık getiri), M (maliyet), uygun."""
    C, O, V = (pd.DataFrame({t: d[k] for t, d in G.items()}).sort_index() for k in ("Close", "Open", "Volume"))
    # Tek tük hissede veri olan günler (tatil kalıntısı) takvimden çıkarılır
    dolu = C.notna().sum(axis=1) >= 0.5 * C.notna().sum(axis=1).rolling(21, min_periods=1).median()
    C, O, V = C[dolu], O[dolu], V[dolu]
    A = pd.DataFrame({t: sj.atr_yuzde(d) for t, d in G.items()}).reindex(C.index).ffill()
    son = np.flatnonzero(sj._ay_sonu(C.index))
    Cf = C.ffill()
    Of = O.where(O.notna(), Cf.shift())          # işlem görmeyen günde önceki kapanış
    giris = Of.values[son + 1]
    cikis = np.vstack([giris[1:], Cf.values[-1]])
    P = Cf.iloc[son]
    R = pd.DataFrame(cikis / giris - 1, index=P.index, columns=C.columns)
    M = pd.DataFrame(sj.KOMISYON + sj.KAYMA * A.values[son], index=P.index, columns=C.columns)
    hacim = (C * V).rolling(126, min_periods=100).median().iloc[son]
    sira = hacim.where(C.iloc[son].notna().values).rank(axis=1, ascending=False)
    acilis = O.values[son + 1]
    alinir = np.isfinite(acilis) & (acilis / Cf.values[son] - 1 < TAVAN)
    uygun = (sira <= LIKIT) & (C.notna().cumsum().iloc[son] > 252) & alinir & R.notna()
    b = P.index >= BASLANGIC - pd.DateOffset(months=1)
    return P, R[b], M[b], uygun[b], pd.DatetimeIndex(C.index[son + 1])[b], C.index[-1]


def skor(P, bak, atla):
    return P.shift(atla) / P.shift(bak) - 1


def oynat(sec, R, M):
    """Eşit ağırlıklı aylık sepet. sec: ay x deneme x adet hisse sırası. Dönüş: ay x deneme net getiri, devir."""
    T, N, k = sec.shape
    r, m = R.fillna(0).values, M.fillna(M.stack().median()).values
    out, devir = np.empty((T, N)), np.empty((T, N))
    w, satir = np.zeros((N, r.shape[1])), np.arange(N)[:, None]
    for i in range(T):
        h = np.zeros_like(w)
        h[satir, sec[i]] = 1.0 / k
        fark = np.abs(h - w)
        mal = fark @ m[i]
        devir[i] = fark.sum(axis=1) / 2
        g = (h * r[i]).sum(axis=1)
        out[i] = (1 - mal) * (1 + g) - 1
        w = h * (1 + r[i]) / (1 + g)[:, None]
    return out, devir


def en_iyiler(S, uygun, k):
    s = S.where(uygun).values
    return np.argsort(-np.where(np.isfinite(s), s, -np.inf), axis=1, kind="stable")[:, None, :k]


def esit_agirlik(R, M, uygun):
    r, m, u = R.fillna(0).values, M.fillna(0).values, uygun.values
    w, out = np.zeros(r.shape[1]), []
    for i in range(len(r)):
        h = u[i] / max(u[i].sum(), 1)
        mal = (np.abs(h - w) * m[i]).sum()
        g = (h * r[i]).sum()
        out.append((1 - mal) * (1 + g) - 1)
        w = h * (1 + r[i]) / (1 + g)
    return np.array(out)


def rastgele_secim(sec, uygun, gecerli, rng):
    """Momentumla aynı sayıda hisseyi, aynı aylarda, rastgele değiştiren sepetler."""
    T, _, k = sec.shape
    out = np.empty((T, DENEME, k), int)
    for i in range(T):
        aday = np.flatnonzero(uygun.values[i] & gecerli.values[i])
        kalan = k if i == 0 else k - len(np.intersect1d(sec[i, 0], sec[i - 1, 0]))
        z = np.full((DENEME, uygun.shape[1]), -1.0)
        z[:, aday] = rng.random((DENEME, len(aday)))
        if i:  # rastgele 'kalan' hisse çıkar, geri kalanlar uygunlarsa yerinde durur
            tut = np.argsort(rng.random((DENEME, k)), axis=1)[:, :k - kalan]
            r = np.arange(DENEME)[:, None]
            eski = np.take_along_axis(out[i - 1], tut, axis=1)
            z[r, eski] += np.where(z[r, eski] >= 0, 2.0, 0.0)
        out[i] = np.argsort(-z, axis=1)[:, :k]
    return out


def blok_aralik(x, rng, n=5000, blok=6):
    """Aylık farkın yıllık ortalaması için blok bootstrap %95 aralığı."""
    T = len(x)
    bas = rng.integers(0, T, (n, T // blok + 1))
    idx = ((bas[:, :, None] + np.arange(blok)) % T).reshape(n, -1)[:, :T]
    return np.percentile(x[idx].mean(axis=1) * 1200, [2.5, 97.5])


def yuzde(g):
    return (np.prod(1 + np.asarray(g)) - 1) * 100


def yillik(g):
    return (np.prod(1 + np.asarray(g)) ** (12 / len(g)) - 1) * 100


def dusus(g):
    e = np.cumprod(1 + np.asarray(g))
    return (e / np.maximum.accumulate(np.r_[1.0, e])[1:] - 1).min() * 100


def karar(maddeler):
    yaz("\nKARAR (ölçütler sonuç görülmeden önce belirlendi)")
    for ad, ok in maddeler:
        yaz(f"   {'GEÇTİ' if ok else 'KALDI'}  {ad}")
    gecen = sum(ok for _, ok in maddeler)
    if gecen == len(maddeler):
        yaz("   SONUÇ: Üstünlük şansla açıklanamıyor. Sıradaki adım gerçek para değil, kağıt üzerinde takip.")
    else:
        yaz(f"   SONUÇ: {len(maddeler)} ölçütün {gecen} tanesi geçti. Kural güvenilir sayılmaz, uygulamaya sinyal olarak eklenmemeli.")
    return gecen == len(maddeler)


def calistir(G, faiz_fn=sj.tl_faiz, tohum=1, faiz_adi="TL para piyasası (varsayım)"):
    rng = np.random.default_rng(tohum)
    P, R, M, uygun, tarih, son_gun = tablo(G)
    S = skor(P, 12, 1).reindex(R.index)
    gecerli = S.notna()
    ilk = int(np.argmax((uygun & gecerli).sum(axis=1).values >= 4 * ADET))
    R, M, uygun, S, gecerli, tarih = (x[ilk:] for x in (R, M, uygun, S, gecerli, tarih))
    evren = uygun & gecerli
    sec = en_iyiler(S, uygun, ADET)
    mom, devir = oynat(sec, R, M)
    mom = mom[:, 0]
    esit = esit_agirlik(R, M, evren)
    gun = pd.date_range(tarih[0], son_gun)
    f = pd.Series(faiz_fn(gun), index=gun)
    dilim = pd.Series(np.searchsorted(tarih, gun, side="right") - 1, index=gun)
    faiz = (1 + f).groupby(dilim.values).prod().values - 1
    T, orta = len(mom), len(mom) // 2

    yaz(f"   Dönem {tarih[0]:%d.%m.%Y} – {son_gun:%d.%m.%Y}, {T} ay; her ay ortalama {evren.sum(axis=1).mean():.0f} hisse arasından seçim")
    yaz("\n1) SONUÇ (komisyon %0,1 + kayma)")
    for ad, g in ((f"En güçlü {ADET}", mom), ("Hepsine eşit ağırlık", esit), (faiz_adi, faiz)):
        yaz(f"   {ad:28s} yıllık %{yillik(g):6.1f}   en büyük düşüş (ay sonu) %{dusus(g):4.0f}   "
            f"ilk yarı yıllık %{yillik(g[:orta]):6.1f}   ikinci yarı yıllık %{yillik(g[orta:]):6.1f}")
    yaz(f"   Yılda ortalama {devir[1:].mean() * 12:.1f} kez portföy değişiyor.")

    yaz("\n2) YIL YIL (%)")
    Y = pd.DataFrame({"m": mom, "e": esit, "f": faiz}, index=tarih).groupby(tarih.year).agg(yuzde)
    for y, r in Y.iterrows():
        yaz(f"   {y}   en güçlü {ADET} {r.m:7.0f}   eşit ağırlık {r.e:7.0f}   faiz {r.f:5.0f}")
    yaz(f"   Eşit ağırlığı geçtiği yıl: {(Y.m > Y.e).sum()}/{len(Y)}   faizi geçtiği yıl: {(Y.m > Y.f).sum()}/{len(Y)}")

    yaz(f"\n3) ŞANS TESTİ ({DENEME} rastgele {ADET} hisselik sepet, aynı sıklıkta değişim)")
    ras, _ = oynat(rastgele_secim(sec, uygun, gecerli, rng), R, M)
    son = np.log1p(ras).sum(axis=0)
    dilim_ = (son < np.log1p(mom).sum()).mean() * 100
    q = [(np.exp(np.percentile(son, p) * 12 / T) - 1) * 100 for p in (5, 50, 95)]
    yaz(f"   Rastgele sepetler yıllık: tipik %{q[1]:.1f} (%5-%95: {q[0]:.1f} – {q[2]:.1f}).  "
        f"Kural rastgele sepetlerin %{dilim_:.1f} kadarını geçti.")
    fark = mom - esit
    t = fark.mean() / fark.std(ddof=1) * T ** 0.5
    a, b = blok_aralik(fark, rng)
    yaz(f"   Eşit ağırlığa fark: yılda {fark.mean() * 1200:+.1f} puan, t = {t:.2f}, %95 aralık {a:+.1f} ile {b:+.1f} puan")

    yaz("\n4) AYARLARA BAĞLI MI? (18 yakın ayar; en iyisini seçmek için değil)")
    iyi, hepsi = 0, []
    for bak in (6, 9, 12):
        for atla in (0, 1):
            s = skor(P, bak, atla).reindex(R.index)
            for k in (5, 10, 20):
                g = oynat(en_iyiler(s, evren & s.notna(), k), R, M)[0][:, 0]
                hepsi.append((yillik(g), bak, atla, k))
                iyi += yillik(g) > yillik(esit)
    for k in (5, 10, 20):
        yaz(f"   {k:2d} hisse: " + "  ".join(f"{b} ay{' (son ay hariç)' if a_ else ''} %{v:.0f}" for v, b, a_, kk in hepsi if kk == k))
    yaz(f"   Eşit ağırlığı geçen ayar: {iyi}/18")

    yaz("\n5) TEK HİSSEYE BAĞLI MI?")
    katki = pd.Series(0.0, index=R.columns)
    for i in range(T):
        katki.iloc[sec[i, 0]] += R.fillna(0).values[i, sec[i, 0]] / ADET
    ust = list(katki.nlargest(3).index)
    for n in (1, 3):
        g = oynat(en_iyiler(S.drop(columns=ust[:n]), uygun.drop(columns=ust[:n]), ADET), R.drop(columns=ust[:n]),
                  M.drop(columns=ust[:n]))[0][:, 0]
        e = esit_agirlik(R.drop(columns=ust[:n]), M.drop(columns=ust[:n]), evren.drop(columns=ust[:n]))
        yaz(f"   {', '.join(ust[:n])} hiç olmasaydı: yıllık %{yillik(g):.1f}, eşit ağırlık %{yillik(e):.1f}")

    return karar([
        ("Rastgele sepetlerin en az %95'ini geçti", dilim_ >= 95),
        ("Eşit ağırlığa farkta t en az 2", t >= 2),
        ("İki yarıda da eşit ağırlığı geçti", all(yillik(mom[s]) > yillik(esit[s]) for s in (slice(orta), slice(orta, None)))),
        ("İki yarıda da faizi geçti", all(yillik(mom[s]) > yillik(faiz[s]) for s in (slice(orta), slice(orta, None)))),
        ("18 yakın ayarın en az 14'ü eşit ağırlığı geçti", iyi >= 14),
        ("En çok kazandıran 3 hisse olmadan da eşit ağırlığı geçti", yillik(g) > yillik(e)),
    ])


if __name__ == "__main__":
    t0 = time.time()
    yaz(f"EN GÜÇLÜ 5 HİSSE TESTİ — {pd.Timestamp.now():%d.%m.%Y %H:%M}")
    G, duzeltilen, yok = veri_indir()
    if len(G) < 40:
        yaz(f"Yalnızca {len(G)} hissenin verisi indi. İnternet bağlantısını kontrol edip tekrar deneyin.")
        sys.exit(1)
    yaz(f"   {len(G)} hisse indi" + (f"; verisi olmayan: {', '.join(yok)}" if yok else ""))
    yaz(f"   Günlük sınırı aşan {duzeltilen} fiyat sıçraması bölünme sayılıp düzeltildi.")
    try:
        calistir(G)
    except Exception as e:
        yaz(f"   Test tamamlanamadı: {type(e).__name__}: {e}")
    yaz("\nEksik kalan: Yahoo borsadan çıkarılmış hisseleri vermez; bu yüzden bütün hisse sonuçları biraz iyimserdir.")
    yaz(f"Bitti ({(time.time() - t0) / 60:.0f} dk). Geçmiş sonuçlar geleceği garanti etmez; yatırım tavsiyesi değildir.")
