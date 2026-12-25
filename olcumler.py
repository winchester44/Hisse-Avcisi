"""
olcumler.py — Uygulamadaki sinyallerin geçmişte ne kadar tuttuğuna dair ölçülmüş sonuçlar.

Ekranlardaki notlar buradan gelir. BIST sayıları sistem_testi.py çıktısından alındı; testi yeniden
çalıştırıp sonuç değişirse buradaki sayıları da güncelleyin. Ölçülmemiş piyasa için sayı uydurulmaz.
"""
TARIH = "22.12.2026"

ML = {
    "bist": "10 BIST hissesi, 5 yıl: model %62,2, naif tahmin %71,7 tutturdu. Model 10 hissenin hiçbirinde "
            "naif tahmini geçemedi (AUC 0,50; yazı tura da 0,50'dir).",
    "us": "19 ABD hissesi ve THYAO, 5 yıl: model %56,4, naif tahmin %65,2 tutturdu. Model 20 hissenin hiçbirinde "
          "naif tahmini geçemedi (AUC 0,51; yazı tura da 0,50'dir).",
}
QUANT = {
    "bist": "25 BIST hissesi, Şubat 2023 – Aralık 2026, komisyon ve kayma dahil: bu sinyale uyan tipik sonuç -%10,8, "
            "al-tut +%95,4, TL para piyasası yaklaşık +%173 (stratejinin nakdine faiz işletilmedi). Al-tut'u 3/25 hissede geçti, üçü de değer kaybeden "
            "hisselerdi. SAT denen hisseler sonraki 20 günde AL denenler kadar yükseldi (%2,70 ve %2,67).",
    "us": "19 ABD hissesi ve THYAO, yaklaşık 5 yıl, komisyon ve kayma dahil: bu sinyale uyan tipik sonuç -%18,6, "
          "al-tut +%38,1. Al-tut'u 4/20 hissede geçti; zamanlaması rastgele zamanlamadan ayırt edilemedi.",
}
KRONOS = {
    "bist": "5 BIST hissesi: Kronos'un yön isabeti ortalama %49,3, naif tahminin %53,7. Yalnızca 1 hissede (EREGL) "
            "naif tahmini geçti; beş denemede birinin şansla geçmesi olağandır.",
}


def olcum_notu(tablo, piyasa):
    """Ekranda gösterilecek tek paragraf. piyasa: detect_market_type() çıktısı."""
    if piyasa in tablo:
        return f"**Bu sinyal geçmişte ne kadar tuttu? ({TARIH} ölçümü)** {tablo[piyasa]}"
    ad = {"us": "ABD hisselerinde", "bist": "BIST'te", "crypto": "kriptoda"}.get(piyasa, "bu piyasada")
    diger = next(iter(tablo.values()))
    return f"**Bu sinyal {ad} henüz ölçülmedi.** Ölçülen piyasadaki sonuç: {diger}"
