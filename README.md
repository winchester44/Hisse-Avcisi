# Hisse Avcısı

BIST, ABD borsaları ve kripto paralar için bir analiz ve araştırma platformu. Streamlit üzerinde çalışır. Veri çekme, teknik analiz, makine öğrenmesi tahmini, kural tabanlı sinyal motoru, backtest ve gün içi işlem planlama araçlarını tek bir arayüzde toplar.

Bu bir eğitim ve araştırma aracıdır, yatırım tavsiyesi vermez. Kendi ölçümlerimize göre şu an para kazandıran kanıtlanmış bir avantajı da yoktur; ayrıntılar aşağıda, [Ne kadar güvenilir?](#ne-kadar-güvenilir) bölümünde.

## Modüller

Kenar çubuğundan seçilen sekiz mod vardır:

| Mod | Ne yapar |
|---|---|
| Bireysel Hisse Analizi | TradingView tarzı grafik, teknik göstergeler, ML tahmini, FinBERT haber duygusu, strateji backtestleri, temel analiz ve yapay zeka sekmeleri |
| Quant-AI Sinyal Motoru | Momentum, hareketli ortalama, pivot, Donchian, ASO, WaveTrend, uyarlamalı MACD gibi kural tabanlı stratejilerin oylamasıyla AL / SAT / BEKLE sinyali |
| Backtest Simülatörü | Quant-AI stratejisinin geçmiş veride simülasyonu: komisyon, ATR tabanlı kayma, sermaye eğrisi, al-tut karşılaştırması |
| Hisse Tarama | ABD (finviz), BIST ve TEFAS fon taraması |
| Portföy Optimizasyonu | Markowitz etkin sınır |
| Makro Ekonomi | FRED verileriyle makro gösterge paneli |
| Al-Sat Simülasyonu (Bot) | Kağıt üzerinde işlem botu ve Gün İçi İşlem Masası |
| Performans Raporu | Quantstats raporu |

### Gün İçi İşlem Masası (ORB)

Bot modunun içindeki açılış aralığı kırılımı (opening range breakout) masası:

- BIST (10:00–18:00) ve ABD seanslarında 5 dakikalık barlarla kırılım taraması
- Midas'a girilecek bekleyen emir planı: alış için stop limit emri (tetik, açılış aralığı tepesinin bir fiyat adımı üstü), satış için kâr al ve zarar durdur. BIST fiyat adımlarına uyar.
- Pozisyon büyüklüğü ve risk kapısı (Geçti / Kaldı)
- Monte Carlo "Zaman Makinesi", ORB backtesti ve yerel kağıt işlem defteri

Yahoo verisi yaklaşık 15 dakika gecikmelidir. Bu yüzden planlar, kırılımdan önce aracı kuruma bırakılacak bekleyen emirler olarak tasarlanmıştır. Uygulama hiçbir zaman aracı kuruma emir göndermez.

### Yapay zeka entegrasyonları

Ağır modeller açılışta değil, yalnızca butona basıldığında yüklenir.

- **Kronos:** Mum çubuğu verisiyle eğitilmiş bir zaman serisi modeli.
- **TradingAgents:** LangGraph tabanlı çoklu ajan analizi. LLM sağlayıcısı `.env` ile seçilir.
- **FinBERT:** Haber duygu analizi.
- **`advanced_finai_engine.py`:** FinRL, FinRobot, freqtrade ve ai-berkshire fikirlerinin dış repo ya da LLM gerektirmeyen yeniden yazımı. Efsanevi yatırımcı analizi, boğa/ayı tartışması, akıllı stoplar, hendek (moat) analizi ve piyasa rejimi tespiti içerir.

## Ne kadar güvenilir?

Son ölçüm 22 Aralık 2026'da `SISTEM_TESTI.bat` ile, canlı Yahoo verisinde yapıldı (aksi yazmıyorsa). Aynı sonuçlar `olcumler.py` üzerinden uygulama ekranlarında da gösterilir:

| Ne ölçüldü | Sonuç |
|---|---|
| ML tahmini (5 yıl, 10 BIST hissesi) | Ortalama walk-forward doğruluğu %62,2. Her gün "yükselmez" diyen naif tahmin %71,7 tutturuyor. Model 10 hissenin hiçbirinde naif tahmini geçemedi (AUC 0,50). |
| Quant-AI günlük stratejisi (25 BIST hissesi, Şubat 2023 – Aralık 2026, %0,1 komisyon + kayma) | Tipik sonuç -%10,8, al-tut +%95,4. Al-tut'u 3/25 hissede geçti; rastgele zamanlama denemelerinin yalnızca %20'sinden iyi. |
| Kronos (5 BIST hissesi, 5 günlük yön) | Ortalama isabet %49,3, naif tahmin %53,7. |
| Quant-AI günlük stratejisi (22 Aralık 2026'da düzeltilmiş motorla, 19 ABD hissesi + THYAO, yaklaşık 5 yıl, %0,1 komisyon + kayma; Yahoo dışı veri) | Tipik (geometrik ortalama) sonuç -%18,6, al-tut +%38,1. Al-tut'u 4/20 hissede geçti; sinyalin zamanlaması rastgele zamanlamadan ayırt edilemedi. |
| 200 gün trend filtresi, ayda bir kontrol (aynı ABD hisseleri, dört ayrı 5 yıllık dönem) | Dört dönemde de artıda. Düşüş al-tut'tan sığ, ama getiri çoğunlukla al-tut'un altında. 25 BIST hissesinde al-tut kadar getirdi, düşüşü azaltmadı (ikisi de -%26). |
| "En güçlü 5 hisse" momentum sepeti (25 BIST hissesi, 5 yıl) | Toplam +%1061, eşit ağırlık +%575; ama ikinci yarıda faizin altında kaldı (%45 / %107). Bu sonuç geniş testte doğrulanmadı (alt satır). |
| "En güçlü 5 hisse" şans testi (`MOMENTUM_TESTI.bat`, 129 BIST hissesi, 2012-2026) | Yıllık %22,9, eşit ağırlık %29,6, en büyük düşüş -%66. Rastgele sepetlerin %48,8'ini geçti, yani şanstan farksız. 6 ölçütün hiçbirini geçemedi; uygulamaya eklenmedi. |
| ABD endeks kuralları (`ABD_TESTI.bat`, SPY 1994-2026 ve QQQ 2000-2026) | 8 kuralın hiçbiri kalıcı üstünlük göstermedi. 12 ay momentum SPY'de yıllık %11,0 (al-tut %10,6), en büyük düşüş -%34 (al-tut -%55); 200 gün trend %9,9 ve -%25. İkisi de getiri değil, düşüş azaltma aracıdır. |
| ABD momentum sepeti (169 hisse, 2004-2026, en güçlü 20) | Yıllık %11,1, eşit ağırlık %11,9; 6 ölçütün 1'ini geçti. |
| BIST ORB (60 gün, 428 işlem) | İşlem başına ortalama sonuç %0,1 komisyonla -0,37R, komisyonsuz -0,15R. |

Uygulama bu yüzden kendi sonuçlarını olduğundan iyi göstermemek için şunları yapar:

- **ML doğruluğu:** %50 ile değil, naif tahminle karşılaştırılır. Olasılık, walk-forward test tahminleriyle kalibre edilir (isotonic regresyon). Model 5 yıllık veriyle eğitilir.
- **Backtest:** Sonucun şanstan ayırt edilip edilemediğini gösteren Probabilistic Sharpe oranı, al-tut'u geçme olasılığı ve BIST için USD bazında getiri gösterilir. Aynı paranın faizde kazanacağı tutar da yanında yazar.
- **Ölçüm notları:** ML, Quant-AI ve Kronos ekranlarında sinyalin geçmişte ne kadar tuttuğu yazar.
- **Quant-AI skoru:** Bir olasılık değil, stratejilerin oy oranıdır. Ekranda "Uzlaşı Skoru" olarak gösterilir.
- **ORB backtesti:** Zarar ettiren ya da 30'dan az işlem içeren sonuçlar için uyarı çıkar.

Gerçek parayla denemeden önce:

- Önce kağıt üzerinde en az 100 işlem yapın.
- Komisyon ve kaymayı hesaba katın.
- Birçok ayar deneyip en iyisini seçmenin sonucu şişirdiğini unutmayın.
- TL getirilerini enflasyona ya da USD'ye göre değerlendirin.

## Kurulum

Gereksinim: Windows ve Python 3.10 veya üzeri.

1. `.env.example` dosyasını `.env` adıyla kopyalayın ve kullanacağınız anahtarları girin. Hepsi isteğe bağlıdır; anahtarı olmayan özellikler çalışmaz ama uygulama açılır.

   | Değişken | Ne için |
   |---|---|
   | `FRED_API_KEY` | Makro panel |
   | `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GOOGLE_API_KEY` | TradingAgents'ın kullanacağı LLM'ler |
   | `LLM_PROVIDER`, `LLM_MODEL_NAME` | Hangi LLM'in kullanılacağı |
   | `FINANCIAL_DATASETS_API_KEY`, `FINANCIAL_DATASETS_URL` | Financial Datasets komut satırı istemcisi (arayüzde kullanılmaz) |
   | `FINBERT_OFFLINE_ONLY` | FinBERT'i yalnızca yerel modelle çalıştırmak için `1` |

2. **`BASLAT.bat`** dosyasına çift tıklayın. Betik sırasıyla şunları yapar:
   - Python'u bulur.
   - İnternet bağlantısını kontrol eder.
   - `requirements.txt` değiştiyse ya da paketler eksikse kütüphaneleri kurar, değilse bu adımı atlar.
   - Tarayıcıda `http://127.0.0.1:8501` adresini açar.

   Elle çalıştırmak için:

   ```powershell
   py -m pip install -r requirements.txt
   py -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1
   ```

Streamlit 1.58'e sabitlenmiştir. Grafik bileşeni `st.components.v1.html` kullanıyor ve bu API'nin ileride kaldırılacağı duyuruldu; grafik taşınana kadar Streamlit'i yükseltmeyin.

`.env` gizli anahtarlarınızı içerir ve `.gitignore` listesindedir. GitHub'a yüklemeyin.

## Proje yapısı

| Dosya | İçerik |
|---|---|
| `app.py` | Streamlit arayüzü (tüm modlar) |
| `stock_analyzer.py` | Veri çekme, teknik göstergeler, ML modeli, tarayıcılar, FinBERT |
| `quant_ai_engine.py` | Kural tabanlı sinyal motoru |
| `backtest_engine.py` | Backtest motoru (canlı Quant-AI motorunu geçmişte gün gün çalıştırır) ve Probabilistic Sharpe |
| `stratejiler.py` | Yayımlanmış stratejilerin standart ayarlarla karşılaştırması |
| `momentum_testi.py` | "En güçlü 5 hisse" kuralının şans testi (`MOMENTUM_TESTI.bat`) |
| `abd_testi.py` | Araştırmalardaki kuralların ABD borsasında sınanması (`ABD_TESTI.bat`) |
| `olcumler.py` | Ekranlarda gösterilen ölçüm sonuçları |
| `price_guard.py` | Bozuk fiyat verisini (eksi fiyat, tek mumluk sıçrama) ayıklar |
| `sistem_testi.py` | Sistemi gerçek BIST verisiyle sınar (`SISTEM_TESTI.bat`) |
| `ai_integrations.py` | Kronos, TradingAgents ve yeni AI özelliklerinin cephe katmanı |
| `advanced_finai_engine.py` | Dış bağımlılıksız AI analiz sınıfları |
| `day_trade_toolkit.py`, `day_trade_ui.py` | Gün İçi İşlem Masası (mantık ve arayüz) |
| `intraday_strategy_engine.py` | Kağıt işlem botunun gün içi motoru |
| `financial_mcp.py` | Financial Datasets MCP istemcisi |
| `extension_server.py`, `chrome_extension/` | Midas emir formunu dolduran eklenti ve anahtar korumalı köprüsü (uygulamaya bağlı değil; emri göndermez) |
| `Average Sentiment Oscillator/` | ASO göstergesinin orijinal Matriks formülü |

Sonu `-main` ya da `-master` ile biten klasörler, kurulum yerine `sys.path` ile kullanılan açık kaynak projelerin kopyalarıdır. Bunlar Kronos, TradingAgents, tradingview-mcp ve `trade/` altındaki grafik ve makro panel bileşenleridir.

## Testler

pytest yoktur. Her test scripti tek başına çalışır ve sonuçları GEÇTİ/KALDI olarak yazar:

```powershell
py full_system_test.py        # advanced_finai_engine, sentetik veri, hızlı
py test_new_integrations.py   # yeni entegrasyonlar
py gercek_para_testi.py       # gerçek para güvenliği: veri birimleri, risk kapısı, emir köprüsü
py quick_test.py              # canlı veriyle backtest
py reliability_test.py        # kriz dönemlerinde ML ve backtest (ağ yoğun)
py dup_check.py               # yinelenen fonksiyon raporu
```

## Yasal uyarı

Bu yazılım eğitim ve araştırma amacıyla geliştirilmiştir. Ürettiği tahminler, sinyaller ve raporlar yatırım tavsiyesi değildir. Gerçek parayla işlem yapmadan önce kendi araştırmanızı yapın; yalnızca SPK yetkili kurumlarla ve kaybetmeyi göze alabileceğiniz tutarlarla işlem yapın.
