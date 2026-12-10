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

Sistemi 10 Aralık 2026'da canlı Yahoo verisiyle ölçtük:

| Ne ölçüldü | Sonuç |
|---|---|
| ML tahmini (5 yıl, 14 sembol) | Ortalama walk-forward doğruluğu %62,7. Her gün "yükselmez" diyen naif tahmin %70,4 tutturuyor. Model 14 sembolün hiçbirinde naif tahmini geçemedi. |
| Quant-AI günlük stratejisi (5 yıl, %0,1 komisyon + kayma) | Al-tut'u yalnızca 2/14 sembolde geçti (BTC ve ETH). |
| BIST ORB (60 gün, 8 hisse) | İşlem başına ortalama sonuç %0,1 komisyonla yaklaşık -0,34R. Komisyon sıfır olsa bile hafif eksi. |

Uygulama bu yüzden kendi sonuçlarını olduğundan iyi göstermemek için şunları yapar:

- **ML doğruluğu:** %50 ile değil, naif tahminle karşılaştırılır. Olasılık, walk-forward test tahminleriyle kalibre edilir (isotonic regresyon). Model 5 yıllık veriyle eğitilir.
- **Backtest:** Sonucun şanstan ayırt edilip edilemediğini gösteren Probabilistic Sharpe oranı, al-tut'u geçme olasılığı ve BIST için USD bazında getiri gösterilir.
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
   | `FINANCIAL_DATASETS_API_KEY`, `FINANCIAL_DATASETS_URL` | Gerçek zamanlı MCP sekmesi |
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
| `backtest_engine.py` | Backtest motoru ve Probabilistic Sharpe |
| `ai_integrations.py` | Kronos, TradingAgents ve yeni AI özelliklerinin cephe katmanı |
| `advanced_finai_engine.py` | Dış bağımlılıksız AI analiz sınıfları |
| `day_trade_toolkit.py`, `day_trade_ui.py` | Gün İçi İşlem Masası (mantık ve arayüz) |
| `intraday_strategy_engine.py` | Kağıt işlem botunun gün içi motoru |
| `financial_mcp.py` | Financial Datasets MCP istemcisi |
| `extension_server.py`, `chrome_extension/` | Midas için eski Chrome eklentisi köprüsü (uygulamaya bağlı değil) |
| `Average Sentiment Oscillator/` | ASO göstergesinin orijinal Matriks formülü |

Sonu `-main` ya da `-master` ile biten klasörler, kurulum yerine `sys.path` ile kullanılan açık kaynak projelerin kopyalarıdır. Bunlar Kronos, TradingAgents, tradingview-mcp ve `trade/` altındaki grafik ve makro panel bileşenleridir.

## Testler

pytest yoktur. Her test scripti tek başına çalışır ve sonuçları GEÇTİ/KALDI olarak yazar:

```powershell
py full_system_test.py        # advanced_finai_engine, sentetik veri, hızlı
py test_new_integrations.py   # yeni entegrasyonlar
py quick_test.py              # canlı veriyle backtest
py reliability_test.py        # kriz dönemlerinde ML ve backtest (ağ yoğun)
py dup_check.py               # yinelenen fonksiyon raporu
```

## Yasal uyarı

Bu yazılım eğitim ve araştırma amacıyla geliştirilmiştir. Ürettiği tahminler, sinyaller ve raporlar yatırım tavsiyesi değildir. Gerçek parayla işlem yapmadan önce kendi araştırmanızı yapın; yalnızca SPK yetkili kurumlarla ve kaybetmeyi göze alabileceğiniz tutarlarla işlem yapın.
