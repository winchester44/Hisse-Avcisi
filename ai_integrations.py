"""
AI Entegrasyon Katmani - Kronos, TradingAgents ve advanced_finai_engine sınıflarını Borsa Claude v3'e baglar.
Bu modul, ana projenin akisini bozmadan yeni AI ozelliklerini opsiyonel olarak sunar.

Gelismis Ozellikler:
 - Kronos + Sentiment Sinerjisi: FinBERT sentiment skoru Kronos tahmin pipeline'ina enjekte edilir
 - Efsanevi Yatırımcılar, Boğa-Ayı münazarası, FinRobot, Freqtrade, Berkshire, FinRL (LLM gerektirmez)

Not (2026-12-08): ai-hedge-fund-main'in yeni sürümünde src/ olmadığı için AI Hedge Fund CLI,
Multi-Agent Debate ve RAG köprüleri kaldırıldı.
"""
import sys
import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

_PROVIDER_INFO = {
    "deepseek": ("DeepSeek", "DEEPSEEK_API_KEY"),
    "google":   ("Google Gemini", "GOOGLE_API_KEY"),
    "openai":   ("OpenAI", "OPENAI_API_KEY"),
    "ollama":   ("Ollama (yerel)", "LLM_PROVIDER/LLM_MODEL_NAME"),
}


def _quota_message(system_name: str, provider: str, err_msg: str):
    """LLM kota/bakiye hatasıysa kullanıcıya doğru sağlayıcıyı söyleyen mesaj döndürür, değilse None."""
    low = (err_msg or "").lower()
    if any(k in low for k in ("resource_exhausted", "429", "quota", "insufficient_quota", "balance")):
        name, key = _PROVIDER_INFO.get((provider or "").lower(), (provider or "LLM", "API anahtarı"))
        return (f"{system_name} pasif: {name} API kotanız/bakiyeniz dolmuş veya yetersiz. "
                f".env dosyasındaki {key} değerini güncelleyin ya da LLM_PROVIDER'ı değiştirin.")
    return None

# ──────────────────────────────────────────────────────────────────────────────
# 1. KRONOS FOUNDATION MODEL ENTEGRASYONU
# ──────────────────────────────────────────────────────────────────────────────
_KRONOS_PREDICTOR = None


def _get_kronos_predictor():
    """Kronos modeli ve tokenizer'ı süreç başına BİR KEZ yükler (her tıklamada
    HuggingFace'ten yeniden yüklemek saniyeler ve yüzlerce MB RAM harcıyordu)."""
    global _KRONOS_PREDICTOR
    if _KRONOS_PREDICTOR is None:
        kronos_path = os.path.join(BASE_DIR, 'Kronos-master')
        if kronos_path not in sys.path:
            sys.path.append(kronos_path)
        from model import Kronos, KronosTokenizer, KronosPredictor
        tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
        model = Kronos.from_pretrained("NeoQuasar/Kronos-mini")
        _KRONOS_PREDICTOR = KronosPredictor(model, tokenizer, max_context=512)
    return _KRONOS_PREDICTOR


def run_kronos_prediction(df: pd.DataFrame, horizon: int = 5, sentiment_score: float = None):
    """
    Kronos (Finansal Mum Cubugu Dili Modeli) ile fiyat tahmini yapar.
    Orijinal ML (LightGBM) modeline alternatif veya destekleyici olarak calisir.
    
    Parameters
    ----------
    df : pd.DataFrame
        OHLCV verileri (Close, Open, High, Low, Volume sutunları)
    horizon : int
        Tahmin edilecek gün sayısı
    sentiment_score : float, optional
        FinBERT'ten gelen duygu skoru (-1.0 ile +1.0 arası).
        Pozitif = yükseliş beklentisi, Negatif = düşüş beklentisi.
        Kronos tahmin pipeline'ına ek feature olarak enjekte edilir.
    """
    try:
        predictor = _get_kronos_predictor()

        df_k = df.copy()
        # Kronos kucuk harfli sutun isimlendirmeleri bekliyor
        rename_map = {'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'}
        df_k = df_k.rename(columns={k: v for k, v in rename_map.items() if k in df_k.columns})
        
        if 'volume' not in df_k.columns:
            df_k['volume'] = 0
        
        # ── Kronos + Sentiment Sinerjisi ──────────────────────────────────────
        # FinBERT sentiment skoru (-1..+1) Kronos'a ek feature olarak enjekte edilir
        if sentiment_score is not None:
            # Sentiment skorunu tüm satırlara sabit olarak ekle
            # (son günün duygu durumunu yansıtır)
            df_k['sentiment'] = float(sentiment_score)
            # Sentiment bazlı ek özellikler
            df_k['sentiment_momentum'] = df_k['close'].pct_change(5) * float(sentiment_score)
        
        # Son 90 gunu al
        df_k = df_k.tail(90)
        x_mean_c = float(df_k['close'].mean())
        x_std_c = float(df_k['close'].std())
        last_close = float(df['Close'].iloc[-1])
        x_timestamp = pd.Series(df_k.index)
        
        # Tahmin edilecek gelecek tarihler
        last_date = df_k.index[-1]
        y_timestamp_idx = pd.date_range(start=last_date, periods=horizon+1, freq='B')[1:]  # Is gunleri
        y_timestamp = pd.Series(y_timestamp_idx)
        
        # Tahmini uret (Kararlı sonuclar icin T dusuruldu, sample_count artirildi)
        pred_df = predictor.predict(
            df=df_k, 
            x_timestamp=x_timestamp, 
            y_timestamp=y_timestamp, 
            pred_len=horizon, 
            T=0.01, top_k=5, top_p=0.9, sample_count=10, verbose=False
        )
        
        raw_future_close = float(pred_df['close'].iloc[-1])
        
        # ── Mean-Reversion / Split Artefact Duzeltmesi (Delta-Z Scaling) ──────
        # Kronos 5-dakikalik verilerde egitildigi icin, gunluk serilerde sert dusus/artis
        # yasayan hisselerde (orn: BARMA) global z-score ters donusumunde yapay sicramalar
        # (%100+ artis gibi) olusabilir. Modelin z-uzayindaki goreceli degisimini (delta_z)
        # hissenin son donemdeki gercek yerel volatilitesi ile olcekliyoruz.
        z_pred = (raw_future_close - x_mean_c) / (x_std_c + 1e-5)
        z_last = (last_close - x_mean_c) / (x_std_c + 1e-5)
        delta_z = z_pred - z_last
        
        recent_returns = df['Close'].pct_change().dropna().tail(20)
        if len(recent_returns) > 3 and recent_returns.std() > 0:
            recent_vol = float(recent_returns.std() * np.sqrt(horizon))
        else:
            recent_vol = 0.02 * np.sqrt(horizon)
            
        pct_change = float(delta_z * recent_vol)
        
        # Piyasa devre kesici ve gercekcilik limiti (Circuit Breaker Guardrails)
        # BIST: 5 gunde teorik tavan max ~%61, taban -%41.
        max_guard = (1.10 ** horizon) - 1.0
        min_guard = (0.90 ** horizon) - 1.0
        pct_change = max(min_guard, min(max_guard, pct_change))
        
        # Dinamik olasilik hesabi: Getirinin yonu ve buyuklugune orantili
        # %1 getiri icin ~%58, %3+ getiri icin %70-80 araligi
        direction_boost = np.clip(pct_change * 400.0, -35.0, 35.0)
        base_prob = 50.0 + direction_boost
        
        # Sentiment ile tahmin guvenini ayarla
        if sentiment_score is not None:
            # Sentiment yonu ile fiyat yonu ayniysa guven artar
            sentiment_alignment = 1.0 if (pct_change > 0 and sentiment_score > 0) or (pct_change < 0 and sentiment_score < 0) else -1.0
            sentiment_boost = abs(sentiment_score) * 6.0 * sentiment_alignment  # max +-6% guven kaydirma
            prob = float(min(95.0, max(5.0, base_prob + sentiment_boost)))
        else:
            prob = float(min(95.0, max(5.0, base_prob)))

        # Kronos için bu veri üzerinde doğruluk ölçümü (backtest) yapılmıyor;
        # uydurma bir sayı göstermek yerine None döndürülür.
        acc = None
        return prob, acc, pct_change
    except Exception as e:
        return None, None, f"Kronos hatasi: {e}"



def get_sentiment_enhanced_df(df: pd.DataFrame, sentiment_score: float) -> pd.DataFrame:
    """
    DataFrame'e sentiment bazlı ek feature'lar ekler.
    Diğer ML modelleri (LightGBM, XGBoost) için de kullanılabilir.
    
    Eklenen Sütunlar:
    - sentiment_score: Ham FinBERT skoru (-1..+1)
    - sentiment_ma5: 5 günlük sentiment hareketli ortalama (basitleştirilmiş)
    - price_sentiment_interaction: Fiyat değişimi × sentiment çarpımı
    """
    df_out = df.copy()
    df_out['sentiment_score'] = float(sentiment_score)
    df_out['sentiment_ma5'] = float(sentiment_score)  # Tek noktada MA yok, sabit
    
    if 'Close' in df_out.columns:
        df_out['price_sentiment_interaction'] = df_out['Close'].pct_change() * float(sentiment_score)
    elif 'close' in df_out.columns:
        df_out['price_sentiment_interaction'] = df_out['close'].pct_change() * float(sentiment_score)
    
    return df_out

# ──────────────────────────────────────────────────────────────────────────────
# 2. TRADING AGENTS (LANGGRAPH) ENTEGRASYONU
# ──────────────────────────────────────────────────────────────────────────────
def run_trading_agents(ticker_symbol: str):
    """
    LangGraph tabanli Coklu Ajan (Risk Yoneticisi, Analist, Trader) sirket simulasyonu.
    """
    provider = None
    try:
        ta_path = os.path.join(BASE_DIR, 'TradingAgents-main')
        if ta_path not in sys.path:
            sys.path.append(ta_path)
            
        from tradingagents.graph.trading_graph import TradingAgentsGraph
        from tradingagents.default_config import DEFAULT_CONFIG
        import datetime
        
        config = DEFAULT_CONFIG.copy()
        # Hızlı hata bildirimi için retry limitini düşürelim
        config["max_retries"] = 2
        # Güvenli mod: .env dosyasından LLM sağlayıcısını ve modelini alalım
        provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        config["llm_provider"] = provider
        
        # Eğer model ismi tanımlıysa onu kullan, yoksa sağlayıcıya göre varsayılan ata
        env_model = os.getenv("LLM_MODEL_NAME")
        if env_model:
            config["deep_think_llm"] = env_model
            config["quick_think_llm"] = env_model
        else:
            if provider == "google":
                config["deep_think_llm"] = "gemini-2.5-flash"
                config["quick_think_llm"] = "gemini-2.5-flash"
            elif provider == "openai":
                config["deep_think_llm"] = "gpt-4o"
                config["quick_think_llm"] = "gpt-4o-mini"
            elif provider == "deepseek":
                config["deep_think_llm"] = "deepseek-reasoner"
                config["quick_think_llm"] = "deepseek-chat"
            else:
                config["deep_think_llm"] = "llama3"
                config["quick_think_llm"] = "llama3"
        
        ta = TradingAgentsGraph(debug=False, config=config)
        date_str = datetime.datetime.now().strftime("%Y-%m-%d")
        
        # Propagate: Analistlerden baslayip Portfolio Manager'a kadar inen zincirleme karar
        _, decision = ta.propagate(ticker_symbol, date_str)
        return str(decision)
    except Exception as e:
        quota = _quota_message("TradingAgents", provider, str(e)) if provider else None
        if quota:
            return quota
        return f"TradingAgents pasif (Ollama/API Key eksik veya calismiyor): {e}"

# ──────────────────────────────────────────────────────────────────────────────
# 5b. KAP / YAHOO HOT-DATA ENTEGRASYON KÖPRÜSÜ (Sıcak Veri Push)
# ──────────────────────────────────────────────────────────────────────────────
def check_and_push_hot_data(ticker: str) -> dict:
    """
    Şirketin son 5 dakikaya ait kurumsal bildirimlerini (KAP + Yahoo Earnings)
    kontrol eder ve arayüzde bildirim gösterilmesi için döndürür.
    
    Look-ahead bias riski YOK — bu fonksiyon yalnızca gerçek zamanlı UI
    bildirimi için kullanılır, backtest simülasyonuna dahil edilmez.
    
    Parameters
    ----------
    ticker : str
        Hisse sembolü (ör. 'THYAO.IS' veya 'AAPL')
    
    Returns
    -------
    dict
        {
            'has_alert': bool,
            'alerts': [{'source': str, 'title': str, 'timestamp': str}],
            'rag_updated': bool,
            'message': str
        }
    """
    import datetime
    import yfinance as yf
    import requests
    import xml.etree.ElementTree as ET

    now = datetime.datetime.now(datetime.timezone.utc)
    five_min_ago = now - datetime.timedelta(minutes=5)
    
    alerts = []
    hot_texts = []  # RAG'a push edilecek metinler
    
    base_ticker = ticker.replace('.IS', '')
    
    # ── 1. KAP Bildirimi Kontrolü (Google News RSS) ──────────────────────────
    try:
        kap_url = f"https://news.google.com/rss/search?q={base_ticker}+site:kap.org.tr&hl=tr&gl=TR&ceid=TR:tr"
        r = requests.get(kap_url, timeout=5)
        root = ET.fromstring(r.content)
        
        for item in root.findall('.//item')[:5]:
            title = item.find('title').text if item.find('title') is not None else ""
            pub_date_str = item.find('pubDate').text if item.find('pubDate') is not None else ""
            link = item.find('link').text if item.find('link') is not None else ""
            
            # RSS pubDate formatı: "Mon, 19 May 2026 20:10:00 GMT"
            try:
                from email.utils import parsedate_to_datetime
                pub_dt = parsedate_to_datetime(pub_date_str)
                if pub_dt >= five_min_ago:
                    alerts.append({
                        'source': 'KAP',
                        'title': title,
                        'timestamp': pub_dt.strftime('%H:%M:%S'),
                        'link': link
                    })
                    hot_texts.append(f"[KAP BİLDİRİMİ - {pub_dt.strftime('%d.%m.%Y %H:%M')}]\n{title}\nKaynak: {link}")
            except Exception:
                pass
    except Exception:
        pass
    
    # ── 2. Yahoo Finance Earnings Kontrolü ────────────────────────────────────
    try:
        t = yf.Ticker(ticker)
        
        # Earnings tarihlerini kontrol et
        cal = t.calendar
        if cal is not None and not (isinstance(cal, pd.DataFrame) and cal.empty):
            # Bugünün tarihinde earnings var mı?
            today = datetime.date.today()
            earnings_date = None
            
            if isinstance(cal, dict):
                ed = cal.get('Earnings Date', [])
                if ed and len(ed) > 0:
                    if isinstance(ed[0], datetime.datetime):
                        earnings_date = ed[0].date()
                    elif isinstance(ed[0], datetime.date):
                        earnings_date = ed[0]
                    else:
                        earnings_date = pd.Timestamp(ed[0]).date()
            elif isinstance(cal, pd.DataFrame):
                if 'Earnings Date' in cal.index:
                    earnings_date = cal.loc['Earnings Date'].iloc[0] if not cal.loc['Earnings Date'].empty else None
            
            if earnings_date is not None:
                ed_date = earnings_date.date() if hasattr(earnings_date, 'date') else earnings_date
                if ed_date == today:
                    alerts.append({
                        'source': 'Yahoo Finance Earnings',
                        'title': f"{ticker} bugün bilanço açıklıyor!",
                        'timestamp': datetime.datetime.now().strftime('%H:%M:%S'),
                        'link': f"https://finance.yahoo.com/quote/{ticker}"
                    })
                    hot_texts.append(
                        f"[EARNINGS ANNOUNCEMENT - {today.strftime('%d.%m.%Y')}]\n"
                        f"{ticker} bilanço açıklama günü.\n"
                        f"Kaynak: Yahoo Finance"
                    )
        
        # Son haberleri de kontrol et (earnings_surprise gibi)
        try:
            from stock_analyzer import yahoo_news_items
            news = yahoo_news_items(ticker, limit=3)
            if news:
                for n in news:
                    n_title = n['title']
                    n_ts = n['published_ts']
                    if n_ts > 0:
                        n_dt = datetime.datetime.fromtimestamp(n_ts, tz=datetime.timezone.utc)
                        # Earnings / Bilanço ile ilgili mi?
                        earnings_keywords = ['earning', 'bilanço', 'revenue', 'profit', 'gelir', 'kâr', 'zarar']
                        if any(kw in n_title.lower() for kw in earnings_keywords) and n_dt >= five_min_ago:
                            alerts.append({
                                'source': 'Yahoo Finance',
                                'title': n_title,
                                'timestamp': n_dt.strftime('%H:%M:%S'),
                                'link': n.get('link', '')
                            })
                            hot_texts.append(f"[BREAKING - {n_dt.strftime('%d.%m.%Y %H:%M')}]\n{n_title}")
        except Exception:
            pass
    except Exception:
        pass
    
    rag_updated = False  # RAG özelliği kaldırıldı (2026-12-08)

    # ── 4. Sonuç döndür ──────────────────────────────────────────────────────
    has_alert = len(alerts) > 0
    if has_alert:
        alert_sources = ', '.join(set(a['source'] for a in alerts))
        message = f"[{ticker}] son 5 dakika içinde kurumsal bildirim/haber yayınladı! ({alert_sources})"
    else:
        message = ""
    
    return {
        'has_alert': has_alert,
        'alerts': alerts,
        'rag_updated': rag_updated,
        'message': message
    }

def run_financial_mcp_query(tool_name: str, tool_args: dict):
    """
    Financial Datasets MCP sunucusu uzerinden gercek zamanli finansal veri ceker.
    Thread-safe: Streamlit event loop'unu kilitlemez.
    
    Tools: get_stock_price, get_financial_metrics, get_insider_trades, 
           get_analyst_estimates, get_earnings, etc.
    """
    try:
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        from financial_mcp import call_financial_tool

        def _run_in_thread():
            """Yeni bir event loop açarak async çağrıyı izole eder."""
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(call_financial_tool(tool_name, tool_args))
            finally:
                loop.close()

        # Ana thread'den bağımsız bir thread'de çalıştır
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_run_in_thread)
            result = future.result(timeout=30)  # 30s timeout
        return result
    except Exception as e:
        return {"error": f"MCP hatasi: {e}"}

def get_real_time_summary(ticker: str):
    """
    Hisse hakkinda cok boyutlu gercek zamanli ozet raporu uretir.
    (Price + Metrics + Analyst Estimates)
    """
    try:
        price = run_financial_mcp_query("get_stock_price", {"ticker": ticker})
        metrics = run_financial_mcp_query("get_financial_metrics_snapshot", {"ticker": ticker})
        estimates = run_financial_mcp_query("get_analyst_estimates", {"ticker": ticker})
        
        return {
            "price": price.get("result") if "result" in price else "Veri yok",
            "metrics": metrics.get("result") if "result" in metrics else "Veri yok",
            "estimates": estimates.get("result") if "result" in estimates else "Veri yok"
        }
    except Exception as e:
        return {"error": str(e)}


# ──────────────────────────────────────────────────────────────────────────────
# 11. YENİ AÇIK KAYNAK FİNAİ ARAÇLARININ ENTEGRASYON FONKSİYONLARI
# ──────────────────────────────────────────────────────────────────────────────
_FUNDAMENTAL_KEYS = ('profitMargins', 'returnOnEquity', 'trailingPE', 'priceToBook',
                     'debtToEquity', 'currentRatio', 'returnOnAssets')


def _no_fundamentals(info: dict):
    """Temel analiz verisi yoksa (kripto, ETF, eksik sağlayıcı) kullanıcı mesajı döndürür, varsa None."""
    if not info or sum(info.get(k) is not None for k in _FUNDAMENTAL_KEYS) < 2:
        return {"no_data": "Bu sembol için bilanço/temel analiz verisi bulunamadı "
                           "(kripto para, ETF veya veri sağlayıcıda eksik kayıt). "
                           "Sahte varsayılan değerlerle analiz yapılmadı."}
    return None


def run_legendary_investors_analysis(ticker: str, info: dict, tech_summary: dict = None) -> dict:
    """
    ai-hedge-fund (Buffett, Graham, Lynch, Druckenmiller, Munger) yatırımcı kurulu analizini çalıştırır.
    """
    nd = _no_fundamentals(info)
    if nd:
        return nd
    try:
        from advanced_finai_engine import LegendaryInvestorsEngine
        return LegendaryInvestorsEngine.analyze_stock(ticker, info, tech_summary)
    except Exception as e:
        return {"error": f"Efsanevi Yatırımcılar analizi çalıştırılamadı: {e}"}


def run_bull_bear_debate_analysis(ticker: str, df: pd.DataFrame, info: dict) -> dict:
    """
    TradingAgents Boğa vs Ayı münazara motorunu çalıştırır ve hakem sentezi üretir.
    """
    try:
        from advanced_finai_engine import BullBearDebateEngine
        return BullBearDebateEngine.generate_debate(ticker, df, info)
    except Exception as e:
        return {"error": f"Boğa vs Ayı münazarası çalıştırılamadı: {e}"}


def run_finrobot_corporate_analysis(info: dict) -> dict:
    """
    FinRobot 3 Aşamalı DuPont analizi ve finansal sağlık/sağlamlık skorlamasını çalıştırır.
    """
    nd = _no_fundamentals(info)
    if nd:
        return nd
    try:
        from advanced_finai_engine import FinRobotCorporateEngine
        return FinRobotCorporateEngine.calculate_dupont_and_health(info)
    except Exception as e:
        return {"error": f"FinRobot analizi çalıştırılamadı: {e}"}


def run_freqtrade_smart_stops(current_price: float, atr: float, volatility: float = 0.02) -> dict:
    """
    Freqtrade akıllı trailing stop-loss, kademeli alım (DCA) ve dinamik ROI tablosunu üretir.
    """
    try:
        from advanced_finai_engine import FreqtradeRiskEngine
        return FreqtradeRiskEngine.calculate_smart_stops(current_price, atr, volatility)
    except Exception as e:
        return {"error": f"Freqtrade risk analizi çalıştırılamadı: {e}"}


def run_berkshire_moat_analysis(info: dict) -> dict:
    """
    ai-berkshire 10 maddelik Warren Buffett Moat & Güvenlik Marjı kontrol listesini çalıştırır.
    """
    nd = _no_fundamentals(info)
    if nd:
        return nd
    try:
        from advanced_finai_engine import BerkshireMoatEngine
        return BerkshireMoatEngine.evaluate_checklist(info)
    except Exception as e:
        return {"error": f"Berkshire Moat analizi çalıştırılamadı: {e}"}


def run_finrl_regime_detection(df: pd.DataFrame) -> dict:
    """
    FinRL pekiştirmeli öğrenme esinli piyasa rejimi (Risk-On / Risk-Off) ve varlık tahsis önerisini üretir.
    """
    try:
        from advanced_finai_engine import FinRLPortfolioEngine
        return FinRLPortfolioEngine.detect_market_regime(df)
    except Exception as e:
        return {"error": f"FinRL rejim analizi çalıştırılamadı: {e}"}

