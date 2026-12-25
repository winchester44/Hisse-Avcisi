import sys
import os
import warnings
import json

# Transformers ve diğer kütüphanelerin terminali kirleten 'Accessing __path__' uyarılarını gizle
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_READ_TIMEOUT", "120")  # Zaman asimi suresini 120 saniyeye cikar
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message="Accessing `__path__` from")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Dashboard ve Polymarket dizinlerini Python Path'e ekle
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dashboard_path = os.path.join(BASE_DIR, 'trade', 'Dashboard123-main', 'Dashboard123-main')
pm_path = os.path.join(BASE_DIR, 'trade', 'polymarket-paper-trader-main', 'polymarket-paper-trader-main')
mcp_path = os.path.join(BASE_DIR, 'tradingview-mcp-main', 'src')

for p in [dashboard_path, pm_path, mcp_path]:
    if p not in sys.path:
        sys.path.append(p)

from dotenv import load_dotenv
load_dotenv(os.path.join(BASE_DIR, ".env"))

finbert_offline = os.getenv("FINBERT_OFFLINE_ONLY", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", finbert_offline)
os.environ.setdefault("HF_HUB_OFFLINE", finbert_offline)

import html as _html
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from stock_analyzer import (
    detect_market_type,
    currency_label,
    fetch_data,
    calculate_technical_indicators,
    get_finbert_sentiment,
    train_ml_model,
    cash_returns,
    get_risk_management,
    screen_us_stocks,
    screen_bist_stocks,
    screen_tefas_funds,
    add_relative_strength,
    get_stock_info,
    performance_metrics,
    usdtry_change,
)
from backtest_engine import run_vectorized_backtest
from olcumler import KRONOS, ML, QUANT, olcum_notu
from stratejiler import TCMB_FAIZ
from advanced_finai_engine import summarize_signals
from ai_integrations import (
    run_kronos_prediction,
    run_kronos_backtest,
    run_trading_agents,
    check_and_push_hot_data,
    run_legendary_investors_analysis,
    run_bull_bear_debate_analysis,
    run_finrobot_corporate_analysis,
    run_freqtrade_smart_stops,
    run_berkshire_moat_analysis,
    run_finrl_regime_detection,
    _no_fundamentals,
)

st.set_page_config(page_title="Hisse Avcısı", layout="wide", initial_sidebar_state="expanded")

# ── Görsel sistem ────────────────────────────────────────────────────────────
# Tek palet: grafikle aynı zemin (#0E1117), TradingView yükseliş/düşüş renkleri,
# tek vurgu rengi (amber). Uyarı kutuları sakin, sol kenar çizgili notlara dönüşür.
st.markdown("""
<style>
:root {
  --bg:#0E1117; --panel:#161A22; --line:#262B36; --text:#D1D4DC; --muted:#8B93A1;
  --up:#26A69A; --down:#EF5350; --accent:#D9A441; --note:#6F8BAF;
}
[data-testid="stMainBlockContainer"] { padding-top:3.4rem; max-width:1480px; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size:.8rem !important; color:var(--muted); font-weight:600 !important;
  text-transform:none; margin-top:.6rem; }
h1, h2, h3, h4 { font-weight:600 !important; letter-spacing:-0.01em; }
h2 { font-size:1.35rem !important; } h3 { font-size:1.12rem !important; } h4 { font-size:1rem !important; }

/* Sayılar hizalı dursun */
[data-testid="stMetricValue"], [data-testid="stMetricDelta"], table, .num { font-variant-numeric:tabular-nums; }
[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px 14px; }
[data-testid="stMetricLabel"] { color:var(--muted); }
[data-testid="stMetricValue"] { font-size:1.4rem; font-weight:600; }

/* Uyarı kutuları: renkli dolgu yerine nötr kart + sol çizgi */
[data-testid="stAlertContainer"] { background:var(--panel) !important; border:1px solid var(--line);
  border-left:3px solid var(--note); border-radius:4px; color:var(--text) !important; }
[data-testid="stAlertContainer"] * { color:var(--text); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"])   { border-left-color:var(--down); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { border-left-color:var(--up); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { border-left-color:var(--accent); }

/* Üst başlık */
.app-head { display:flex; align-items:baseline; gap:14px; flex-wrap:wrap;
  border-bottom:1px solid var(--line); padding-bottom:10px; margin-bottom:18px; }
.app-head .name { font-size:1.25rem; font-weight:600; color:var(--text); }
.app-head .sub  { font-size:.85rem; color:var(--muted); }

/* Ortak kartlar */
.card, .quant-card, .bt-card { background:var(--panel); border:1px solid var(--line);
  border-radius:6px; padding:14px 18px; margin-bottom:10px; }
.label, .quant-label, .bt-label { font-size:.78rem; color:var(--muted); margin-bottom:4px; }
.quant-value { font-size:1.1rem; font-weight:600; color:var(--text); font-variant-numeric:tabular-nums; }
.bt-val-pos, .bt-val-neg, .bt-val-neu { font-size:1.45rem; font-weight:600; font-variant-numeric:tabular-nums; }
.bt-val-pos { color:var(--up); } .bt-val-neg { color:var(--down); } .bt-val-neu { color:var(--text); }
.bt-sub { font-size:.78rem; color:var(--muted); margin-top:2px; }
.vote-bull { color:var(--up); font-weight:600; } .vote-bear { color:var(--down); font-weight:600; }
.vote-neut { color:var(--muted); }
.bt-badge-buy, .bt-badge-sell, .bt-badge-hold { display:inline-block; border-radius:3px; padding:0 7px;
  font-size:.74rem; font-weight:600; border:1px solid currentColor; }
.bt-badge-buy { color:var(--up); } .bt-badge-sell { color:var(--down); } .bt-badge-hold { color:var(--muted); }

/* Sinyal başlığı (Quant-AI) */
.quant-badge { display:flex; align-items:baseline; gap:12px; background:var(--panel);
  border:1px solid var(--line); border-left:4px solid var(--muted); border-radius:6px;
  padding:14px 20px; margin-bottom:8px; font-size:1.6rem; font-weight:600; color:var(--text); }
.quant-buy { border-left-color:var(--up); } .quant-sell { border-left-color:var(--down); }
.quant-hold { border-left-color:var(--muted); }

/* Sonuç özeti (Backtest / Quantstats) */
.hero { background:var(--panel); border:1px solid var(--line); border-left:4px solid var(--muted);
  border-radius:6px; padding:14px 20px; margin-bottom:14px; }
.hero .label { margin:0; }
.hero .big { font-size:1.9rem; font-weight:600; margin:4px 0; font-variant-numeric:tabular-nums; }
.hero .meta { font-size:.86rem; color:var(--muted); }
.hero .meta b { color:var(--text); font-weight:600; }
</style>
""", unsafe_allow_html=True)


def esc(value) -> str:
    """unsafe_allow_html bloklarına giren dış/kullanıcı metnini HTML'den kaçırır."""
    return _html.escape(str(value), quote=True)


def safe_fetch(ticker: str, period: str):
    """fetch_data'yı çağırır; sembol bulunamazsa kullanıcıya anlaşılır mesaj gösterip sayfayı durdurur."""
    try:
        df, resolved = fetch_data(ticker, period=period)
    except ValueError:
        df, resolved = None, ticker
    except Exception as exc:
        st.error(f"Veri sağlayıcıya ulaşılamadı ({exc}). İnternet bağlantınızı kontrol edip tekrar deneyin.")
        st.stop()
    if df is None or df.empty:
        st.error(f"'{ticker}' için veri bulunamadı. Sembolü kontrol edin "
                 "(ör. AAPL, BTC-USD, THYAO veya THYAO.IS).")
        st.stop()
    if df.attrs.get("bozuk_mum"):
        st.warning(f"{resolved}: Yahoo verisinde {df.attrs['bozuk_mum']} bozuk mum bulundu ve düzeltildi "
                   "(sıfır/eksi fiyat ya da tek mumluk sıçrama).")
    return df, resolved


@st.cache_data(ttl=300, show_spinner=False)
def cached_hot_data(ticker: str) -> dict:
    """Son 5 dakikalık KAP/Yahoo bildirim kontrolü. Her tıklamada ~2 sn ağ isteği
    yapmaması için 5 dk önbelleklidir."""
    try:
        return check_and_push_hot_data(ticker)
    except Exception:
        return {"has_alert": False, "message": ""}


@st.cache_data(ttl=900, show_spinner=False)
def cached_market_regime(ticker: str) -> dict:
    """tradingview-mcp piyasa rejimi (ADX) — 15 dk önbellekli."""
    from tradingview_mcp.core.services.backtest_service import detect_market_regime
    return detect_market_regime(ticker)


_TR_AY = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]


def _tr_date_axis(fig):
    """Tarih eksenli Plotly grafiklerinde ay adlarını Türkçe yazar (Plotly varsayılanı İngilizce)."""
    import datetime as _dt
    xs = []
    for tr in fig.data:
        x = getattr(tr, "x", None)
        if x is None or len(x) == 0:
            continue
        first = x[0]
        if not isinstance(first, (_dt.date, np.datetime64)):
            return  # tarih ekseni değil; dokunma
        xs.append(pd.to_datetime(pd.Series(list(x)), errors="coerce"))
    if not xs:
        return
    allx = pd.concat(xs).dropna()
    if allx.empty:
        return
    lo, hi = allx.min(), allx.max()
    days = (hi - lo).days
    if days < 45:
        step = max(1, days // 7)
        ticks = pd.date_range(lo.normalize(), hi, freq=f"{step}D")
        text = [f"{t.day} {_TR_AY[t.month - 1]}" for t in ticks]
    else:
        months = days / 30.4
        step = next(s for s in (1, 2, 3, 6, 12, 24, 60) if months / s <= 8)
        ticks = pd.date_range(lo.to_period("M").to_timestamp(), hi, freq=f"{step}MS")
        ticks = ticks[ticks >= lo]
        text = [f"{_TR_AY[t.month - 1]} {t.year}" for t in ticks]
    fig.update_xaxes(tickvals=list(ticks), ticktext=text, hoverformat="%d.%m.%Y")


def show_fig(fig, **kwargs):
    """st.plotly_chart sarmalayıcısı: tam genişlik + Türkçe tarih ekseni."""
    try:
        _tr_date_axis(fig)
    except Exception:
        pass  # eksen etiketi süsü; hata grafiği engellememeli
    kwargs.setdefault("width", "stretch")
    st.plotly_chart(fig, **kwargs)


def fmt_pct(value, digits: int = 2) -> str:
    """0.123 → '%12.30'; değer yoksa 'Veri yok'."""
    try:
        return f"%{float(value) * 100:.{digits}f}" if value is not None else "Veri yok"
    except (TypeError, ValueError):
        return "Veri yok"


def fmt_num(value, fmt: str = "{:.2f}", missing: str = "Veri yok") -> str:
    """Sayıyı biçimlendirir; None/geçersiz ise 'Veri yok'."""
    try:
        return fmt.format(float(value)) if value is not None else missing
    except (TypeError, ValueError):
        return missing


def show_scan_verdict(champ):
    """Tarama kartında modelin bu hissedeki geçmiş sınama sonucu."""
    if champ["Accuracy"] is None:
        st.warning("Model bu hissede sınanamadı; skoru sinyal saymayın.")
    elif champ["Reliable"]:
        st.info(f"Model bu hissede naif tahmini geçti (%{champ['Accuracy']:.1f} / %{champ['Baseline']:.1f}). "
                "Çok sayıda hisse tarandığı için bu şansla da olabilir.")
    else:
        st.warning(f"Sinyal değildir: model bu hissede naif tahmini geçemedi "
                   f"(%{champ['Accuracy']:.1f} / %{champ['Baseline']:.1f}).")


def show_monthly_table(rets):
    """Ay ay bileşik getiri tablosu (Türkçe ay adları, boş aylar tire)."""
    monthly = rets.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100
    pivot = pd.DataFrame({"Yıl": monthly.index.year, "Ay": monthly.index.month, "g": monthly.values}) \
        .pivot(index="Yıl", columns="Ay", values="g").reindex(columns=range(1, 13))
    pivot.columns = _TR_AY
    pivot.index = pivot.index.astype(str)

    def color(v):
        if pd.isna(v):
            return "color:#8B93A1"
        rgb = "38,166,154" if v >= 0 else "239,83,80"
        return f"background-color:rgba({rgb},{min(abs(v) / 20, 1) * 0.6 + 0.1:.2f});color:#FFFFFF"

    text = pivot.map(lambda v: "-" if pd.isna(v) else f"{v:+.1f}%")
    st.dataframe(text.style.apply(lambda _: pivot.map(color), axis=None), width="stretch")


def fmt_pf(value) -> str:
    """Kâr/zarar oranı; hiç kayıp yoksa 'inf' yerine açıklama."""
    return "Kayıp yok" if value == float("inf") else f"{value}"


st.markdown("<div class='app-head'><span class='name'>Hisse Avcısı</span><span class='sub'>BIST · ABD · Kripto — teknik analiz, makine öğrenmesi ve backtest. Yatırım tavsiyesi değildir.</span></div>", unsafe_allow_html=True)

# Sidebar
mode = st.sidebar.radio("Modül", [
    "Bireysel Hisse Analizi",
    "Quant-AI Sinyal Motoru",
    "Backtest Simülatörü",
    "Hisse Tarama",
    "Portföy Optimizasyonu (Markowitz)",
    "Makro Ekonomi",
    "Al-Sat Simülasyonu (Bot)",
    "Performans Raporu (Quantstats)",
])

if mode == "Bireysel Hisse Analizi":
    st.sidebar.header("Analiz Parametreleri")
    ticker_input = st.sidebar.text_input("Hisse Sembolü (Örn: AAPL, BTC-USD, THYAO)", "AAPL").upper()
    analyze_button = st.sidebar.button("Analizi Başlat", type="primary")

    if analyze_button:
        st.session_state['run_analysis'] = True
        st.session_state['active_ticker'] = ticker_input

    if st.session_state.get('run_analysis', False):
        active_ticker = st.session_state.get('active_ticker', ticker_input)
        try:
            with st.spinner(f"{active_ticker} için geçmiş veriler yükleniyor…"):
                df, final_ticker = safe_fetch(active_ticker, "2y")
                df = calculate_technical_indicators(df)
                df = add_relative_strength(df, final_ticker)   # RS vs benchmark

            _market_type  = detect_market_type(final_ticker)
            current_price = df['Close'].iloc[-1]
            
            # Sıcak Veri (Hot-Data) Kontrolü ve Bildirimi
            try:
                hot_res = cached_hot_data(final_ticker)
                if hot_res.get('has_alert', False):
                    st.toast(hot_res.get('message', ''))
                    st.sidebar.warning(hot_res.get('message', ''))
            except Exception:
                pass
            
            # Genel özet: göstergeler hesaplandıktan sonra doldurulur
            summary_box = st.empty()

            # Tabs oluştur
            tab1, tab2, tab3, tab4, tab6, tab8, tab9 = st.tabs([
                "Grafik ve Tahmin", 
                "Haber Duygusu", 
                "Fiyat ve Temel Veri",
                "Backtest ve Risk",
                "Formasyon ve Fibonacci",
                "Yatırımcı Görüşleri",
                "Şirket Karnesi"
            ])

            # ── Aktif sekme takibi (lazy-load guard) ──────────────────────
            # Her sekme ilk açılışta otomatik yüklenir, ancak ağır
            # hesaplamalar session_state kilitleriyle korunur.
            if 'tab_loaded' not in st.session_state:
                st.session_state['tab_loaded'] = set()
            
            with tab1:
                # --- GRAFİK BÖLÜMÜ ---
                st.subheader(f"{final_ticker} — Fiyat Grafiği")
                try:
                    from components.lightweight_chart import render_lightweight_chart
                    render_lightweight_chart(df, ticker_symbol=final_ticker, height=550)
                except Exception as e:
                    st.error(f"Grafik yüklenemedi: {e}")
                
                st.divider()
                col1, col2 = st.columns(2)
                
                # --- MAKİNE ÖĞRENMESİ BÖLÜMÜ ---
                with col1:
                    st.subheader("Tahmin Modeli")

                    # Piyasa tipine göre parametreler
                    from stock_analyzer import _MARKET_DEFAULTS
                    _cfg      = _MARKET_DEFAULTS.get(_market_type, _MARKET_DEFAULTS['us'])
                    _horizon  = _cfg['horizon']
                    _thresh   = _cfg['threshold']
                    _mkt_lbl  = {'us': 'ABD', 'bist': 'BIST', 'crypto': 'Kripto'}.get(_market_type, '')

                    ml_model_trained = False
                    ml = None

                    with st.spinner(f"Walk-forward model eğitiliyor ({_mkt_lbl} modu)…"):
                        # 2 yıllık grafik verisi yalnızca ~100 test günü bırakır; doğruluk ve
                        # kalibrasyon için model 5 yıllık veriyle eğitilir. Alınamazsa 2 yıla düşülür.
                        try:
                            ml_df, _ = fetch_data(final_ticker, period="5y")
                            ml_df = add_relative_strength(calculate_technical_indicators(ml_df), final_ticker)
                            if len(ml_df) < len(df):
                                ml_df = df
                        except Exception:
                            ml_df = df
                        try:
                            ml = train_ml_model(ml_df, horizon=_horizon, threshold=_thresh,
                                                market_type=_market_type, return_details=True)
                            ml_model_trained = True
                        except ValueError as ve:
                            ml_error_msg = str(ve)
                        except Exception as e:
                            ml_error_msg = f"Model eğitim hatası: {e}"

                    _goal = f"{_horizon} gün içinde %{_thresh*100:.0f}+ yükseliş"
                    if ml_model_trained:
                        # --- 1) Model naif tahmini geçiyor mu? (Walk-Forward OOS) ---
                        acc, base = ml['accuracy'], ml['baseline_accuracy']
                        edge = acc - base
                        a1, a2 = st.columns(2)
                        a1.metric("Model Doğruluğu (OOS)", f"%{acc:.1f}",
                                  f"{edge:+.1f} puan naif tahmine göre")
                        a2.metric("Naif Tahmin Doğruluğu", f"%{base:.1f}", delta_color="off")
                        if edge >= 3:
                            st.success(f"Model, hiçbir şey bilmeyen naif tahmini {edge:.1f} puan geçiyor. "
                                       "Zayıf bir sinyal olabilir; kazanç garantisi değildir.")
                        elif edge > 0:
                            st.warning(f"Model naif tahmini yalnızca {edge:.1f} puan geçiyor. "
                                       "Bu fark şanstan ayırt edilemez.")
                        else:
                            st.error("Model, hiçbir şey bilmeyen naif tahminden daha iyi değil. "
                                     "Bu hisse için yön tahminine güvenmeyin.")
                        _prec = ml['precision_up']
                        _prec_txt = (f"Model test döneminde {ml['n_up_calls']} gün 'yükselir' dedi; isabet oranı "
                                     f"%{_prec:.1f} (test dönemindeki tüm günlerde hedef tutma oranı "
                                     f"%{ml['oos_base_rate']:.1f})."
                                     if ml['n_up_calls'] else "Test döneminde model hiç 'yükselir' demedi.")
                        st.caption(
                            f"Hedef: **{_goal}** ({_mkt_lbl} modu). Geçmişte hedefin tuttuğu günlerin oranı: "
                            f"%{ml['base_rate']:.1f}. Naif tahmin her gün eğitim dönemindeki çoğunluğu "
                            f"(çoğunlukla 'yükselmez') söyler; doğruluk %50 ile değil bununla karşılaştırılmalıdır. "
                            f"{_prec_txt} {ml['n_oos']} günlük walk-forward testi."
                        )
                        st.caption(olcum_notu(ML, _market_type))
                    else:
                        st.info(
                            f"**Model Eğitimi İçin Yetersiz Geçmiş (Yeni Halka Arz)**\n\n"
                            f"Bu hisse senedi borsada henüz yeterince işlem görmemiştir (Mevcut: **{len(df)} gün**). "
                            f"Makine Öğrenmesi (Random Forest / LightGBM) modelinin sağlıklı eğitilebilmesi için en az **60 işlem günü** geçmiş veri gereklidir.\n\n"
                            f"*Aşağıdaki **Kronos Deep Learning** modelini veya sağ paneldeki **Teknik Göstergeler / Grafikler** bölümünü inceleyebilirsiniz.*"
                        )

                    st.markdown("---")

                    # --- KRONOS FOUNDATION MODEL INTEGRATION ---
                    st.caption(olcum_notu(KRONOS, _market_type))
                    if st.button("Kronos Deep Learning (Foundation Model) ile Tahmin Et", key="btn_kronos"):
                        with st.spinner("Kronos yükleniyor, önce bu hissenin geçmişinde sınanıyor… "
                                        "(ilk seferde model indirilir, birkaç dakika sürebilir)"):
                            k_res = run_kronos_prediction(df, horizon=_horizon)
                            if "error" not in k_res:
                                k_res["test"] = run_kronos_backtest(df, horizon=_horizon)
                                k_res["asof"] = df.index[-1]
                                st.session_state[f'kronos_{final_ticker}'] = k_res
                            else:
                                st.error(k_res["error"])

                    kronos = st.session_state.get(f'kronos_{final_ticker}')
                    if kronos and kronos["asof"] != df.index[-1]:
                        kronos = None  # yeni gün geldi, eski tahmin geçersiz
                    if kronos:
                        _kt = kronos["test"]
                        _k_txt = f"{_horizon} gün için tahmin: {kronos['pct']*100:+.1f}%"
                        if "n" not in _kt:
                            st.warning("**Kronos bu hissede sınanamadı, tahminine güvenmeyin.** "
                                       + _kt.get("no_data", _kt.get("error", "")))
                            st.caption(_k_txt)
                        else:
                            _kd = _kt["hit_pct"] - _kt["baseline_pct"]
                            k1, k2 = st.columns(2)
                            k1.metric("Kronos Yön İsabeti", f"%{_kt['hit_pct']:.1f}", f"{_kd:+.1f} puan")
                            k2.metric("Naif Tahmin İsabeti", f"%{_kt['baseline_pct']:.1f}")
                            if _kt["reliable"]:
                                st.success(f"**Kronos** — {_k_txt}. Geçmiş sınamada naif tahmini geçti; "
                                           "zayıf bir sinyal olabilir, kazanç garantisi değildir.")
                            else:
                                st.error("**Kronos bu hissede naif tahminden güvenilir biçimde iyi değil.** "
                                         "Tahminine göre karar vermeyin.")
                            st.caption(
                                ("" if _kt["reliable"] else f"{_k_txt}. ")
                                + f"Sınama: {_kt['start']:%d.%m.%Y} sonrasında {_kt['n']} ayrı {_horizon} günlük dönem. "
                                f"Naif tahmin her seferinde aynı yönü söyler. Ortalama hata: Kronos "
                                f"{_kt['mae_pct']:.1f} puan, ölçeklenmemiş model çıktısı {_kt['raw_mae_pct']:.1f} puan, "
                                f"'fiyat değişmez' varsayımı {_kt['naive_mae_pct']:.1f} puan."
                            )

                    st.markdown("---")

                    # --- 2) Hedef Yön Tahmini (kalibre olasılık) ---
                    if ml_model_trained:
                        up_prob, _base_rate = ml['up_prob'], ml['base_rate']
                        if not ml['calibrated']:
                            st.warning(f"**{_goal}** — Ham model skoru: {up_prob:.1f}")
                            st.markdown("Test dönemi kalibrasyon için çok kısa. Bu skor bir sıralama ölçüsüdür, "
                                        "olasılık gibi okunmamalıdır.")
                        else:
                            _diff = up_prob - _base_rate
                            _msg = (f"**{_goal}** — Olasılık: %{up_prob:.1f} "
                                    f"(bu hissede ortalama %{_base_rate:.1f})")
                            if _diff >= 10:
                                st.success(_msg)
                            elif _diff <= -10:
                                st.error(_msg)
                            else:
                                st.warning(_msg)
                            st.markdown(
                                f"Geçmiş testlerde model bugünkü skoru verdiğinde, hissenin {_horizon} gün içinde "
                                f"%{_thresh*100:.0f}+ yükselme oranı yaklaşık %{up_prob:.0f} oldu. "
                                + ("Ortalamanın belirgin üstünde." if _diff >= 10 else
                                   "Ortalamanın belirgin altında." if _diff <= -10 else
                                   "Ortalamadan belirgin bir farkı yok.")
                            )
                        st.caption(
                            f"Model; ADX, Stochastic, Gap, Volume Spike, RSI, MACD, SMA, Bollinger "
                            f"ve benchmark'a göre göreli güç (RS) özelliklerini kullanır. Olasılık, "
                            f"walk-forward test tahminleriyle kalibre edilir (isotonic regresyon)."
                        )
                        
                # --- İNDİKATÖR ÖZETLERİ ---
                with col2:
                    st.subheader("Teknik Gösterge Özeti")
                    st.caption("Son işlem gününün kapanış değerleri baz alınmıştır.")
                    
                    rsi_val = df['RSI'].iloc[-1]
                    macd_val = df['MACD'].iloc[-1]
                    macd_signal = df['MACD_Signal'].iloc[-1]
                    macd_hist = macd_val - macd_signal
                    sma20 = df['SMA_20'].iloc[-1]
                    sma50 = df['SMA_50'].iloc[-1]
                    
                    col_i1, col_i2 = st.columns(2)
                    col_i1.metric("Son Fiyat", f"{current_price:.2f}")
                    col_i2.metric("RSI", f"{rsi_val:.1f}")
                    col_i1.metric("MACD", f"{macd_val:.4f}")
                    col_i2.metric("MACD Sinyal", f"{macd_signal:.4f}")
                    col_i1.metric("SMA 20", f"{sma20:.2f}")
                    col_i2.metric("Hacim (OBV)", f"{df['OBV'].iloc[-1]:,.0f}")
                    
                    st.markdown("---")
                    st.markdown("##### Gösterge Yorumları")
                    
                    # RSI detaylı yorum
                    if rsi_val > 80:
                        st.error(f"**RSI = {rsi_val:.1f}** → Aşırı alım! Hisse çok pahalılaşmış, düzeltme riski yüksek.")
                    elif rsi_val > 70:
                        st.warning(f"**RSI = {rsi_val:.1f}** → Aşırı alım bölgesine girdi. Dikkatli olun, geri çekilme gelebilir.")
                    elif rsi_val > 55:
                        st.info(f"**RSI = {rsi_val:.1f}** → Normal-pozitif bölge. Alıcılar biraz baskın.")
                    elif rsi_val > 45:
                        st.info(f"**RSI = {rsi_val:.1f}** → Nötr bölge. Ne alıcı ne satıcı baskın.")
                    elif rsi_val > 30:
                        st.info(f"**RSI = {rsi_val:.1f}** → Normal-negatif bölge. Satıcılar biraz baskın.")
                    elif rsi_val > 20:
                        st.success(f"**RSI = {rsi_val:.1f}** → Aşırı satım bölgesi! Hisse ucuzlamış, dönüş fırsatı olabilir.")
                    else:
                        st.success(f"**RSI = {rsi_val:.1f}** → Çok aşırı satım! Hisse çok ucuzlamış, güçlü toparlanma gelebilir.")
                    
                    # MACD detaylı yorum (değerlerle)
                    macd_hist_pct = abs(macd_hist / current_price * 100) if current_price > 0 else 0
                    if macd_hist > 0 and macd_hist_pct > 0.5:
                        st.success(f"**MACD ({macd_val:.4f}) > Sinyal ({macd_signal:.4f})** → Fark: +{macd_hist:.4f}  \n"
                                   f"**Güçlü yukarı momentum.** Alım baskısı belirgin.")
                    elif macd_hist > 0:
                        st.info(f"**MACD ({macd_val:.4f}) > Sinyal ({macd_signal:.4f})** → Fark: +{macd_hist:.4f}  \n"
                                f"**Hafif yukarı momentum.** Alım sinyali zayıf, teyit bekleyin.")
                    elif macd_hist < 0 and macd_hist_pct > 0.5:
                        st.error(f"**MACD ({macd_val:.4f}) < Sinyal ({macd_signal:.4f})** → Fark: {macd_hist:.4f}  \n"
                                 f"**Güçlü aşağı momentum.** Satış baskısı belirgin.")
                    else:
                        st.warning(f"**MACD ({macd_val:.4f}) < Sinyal ({macd_signal:.4f})** → Fark: {macd_hist:.4f}  \n"
                                   f"**Hafif aşağı momentum.** Satış sinyali zayıf, yön değişebilir.")
                    
                    # Fiyat vs SMA pozisyonu
                    if current_price > sma20 and current_price > sma50:
                        st.success(f"Fiyat ({current_price:.2f}) **hem SMA20 ({sma20:.2f}) hem SMA50 ({sma50:.2f}) üstünde** → Yükseliş trendi.")
                    elif current_price > sma20 and current_price < sma50:
                        st.warning(f"Fiyat ({current_price:.2f}) **SMA20 ({sma20:.2f}) üstünde ama SMA50 ({sma50:.2f}) altında** → Kısa vadeli toparlanma, uzun vadeli trend hâlâ aşağı.")
                    elif current_price < sma20 and current_price > sma50:
                        st.warning(f"Fiyat ({current_price:.2f}) **SMA20 ({sma20:.2f}) altında ama SMA50 ({sma50:.2f}) üstünde** → Kısa vadeli zayıflama, uzun vadeli trend hâlâ yukarı.")
                    else:
                        st.error(f"Fiyat ({current_price:.2f}) **hem SMA20 ({sma20:.2f}) hem SMA50 ({sma50:.2f}) altında** → Düşüş trendi.")

                    # ASO (Average Sentiment Oscillator) Göstergesi
                    if 'ASO_Bulls' in df.columns and 'ASO_Bears' in df.columns and 'ASO_Diff' in df.columns and 'ASO_Cross' in df.columns:
                        st.markdown("---")
                        st.markdown("##### ASO (Average Sentiment Oscillator)")
                        aso_bulls_val = df['ASO_Bulls'].iloc[-1]
                        aso_bears_val = df['ASO_Bears'].iloc[-1]
                        aso_diff_val  = df['ASO_Diff'].iloc[-1]
                        aso_cross_val = df['ASO_Cross'].iloc[-1]

                        col_aso1, col_aso2 = st.columns(2)
                        col_aso1.metric("ASO Boğa Gücü", f"{aso_bulls_val:.1f}")
                        col_aso2.metric("ASO Ayı Gücü", f"{aso_bears_val:.1f}")

                        if aso_cross_val == 1:
                            st.success(f"**BULLISH CROSS!** Boğa gücü ({aso_bulls_val:.1f}) ayı gücünü ({aso_bears_val:.1f}) yukarı kesti → ALIŞ sinyali.")
                        elif aso_cross_val == -1:
                            st.error(f"**BEARISH CROSS!** Ayı gücü ({aso_bears_val:.1f}) boğa gücünü ({aso_bulls_val:.1f}) yukarı kesti → SATIŞ sinyali.")
                        elif aso_diff_val > 5:
                            st.success(f"**Boğalar baskın** (Fark: +{aso_diff_val:.1f}). Alıcı sentimenti güçlü.")
                        elif aso_diff_val > 0:
                            st.info(f"**Hafif boğa baskısı** (Fark: +{aso_diff_val:.1f}). Alıcılar biraz önde.")
                        elif aso_diff_val > -5:
                            st.warning(f"**Hafif ayı baskısı** (Fark: {aso_diff_val:.1f}). Satıcılar biraz önde.")
                        else:
                            st.error(f"**Ayılar baskın** (Fark: {aso_diff_val:.1f}). Satıcı sentimenti güçlü.")

                        st.caption(
                            "ASO, mum-içi (intrabar) ve dönemsel (group) alıcı/satıcı baskısını birleştirerek "
                            "piyasa duyarlılığını ölçer. Bulls > Bears → boğa hakimiyeti, tersi → ayı hakimiyeti."
                        )

                # ── ASO Osilatör Grafiği (Fiyat grafiği altına) ──────────────
                if 'ASO_Bulls' in df.columns and 'ASO_Bears' in df.columns and 'ASO_Diff' in df.columns and 'ASO_Cross' in df.columns:
                    st.divider()
                    st.subheader("ASO Osilatör Grafiği")

                    aso_chart_df = df[['ASO_Bulls', 'ASO_Bears', 'ASO_Diff']].dropna().iloc[-120:]

                    fig_aso = go.Figure()
                    fig_aso.add_trace(go.Scatter(
                        x=aso_chart_df.index, y=aso_chart_df['ASO_Bulls'],
                        name='Boğa Gücü', line=dict(color='#26a69a', width=2)
                    ))
                    fig_aso.add_trace(go.Scatter(
                        x=aso_chart_df.index, y=aso_chart_df['ASO_Bears'],
                        name='Ayı Gücü', line=dict(color='#ef5350', width=2)
                    ))
                    fig_aso.add_trace(go.Bar(
                        x=aso_chart_df.index, y=aso_chart_df['ASO_Diff'],
                        name='Fark (Bulls-Bears)',
                        marker_color=['rgba(38,166,154,0.4)' if v >= 0 else 'rgba(239,83,80,0.4)' for v in aso_chart_df['ASO_Diff']],
                    ))
                    fig_aso.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.5)
                    fig_aso.update_layout(
                        height=300,
                        template='plotly_dark',
                        margin=dict(l=0, r=0, t=10, b=0),
                        yaxis_title='ASO Değeri',
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        barmode='overlay'
                    )
                    show_fig(fig_aso)
                    st.caption("Yeşil çizgi boğa gücü, kırmızı çizgi ayı gücü. Kesişim noktaları AL/SAT sinyallerini temsil eder.")

            # ── Genel özet kutusu ─────────────────────────────────────────
            stock_info = get_stock_info(final_ticker)
            _ma50 = float(df['Close'].rolling(50).mean().iloc[-1]) if len(df) >= 50 else float(current_price)
            leg_res = run_legendary_investors_analysis(final_ticker, stock_info, {
                "rsi": float(df['RSI'].iloc[-1]),
                "trend": "Yükseliş Trendi" if current_price > _ma50 else "Düşüş Trendi",
            })
            _conds = [(current_price, df['SMA_20'].iloc[-1]), (current_price, df['SMA_50'].iloc[-1]),
                      (df['MACD'].iloc[-1], df['MACD_Signal'].iloc[-1])]
            _conds = [(x, y) for x, y in _conds if pd.notna(x) and pd.notna(y)]
            _sum = summarize_signals(sum(x > y for x, y in _conds), len(_conds),
                                     leg_res.get("consensus"), ml, kronos)
            _c = {1: "var(--up)", -1: "var(--down)"}.get(_sum["direction"], "var(--accent)")
            _vote = {1: "vote-bull", -1: "vote-bear"}
            summary_box.markdown(
                f"<div class='hero' style='border-left-color:{_c}'>"
                f"<div class='label'>Genel özet</div><div class='quant-value'>{esc(_sum['headline'])}</div>"
                f"<div class='meta' style='margin:2px 0 8px'>{esc(_sum['detail'])}</div>"
                + "".join(f"<div class='meta'><b>{esc(r['name'])}:</b> "
                          f"<span class='{_vote.get(r['direction'], 'vote-neut')}'>{esc(r['text'])}</span></div>"
                          for r in _sum["rows"])
                + "</div>", unsafe_allow_html=True)

            with tab2:
                st.subheader(f"FinBERT Kurumsal Duygu Analizi (NLP)")
                st.markdown("Hugging Face **ProsusAI/finbert** dil modeli, şirketin son güncel İngilizce haber başlıklarını okuyarak, insanların haberleri nasıl yorumlayacağını matematiksel olarak çıkarır.")

                # ── Lazy-load guard: FinBERT yalnızca buton ile aktifleşir ──
                _finbert_key = f'finbert_{final_ticker}'
                if _finbert_key not in st.session_state:
                    if st.button("FinBERT Analizi Başlat", type="primary", key="btn_finbert_load"):
                        with st.spinner("Hugging Face modeline bağlanılıyor ve haberler yorumlanıyor…"):
                            try:
                                sentiment_score, news = get_finbert_sentiment(final_ticker)
                                st.session_state[_finbert_key] = {'score': sentiment_score, 'news': news}
                            except RuntimeError as _news_err:
                                st.error(f"{_news_err} Skor gösterilmiyor; biraz sonra yeniden deneyin.")
                    else:
                        st.info("FinBERT haber analizi ağır bir işlemdir. Başlatmak için yukarıdaki butona tıklayın.")

                if _finbert_key in st.session_state:
                    sentiment_score = st.session_state[_finbert_key]['score']
                    news = st.session_state[_finbert_key]['news']

                    if sentiment_score is not None:
                        status_text = ("Pozitif" if sentiment_score > 0.1 else
                                       "Negatif" if sentiment_score < -0.1 else "Nötr")
                        st.metric("Ortalama Haber Skoru (-1 ile +1 arası)", f"{sentiment_score:.2f}", status_text,
                                  delta_color="off")
                    
                    if news and news[0].get("skipped"):
                        st.warning(f"{news[0]['skipped']} Türkçe haber çevrilemediği için skora katılmadı "
                                   "(Google çeviri isteği reddetti). Skor eksik habere dayanıyor.")
                    if news:
                        st.write("### Okunan Haberlerin Detayları:")
                        for idx, article in enumerate(news[:15]):
                            source_badge = f"**Kaynak:** {article.get('source', 'Bilinmiyor')}"
                            with st.expander(f"{idx+1}. {article['title']}"):
                                color = "green" if article['label'] == 'positive' else "red" if article['label'] == 'negative' else "gray"
                                st.markdown(f"**Yapay Zeka Yorumu:** :{color}[**{article['label'].upper()}**] (Etki Gücü Puanı: {abs(article['polarity']):.2f})")
                                st.markdown(source_badge)
                                st.markdown(f"[Haberi Orijinal Kaynakta Oku]({article['link']})")
                    else:
                        st.info("İlgili şirket (veya filtre) için güncel haber bulunamadı; skor hesaplanmadı.")
                    
                st.divider()
                st.subheader("TradingAgents Çoklu Ajan Analizi")
                st.markdown("TradingAgents (LangGraph) analist, trader ve risk yöneticisi ajanlarıyla hisseyi değerlendirir. "
                            ".env dosyasında tanımlı bir LLM (LLM_PROVIDER / API anahtarı) gerektirir.")
                if st.button("TradingAgents Şirketini Başlat", width="stretch", key="btn_trading_agents"):
                    with st.spinner("Analistler, trader ve risk yöneticisi tartışıyor… (1-3 dakika)"):
                        ta_res = run_trading_agents(final_ticker)
                    st.text_area("TradingAgents Kararı / Logu", ta_res, height=300)

            with tab3:
                st.subheader("Fiyat ve Temel Veriler")
                st.caption("Kaynak: Yahoo Finance. BIST fiyatları yaklaşık 15 dakika gecikmelidir; emir vermeden önce "
                           "aracı kurumdaki anlık fiyata bakın.")

                def format_m(val):
                    """Büyük tutarları T/Mr/Mn ile kısaltır."""
                    if val is None:
                        return "Veri yok"
                    for limit, suffix in ((1e12, " T"), (1e9, " Mr"), (1e6, " Mn")):
                        if abs(val) >= limit:
                            return f"{val / limit:,.2f}{suffix}"
                    return f"{val:,.2f}"

                _i, _cur = stock_info, currency_label(final_ticker)
                _prev = df['Close'].iloc[-2] if len(df) > 1 else None
                _chg = (current_price / _prev - 1) * 100 if _prev else None
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Son fiyat", f"{current_price:,.2f} {_cur}", f"{_chg:+.2f}%" if _chg is not None else None)
                p2.metric("Hacim (son gün)", format_m(float(df['Volume'].iloc[-1])))
                p3.metric("Piyasa değeri", format_m(_i.get('marketCap')))
                p4.metric("Son mum tarihi", f"{df.index[-1]:%d.%m.%Y}")
                if not _no_fundamentals(_i):
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("F/K", fmt_num(_i.get('trailingPE')))
                    m2.metric("PD/DD", fmt_num(_i.get('priceToBook')))
                    m3.metric("PEG", fmt_num(_i.get('pegRatio')))
                    m4.metric("Temettü verimi", fmt_pct(_i.get('dividendYield'), 2))
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Net kâr marjı", fmt_pct(_i.get('profitMargins')))
                    m2.metric("Özkaynak kârlılığı", fmt_pct(_i.get('returnOnEquity')))
                    m3.metric("Gelir büyümesi (yıllık)", fmt_pct(_i.get('revenueGrowth')))
                    m4.metric("Cari oran", fmt_num(_i.get('currentRatio')))
                    if _i.get('financialCurrency') and _i.get('financialCurrency') != _i.get('currency'):
                        st.caption(f"Bilanço {_i['financialCurrency']}, fiyat {_i['currency']} cinsinden; PD/DD güncel "
                                   "kurla düzeltildi.")
                else:
                    st.info("Bu sembol için bilanço verisi yok (kripto para, ETF veya eksik kayıt).")

                if _market_type == 'us' and st.button("İçeriden alım satımları getir", key="btn_insider"):
                    try:
                        import yfinance as yf
                        _ins = yf.Ticker(final_ticker).insider_transactions
                        if _ins is not None and not _ins.empty:
                            st.dataframe(_ins, width="stretch", hide_index=True)
                        else:
                            st.info("Bu şirket için içeriden işlem kaydı yok.")
                    except Exception as _ins_err:
                        st.error(f"İçeriden işlem verisi alınamadı: {_ins_err}")

            with tab4:
                st.subheader("Profesyonel Backtesting Motoru")
                st.markdown("6 farklı profesyonel strateji ile geriye dönük test. Komisyon ve kayma (slippage) dahil gerçekçi simülasyon.")
                
                try:
                    from tradingview_mcp.core.services.backtest_service import (
                        run_backtest, compare_strategies, detect_market_regime,
                        check_parameter_stability, multi_asset_backtest
                    )
                    
                    # 1. Market Regime Analysis
                    with st.spinner("Piyasa Rejimi (Trend/Yatay) hesaplanıyor…"):
                        regime_data = cached_market_regime(final_ticker)
                    
                    if "error" not in regime_data:
                        st.info(f"**Piyasa Analizi (ADX):** Şuan **{regime_data['regime']}** hakim. {regime_data['description']}")
                        st.success(f"**Tavsiye Edilen Stratejiler:** {regime_data['suggested_strategies']}")
                    
                    st.divider()
                    
                    # 2. Test Ayarları (Komisyon / Slipaj)
                    st.markdown("#### Gerçekçi Test Ayarları")
                    set_col1, set_col2 = st.columns(2)
                    with set_col1:
                        user_comm = st.number_input("İşlem Komisyonu (%)", min_value=0.0, max_value=2.0, value=0.1, step=0.05)
                    with set_col2:
                        user_slip = st.number_input("Slipaj / Kayma (%)", min_value=0.0, max_value=2.0, value=0.1, step=0.05)
                        
                    st.divider()
                    
                    @st.cache_data
                    def get_cached_backtest(ticker, strat, period, comm, slip):
                        return run_backtest(ticker, strat, period=period, commission_pct=comm, slippage_pct=slip, include_equity_curve=True, include_trade_log=True)
                    
                    @st.cache_data
                    def get_cached_comparison(ticker, period, comm, slip):
                        return compare_strategies(ticker, period=period, commission_pct=comm, slippage_pct=slip)
                    
                    bt_col1, bt_col2 = st.columns(2)
                    with bt_col1:
                        bt_mode = st.radio("Test Modu", ["Tek Strateji", "6 Strateji Karşılaştır", "Sepet (Multi-Asset) Test"], horizontal=True, key="bt_mode_radio")
                    with bt_col2:
                        bt_period = st.selectbox("Dönem", ["6mo", "1y", "2y"], index=1, format_func=lambda x: {"6mo": "6 Ay", "1y": "1 Yıl", "2y": "2 Yıl"}[x], key="bt_period_select")
                    
                    strategy_names = {
                        "rsi": "RSI (Aşırı Alım/Satım)",
                        "bollinger": "Bollinger Bandı",
                        "macd": "MACD Çaprazlama",
                        "ema_cross": "EMA 20/50 Golden Cross",
                        "supertrend": "Supertrend (ATR Trend)",
                        "donchian": "Donchian Kanalı (Turtle)"
                    }
                    
                    if bt_mode == "6 Strateji Karşılaştır":
                        if st.button("6 Stratejiyi Karşılaştır", type="primary", key="btn_compare"):
                            with st.spinner(f"{final_ticker} için stratejiler test ediliyor…"):
                                cmp = get_cached_comparison(final_ticker, period=bt_period, comm=user_comm, slip=user_slip)
                            st.session_state['bt_compare_result'] = cmp
                            st.session_state['bt_compare_ticker'] = final_ticker
                        
                        # Sonuçları session_state'den göster
                        if 'bt_compare_result' in st.session_state and st.session_state.get('bt_compare_ticker') == final_ticker:
                            cmp = st.session_state['bt_compare_result']
                            if 'error' in cmp:
                                st.error(cmp['error'])
                            else:
                                st.success(f"{cmp['candles_analyzed']} mum analiz edildi ({cmp['date_from']} → {cmp['date_to']})")
                                
                                # Sonuç tablosu
                                for s in cmp['ranking']:
                                    with st.expander(f"#{s['rank']} {strategy_names.get(s['strategy'], s['strategy_label'])} — Getiri: %{s['total_return_pct']}", expanded=(s['rank'] <= 3)):
                                        m1, m2, m3, m4 = st.columns(4)
                                        m1.metric("Toplam Getiri", f"%{s['total_return_pct']}")
                                        m2.metric("İşlem Sayısı", f"{s['total_trades']}")
                                        m3.metric("Win Rate", f"%{s['win_rate_pct']}")
                                        m4.metric("Profit Factor", fmt_pf(s['profit_factor']))
                                        st.caption(f"Kapanan işlemler arasındaki en büyük düşüş: %{s['max_drawdown_pct']} "
                                                   "(pozisyon açıkken yaşanan düşüş dahil değildir).")
                                
                                st.divider()
                                st.metric("Buy & Hold (Al ve Tut) Getirisi", f"%{cmp['buy_and_hold_return_pct']}")
                                st.caption("Buy & Hold = Hiçbir strateji kullanmadan başta alıp sona kadar tutmak.")
                                
                                if cmp['ranking'][0]['total_return_pct'] > cmp['buy_and_hold_return_pct']:
                                    st.info(f"En yüksek getirili strateji ({strategy_names.get(cmp['winner'], cmp['winner'])}) bu dönemde "
                                            "Buy & Hold'u geçti. Altı denemenin en iyisi seçildiği için bu, şansla da olur; "
                                            "işlem kararı için yeterli değildir.")
                                else:
                                    st.info("Hiçbir strateji basit Buy & Hold'u geçemedi. Bazen en iyi strateji hiçbir şey yapmamaktır.")
                    
                    elif bt_mode == "Tek Strateji":
                        selected_strategy = st.selectbox("Strateji Seç", list(strategy_names.keys()), format_func=lambda x: strategy_names[x], key="bt_strategy_select")
                        
                        if st.button("Backtest Çalıştır", type="primary", key="btn_single_bt"):
                            with st.spinner(f"{final_ticker} için {strategy_names[selected_strategy]} test ediliyor…"):
                                result = get_cached_backtest(final_ticker, selected_strategy, period=bt_period, comm=user_comm, slip=user_slip)
                            st.session_state['bt_single_result'] = result
                            st.session_state['bt_single_ticker'] = final_ticker
                        
                        # Sonuçları session_state'den göster
                        if 'bt_single_result' in st.session_state and st.session_state.get('bt_single_ticker') == final_ticker:
                            result = st.session_state['bt_single_result']
                            if 'error' in result:
                                st.error(result['error'])
                            else:
                                st.success(f"{result['candles_analyzed']} mum analiz edildi ({result['date_from']} → {result['date_to']})")
                                
                                # Kütüphanenin Sharpe'ı ve "güven skoru" gösterilmez: işlem getirilerini günlük
                                # getiri gibi yıllığa çevirdiği için birkaç işlemde 20'nin üstüne çıkıyor.
                                if result['total_trades'] < 30:
                                    st.warning(f"Yalnızca {result['total_trades']} işlem var. En az 30 işlem olmadan bu "
                                               "sonuç şanstan ayırt edilemez.")
                                
                                # Ana metrikler
                                m1, m2, m3, m4 = st.columns(4)
                                m1.metric("Toplam Getiri", f"%{result['total_return_pct']}")
                                m2.metric("Son Bakiye", f"{result['final_capital']:,.2f} {currency_label(final_ticker)}")
                                m3.metric("Win Rate", f"%{result['win_rate_pct']}")
                                m4.metric("İşlem Sayısı", f"{result['total_trades']}")
                                
                                m7, m8 = st.columns(2)
                                m7.metric("En büyük düşüş (kapanan işlemler)", f"%{result['max_drawdown_pct']}",
                                          help="Pozisyon açıkken yaşanan düşüş dahil değildir.")
                                m8.metric("Ort. İşlem Süresi (Gün)", f"{result['avg_trade_duration']}")
                                
                                m9, m10, m11, m12 = st.columns(4)
                                m9.metric("Profit Factor", fmt_pf(result['profit_factor']))
                                m10.metric("Maks Ardışık Kazanç", f"{result.get('max_consecutive_wins', 0)}")
                                m11.metric("Maks Ardışık Kayıp", f"{result.get('max_consecutive_losses', 0)}")
                                m12.metric("Buy & Hold", f"%{result['buy_and_hold_return_pct']}")
                                
                                vs_bnh = result['vs_buy_and_hold_pct']
                                if vs_bnh > 0:
                                    st.info(f"Bu dönemde Buy & Hold'dan **{vs_bnh} puan** daha iyi.")
                                elif vs_bnh < 0:
                                    st.warning(f"Bu strateji Buy & Hold'dan **{abs(vs_bnh)} puan** daha kötü.")
                                    
                                # Parametre Overfitting Kontrolü
                                st.markdown("##### Parametre Stabilite Analizi (Overfitting Kontrolü)")
                                if st.button("Overfit Kontrolü Yap", key="btn_overfit"):
                                    with st.spinner("Varyasyon testleri koşturuluyor…"):
                                        stb = check_parameter_stability(final_ticker, selected_strategy, period=bt_period, commission_pct=user_comm, slippage_pct=user_slip)
                                        if "error" in stb:
                                            st.error(stb["error"])
                                        else:
                                            st.info(f"**Stabilite Skoru:** {stb['stability_score']} / 100")
                                            st.write(f"**Sonuç:** {stb['warning']}")
                                            st.caption(f"Örneklem Varyansı: {stb['std_deviation']} | {stb['variations_tested']} farklı versiyon test edildi.")
                                
                                # Equity Curve
                                if 'equity_curve' in result and len(result['equity_curve']) > 1:
                                    st.markdown("---")
                                    st.markdown("##### Portföy Değeri (Equity Curve)")
                                    eq_data = result['equity_curve']
                                    eq_df = pd.DataFrame(eq_data[1:])  # skip 'start'
                                    if not eq_df.empty:
                                        fig_eq = go.Figure()
                                        fig_eq.add_trace(go.Scatter(x=eq_df['date'], y=eq_df['equity'], line=dict(color='#26a69a', width=2), name='Portföy'))
                                        fig_eq.update_layout(height=300, template='plotly_dark', margin=dict(l=0,r=0,t=10,b=0), yaxis_title=f'Portföy ({currency_label(final_ticker)})')
                                        show_fig(fig_eq)
                                
                                # Trade Log
                                if 'trade_log' in result and result['trade_log']:
                                    st.markdown("##### İşlem Geçmişi")
                                    log_df = pd.DataFrame(result['trade_log'])
                                    display_cols = ['trade_no', 'entry_date', 'entry_price', 'exit_date', 'exit_price', 'holding_days', 'return_pct', 'capital_after']
                                    col_names = {'trade_no': '#', 'entry_date': 'Giriş', 'entry_price': 'Giriş Fiyatı', 'exit_date': 'Çıkış', 'exit_price': 'Çıkış Fiyatı', 'holding_days': 'Gün', 'return_pct': 'Getiri %', 'capital_after': 'Sermaye'}
                                    st.dataframe(log_df[display_cols].rename(columns=col_names), width="stretch", hide_index=True)

                    elif bt_mode == "Sepet (Multi-Asset) Test":
                        st.markdown("Seçilen stratejinin farklı varlıklarda eşzamanlı olarak nasıl çalıştığını gösterir.")
                        selected_strategy = st.selectbox("Strateji Seç", list(strategy_names.keys()), format_func=lambda x: strategy_names[x], key="bt_strat_multi")
                        
                        if st.button("Sinerji Testi Çalıştır", type="primary"):
                            default_basket = [final_ticker, "BTC-USD", "SPY", "GC=F"]
                            with st.spinner("Tüm varlıklar için test ediliyor…"):
                                mres = multi_asset_backtest(default_basket, selected_strategy, period=bt_period, commission_pct=user_comm, slippage_pct=user_slip)
                                
                            if "error" in mres:
                                st.error(mres["error"])
                            else:
                                st.info(f"Varlıkların **%{mres['successful_assets_pct']}** kadarında kâr çıktı. Ortalama getiri: %{mres['avg_return_pct']}")
                                st.table(pd.DataFrame(mres['results']).drop(columns=["sharpe", "confidence"], errors="ignore").rename(columns={
                                    "symbol": "Sembol", "return_pct": "Getiri %", "win_rate": "Win Rate %", 
                                    "trades": "İşlem"
                                }))

                
                except ImportError:
                    st.error("tradingview-mcp modülü yüklenemedi. 'tradingview-mcp-main/src' dizini kontrol edin.")
                except Exception as e:
                    st.error(f"Backtest Hatası: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
                
                st.divider()
                
                # Risk Yönetimi (mevcut ATR bazlı)
                st.subheader("Risk Yönetimi (ATR Bazlı)")
                st.markdown("Piyasanın gerçek oynaklığına (ATR) dayalı stop-loss hedefleri:")
                
                current_atr = df['ATR'].iloc[-1]
                sl, tp = get_risk_management(current_price, current_atr)
                
                cc1, cc2 = st.columns(2)
                with cc1:
                    st.error("ZARAR KES (STOP-LOSS)")
                    st.markdown(f"<h2>{sl:.2f}</h2>", unsafe_allow_html=True)
                    st.caption(f"Fiyat {sl:.2f} altına düşerse pozisyonu kapat.")
                    
                with cc2:
                    st.success("KAR AL (TAKE-PROFIT)")
                    st.markdown(f"<h2>{tp:.2f}</h2>", unsafe_allow_html=True)
                    st.caption(f"Fiyat {tp:.2f} seviyesine ulaşırsa karı realize et.")

            with tab6:
                st.subheader("Formasyon AI & Fibonacci Destekleri")
                st.markdown("Bilgisayarlı Görü (Computer Vision) mantığıyla tepe/dip Pivot noktaları bulunur ve formasyon riskleri tespit edilir.")

                # ── Lazy-load guard: Formasyon/Fibonacci ───────────────────
                _fib_key = f'fib_{final_ticker}'
                if _fib_key not in st.session_state:
                    if st.button("Formasyon Analizi Başlat", type="primary", key="btn_fib_load"):
                        with st.spinner("Geometrik formasyonlar çözümleniyor…"):
                            from stock_analyzer import calculate_fibonacci_and_patterns
                            fib_levels, patterns = calculate_fibonacci_and_patterns(df)
                        st.session_state[_fib_key] = {'levels': fib_levels, 'patterns': patterns}
                    else:
                        st.info("Formasyon ve Fibonacci analizi için butona tıklayın.")

                if _fib_key in st.session_state:
                    fib_levels = st.session_state[_fib_key]['levels']
                    patterns = st.session_state[_fib_key]['patterns']

                    col_p1, col_p2 = st.columns([2, 1])
                    with col_p1:
                        st.markdown("#### Formasyon Sinyalleri (SciPy ArgRelExtrema)")
                        for pat in patterns:
                            if "Tepe" in pat:
                                st.error(pat)
                            elif "Dip" in pat:
                                st.success(pat)
                            else:
                                st.info(pat)
                                
                    with col_p2:
                        st.markdown("#### Fibonacci Seviyeleri")
                        for label, price in fib_levels.items():
                            if "Dip" in label or "Tepe" in label:
                                st.markdown(f"**{label}:** {price:.2f}")
                            else:
                                st.markdown(f"- {label}: {price:.2f}")
                            
            with tab8:
                st.subheader(f"Yatırımcı Kuralları ve Münazara Odası ({final_ticker})")
                st.markdown("Bu panel, **ai-hedge-fund**, **TradingAgents** ve **ai-berkshire** motorlarını kullanarak hisseyi çok boyutlu yatırımcı filtrelerinden ve karşıt tez münazarasından geçirir.")

                # ── BÖLÜM 1: EFSANEVİ YATIRIMCILAR KURULU (ai-hedge-fund) ─────
                st.markdown("### Yatırımcı Kuralları")
                st.caption("Bunlar bu kişilerin görüşü değildir. Adlarını taşıyan basit puan kuralları, "
                           "Yahoo'daki bilanço oranlarına uygulanır.")
                if "no_data" in leg_res:
                    st.info(leg_res["no_data"])
                elif "error" in leg_res:
                    st.error(leg_res["error"])
                else:
                    cons = leg_res.get("consensus", {})
                    _cls = {1: "var(--up)", -1: "var(--down)"}.get(cons["direction"], "var(--muted)")
                    if cons["borderline"]:
                        _cls = "var(--accent)"
                    st.markdown(
                        f"<div class='hero' style='border-left-color:{_cls}'>"
                        f"<div class='quant-value'>{esc(cons['signal'])}</div>"
                        f"<div class='meta'>Buffett, Graham ve Lynch kuralları: {cons['bull_votes']} olumlu, "
                        f"{cons['bear_votes']} olumsuz, {cons['neutral_votes']} nötr"
                        + (". Sınırda: oranlar biraz değişse sonuç değişir." if cons["borderline"] else "")
                        + "</div></div>",
                        unsafe_allow_html=True
                    )

                    inv_cols = st.columns(5)
                    for i, (name, data) in enumerate(leg_res["investors"].items()):
                        with inv_cols[i % 5]:
                            badge = {"BULLISH": "Olumlu", "BEARISH": "Olumsuz"}.get(data["signal"], "Nötr")
                            st.markdown(f"#### {name}")
                            st.markdown(f"**Sonuç:** {badge}" + (" (sınırda)" if data["borderline"] else ""))
                            st.progress(data["confidence"] / 100.0)
                            st.caption(f"Puan: {data['confidence']}/100")
                            with st.expander("Gerekçe"):
                                st.write(f"**Odak:** {data['focus']}")
                                st.write(data["summary"])
                                if data["note"]:
                                    st.caption(data["note"])

                st.divider()

                # ── BÖLÜM 2: BOĞA VS AYI MÜNAZARA ODASI (TradingAgents) ────────
                st.markdown("### Boğa vs. Ayı Münazara Odası (TradingAgents)")
                st.markdown("Göstergeler ve bilanço oranları sabit kurallarla olumlu ve olumsuz maddelere ayrılır. Yapay zeka yorumu değildir.")
                debate_res = run_bull_bear_debate_analysis(final_ticker, df, stock_info)
                if "error" in debate_res:
                    st.error(debate_res["error"])
                else:
                    col_bull, col_bear = st.columns(2)
                    bull_data = debate_res.get("bull_side", {})
                    bear_data = debate_res.get("bear_side", {})
                    referee = debate_res.get("referee_verdict", {})

                    with col_bull:
                        st.markdown(
                            f"""
                            <div style="background-color: rgba(46, 204, 113, 0.1); border: 1px solid #26A69A; border-radius: 8px; padding: 15px;">
                                <h4 style="color:#26A69A; margin-top:0;">Boğa Tezi ({len(bull_data.get('arguments', []))} madde)</h4>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        for arg in bull_data.get("arguments", []):
                            st.markdown(f"{arg}")

                    with col_bear:
                        st.markdown(
                            f"""
                            <div style="background-color: rgba(231, 76, 60, 0.1); border: 1px solid #EF5350; border-radius: 8px; padding: 15px;">
                                <h4 style="color:#EF5350; margin-top:0;">Ayı Tezi ({len(bear_data.get('arguments', []))} madde)</h4>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        for arg in bear_data.get("arguments", []):
                            st.markdown(f"{arg}")

                    st.markdown("#### Sonuç")
                    st.info(referee["decision"])
                    _rng = referee["range_60d"]
                    g1, g2 = st.columns(2)
                    g1.metric("Son 60 günün zirvesi", f"{_rng['high']:.2f}",
                              f"{_rng['to_high_pct']:+.1f}% fiyata göre", delta_color="off")
                    g2.metric("Son 60 günün dibi", f"{_rng['low']:.2f}",
                              f"{_rng['to_low_pct']:+.1f}% fiyata göre", delta_color="off")
                    st.caption("Bunlar hedef ya da stop değildir. Risk/ödül oranı ancak giriş, stop ve hedef "
                               "fiyatı belliyse hesaplanabilir.")

                st.divider()

                # ── BÖLÜM 3: BERKSHIRE MOAT & GÜVENLİK MARJI (ai-berkshire) ────
                st.markdown("### Berkshire Moat & Güvenlik Marjı Denetimi (ai-berkshire)")
                moat_res = run_berkshire_moat_analysis(stock_info)
                if "no_data" in moat_res:
                    st.info(moat_res["no_data"])
                elif "error" in moat_res:
                    st.error(moat_res["error"])
                else:
                    m_score = moat_res.get("score", 50)
                    m_rating = moat_res.get("rating", "")
                    passed = moat_res.get("passed_rules", 0)
                    total = moat_res.get("total_rules", 10)

                    col_m1, col_m2 = st.columns([1, 2])
                    with col_m1:
                        st.metric("Berkshire Kalite Puanı", f"%{m_score}", f"{passed}/{total} Kural Geçti", delta_color="off")
                        st.markdown(f"**Değerlendirme:** {m_rating}")
                    with col_m2:
                        with st.expander("10 Maddelik Warren Buffett Kriterleri Dökümü", expanded=True):
                            for rule in moat_res.get("checklist", []):
                                r_icon = {True: "Geçti", None: "Veri yok"}.get(rule.get("durum"), "Kaldı")
                                st.markdown(f"`{r_icon}` **{rule.get('kural')}**: {rule.get('aciklama')}")

            with tab9:
                st.subheader(f"FinRobot Kurumsal Şirket Karnesi & Freqtrade Akıllı Risk ({final_ticker})")
                st.markdown("Bu panel, **FinRobot** değerleme motoru, **Freqtrade** profesyonel risk/stop mekanizmaları ve **FinRL** piyasa rejim tespitini bir araya getirir.")

                stock_info = get_stock_info(final_ticker)
                current_p = float(df['Close'].iloc[-1])
                atr_val = float(df['ATR'].iloc[-1]) if 'ATR' in df.columns else (current_p * 0.02)

                # ── BÖLÜM 1: FINROBOT KURUMSAL KARNE & DUPONT ANALİZİ ──────────
                st.markdown("### FinRobot 3 Aşamalı DuPont Analizi")
                st.caption("DuPont Modeli, Özkaynak Karlılığını (ROE) üç ana bileşene ayırarak şirketin karlılık kalitesini röntgen gibi ortaya koyar:")
                fin_res = run_finrobot_corporate_analysis(stock_info)
                if "no_data" in fin_res:
                    st.info(fin_res["no_data"])
                elif "error" in fin_res:
                    st.error(fin_res["error"])
                else:
                    dupont = fin_res.get("dupont", {})
                    d_col1, d_col2, d_col3, d_col4 = st.columns(4)
                    d_col1.metric("1. Net Kar Marjı", fmt_num(dupont.get('net_profit_margin_pct'), "%{:.2f}"))
                    d_col2.metric("2. Aktif Devir Hızı", fmt_num(dupont.get('asset_turnover'), "{:.2f}x"))
                    d_col3.metric("3. Finansal Kaldıraç", fmt_num(dupont.get('financial_leverage'), "{:.2f}x"))
                    d_col4.metric("Toplam ROE", fmt_num(dupont.get('roe'), "%{:.2f}"))

                    st.markdown("#### DuPont Karlılık & Verimlilik Bulguları:")
                    for insight in dupont.get("insights", []):
                        st.markdown(insight)

                    f_health = fin_res.get("financial_health", {})
                    st.markdown("---")
                    st.markdown(f"#### Finansal Sağlık & İflas Riski: **{f_health.get('status', '')}**")
                    h_col1, h_col2, h_col3 = st.columns(3)
                    h_col1.metric("Cari Oran (Likidite)", fmt_num(f_health.get('current_ratio')), help="İdeal: > 1.5")
                    h_col2.metric("Asit-Test / Likit Oran", fmt_num(f_health.get('quick_ratio')), help="İdeal: > 1.0")
                    h_col3.metric("Borç / Özkaynak", fmt_num(f_health.get('debt_to_equity'), "%{:.1f}"), help="İdeal: < %100")

                st.divider()

                # ── BÖLÜM 2: FREQTRADE AKILLI STOP & DCA KILAVUZU ──────────────
                st.markdown("### Freqtrade Akıllı Trailing Stop & Kademeli Alım (DCA)")
                st.markdown("Açık kaynak trading botu **Freqtrade** mantığıyla hesaplanan dinamik iz süren stop ve risk seviyeleri:")
                freq_res = run_freqtrade_smart_stops(current_p, atr_val)
                _ccy = currency_label(final_ticker)
                if not freq_res:
                    st.info("Fiyat verisi geçersiz olduğu için stop seviyeleri hesaplanamadı.")
                elif "error" in freq_res:
                    st.error(freq_res["error"])
                else:
                    hard_s = freq_res.get("hard_stop", {})
                    trail_s = freq_res.get("trailing_stop", {})

                    fr_col1, fr_col2 = st.columns(2)
                    with fr_col1:
                        st.error("FREQTRADE SERT ZARAR KES (STOP-LOSS)")
                        st.markdown(f"<h3>{hard_s.get('price', 0.0):.2f} {_ccy}</h3>", unsafe_allow_html=True)
                        st.caption(f"Giriş fiyatının %{hard_s.get('pct_distance', 3.0)} altına veya 1.5x ATR mesafesine yerleştirilir.")
                    with fr_col2:
                        st.warning("DİNAMİK İZ SÜREN STOP (TRAILING STOP)")
                        st.markdown(f"<h3>{trail_s.get('activation_price', 0.0):.2f} {_ccy}</h3>", unsafe_allow_html=True)
                        st.caption(trail_s.get("description", ""))

                    st.markdown("#### Freqtrade Minimal ROI (Dinamik Kar Alma Hedefleri)")
                    st.dataframe(pd.DataFrame(freq_res.get("minimal_roi", [])), width="stretch")

                    st.markdown("#### Kademeli Alım / Ortalama Düşürme Planı (Smart DCA)")
                    st.dataframe(pd.DataFrame(freq_res.get("dca_plan", [])), width="stretch")

                st.divider()

                # ── BÖLÜM 3: FINRL PİYASA REJİMİ & VARLIK DAĞILIMI ─────────────
                st.markdown("### FinRL Piyasa Rejimi & Varlık Dağılım Modeli")
                finrl_res = run_finrl_regime_detection(df)
                if "error" in finrl_res:
                    st.error(finrl_res["error"])
                else:
                    st.info(f"**Aktif Piyasa Rejimi:** {finrl_res.get('regime', '')} | **Yıllık Volatilite:** %{finrl_res.get('volatility_pct', 0.0)}\n\n**Stratejik Taktik:** {finrl_res.get('tactics', '')}")
                    st.markdown("**Bu Rejim İçin Önerilen Dinamik Portföy Tahsisi:**")
                    _alloc = finrl_res.get("recommended_allocation") or {}
                    if _alloc:
                        alloc_cols = st.columns(len(_alloc))
                        for j, (asset, pct) in enumerate(_alloc.items()):
                            with alloc_cols[j]:
                                st.metric(asset, pct)
                    else:
                        st.caption(f"Bu rejim için önerilen tahsis yok ({finrl_res.get('action', 'İzlemede Kal')}).")

                        
        except Exception as e:
            st.error(f"Sistem Hatası: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

elif mode == "Portföy Optimizasyonu (Markowitz)":
    st.header("Modern Portföy Optimizasyonu (MPT)")
    st.markdown("Bu modül, girdiğiniz hisse sepetindeki varlıklar için binlerce simülasyon koşturarak, **kârınızı maksimize edip riskinizi (varyans) minimize eden** en optimum % dağılımlarını hesaplar.")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Sepet Seçimi")
    t1 = st.sidebar.text_input("Varlık 1", "AAPL")
    t2 = st.sidebar.text_input("Varlık 2", "TSLA")
    t3 = st.sidebar.text_input("Varlık 3", "MSFT")
    t4 = st.sidebar.text_input("Varlık 4 (Opsiyonel)", "BTC-USD")
    t5 = st.sidebar.text_input("Varlık 5 (Opsiyonel)", "")
    
    _opt_years = {"1 yıl": 1, "3 yıl": 3, "5 yıl": 5}
    opt_period = st.sidebar.selectbox("Dönem", list(_opt_years), key="opt_period")

    calc_btn = st.sidebar.button("Sepeti Optimize Et", type="primary")
    
    if calc_btn:
        tickers = [t.strip().upper() for t in [t1, t2, t3, t4, t5] if t.strip()]
        if len(tickers) < 2:
            st.warning("Lütfen portföy analizi için en az 2 geçerli sembol girin.")
        else:
            with st.spinner("Yıllık getiriler çekiliyor, kovaryans matrisleri hesaplanıyor ve 5,000 Monte Carlo senaryosu çalıştırılıyor…"):
                from stock_analyzer import calculate_portfolio_optimization
                opt_res = calculate_portfolio_optimization(tickers, period=f"{_opt_years[opt_period]}y")
                
            if "error" in opt_res:
                st.error(opt_res["error"])
            else:
                st.success("5,000 Portföy Varyasyonu Başarıyla Test Edildi!")

                _opt_range = f"{opt_res['start']:%d.%m.%Y} – {opt_res['end']:%d.%m.%Y}"
                st.caption(f"Hesaplanan dönem: {_opt_range} ({opt_res['n_days']} ortak işlem günü). "
                           "Bütün sonuçlar geçmişe aittir, tahmin değildir.")
                if opt_res["years"] < _opt_years[opt_period] * 0.9:
                    st.warning(f"{opt_period} seçildi ama ortak geçmiş yalnızca {opt_res['years'] * 12:.0f} ay; "
                               f"verisi en geç başlayan sembol {opt_res['shortest_ticker']}."
                               + (" Bir yıldan kısa dönemde yıllıklandırılmış getiri abartılı çıkar, "
                                  "dönemin gerçek getirisine bakın." if opt_res["years"] < 0.9 else ""))
                _try_syms = [s for s in opt_res["valid_tickers"] if detect_market_type(s) == "bist"]
                _fx_syms  = [s for s in opt_res["valid_tickers"] if s not in _try_syms]
                if _try_syms and _fx_syms:
                    _us_syms = [s for s in _fx_syms if detect_market_type(s) == "us"]
                    st.warning(f"Sepette farklı para birimleri var. TL: {', '.join(_try_syms)}. "
                               f"Yabancı para: {', '.join(_fx_syms)}. Kur değişimi hesaba katılmadığı için getiriler "
                               "doğrudan karşılaştırılamaz."
                               + (f" BIST hissesi kastettiyseniz sonuna .IS ekleyin (ör. {_us_syms[0]}.IS)."
                                  if _us_syms else ""))
                
                # Plotly Chart
                import plotly.graph_objects as go
                results = opt_res["results"]
                import numpy as np
                results = np.array(results)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=results[1,:], # Volatility
                    y=results[0,:], # Return
                    mode='markers',
                    marker=dict(
                        size=4,
                        color=results[2,:], # Sharpe ratio for color scale
                        colorscale='Viridis',
                        showscale=True,
                        colorbar=dict(title="Sharpe Ratio")
                    ),
                    name='Rastgele Dağılımlar'
                ))
                
                # Sharpe Max and Min Volatility Highlights
                max_sharpe = opt_res["max_sharpe"]
                min_vol = opt_res["min_vol"]
                
                fig.add_trace(go.Scatter(
                    x=[max_sharpe["volatility"]],
                    y=[max_sharpe["return"]],
                    mode='markers',
                    marker=dict(size=12, color='red', symbol='star'),
                    name='Max Sharpe Oranı'
                ))
                
                fig.add_trace(go.Scatter(
                    x=[min_vol["volatility"]],
                    y=[min_vol["return"]],
                    mode='markers',
                    marker=dict(size=12, color='blue', symbol='star'),
                    name='Minimum Risk (Varyans)'
                ))
                
                fig.update_layout(
                    title="Etkin Sınır (Efficient Frontier)",
                    xaxis_title="Yıllıklandırılmış Risk (Volatilite)",
                    yaxis_title="Geçmiş Getiri (Yıllıklandırılmış)",
                    template='plotly_dark',
                    height=500
                )
                
                show_fig(fig)
                
                st.markdown("---")
                w_col1, w_col2 = st.columns(2)
                
                with w_col1:
                    st.error("Maksimum Sharpe Portföyü (En İyi Risk/Getiri Oranı)")
                    _r1, _r2 = st.columns(2)
                    _r1.metric("Geçmiş getiri (yıllıklandırılmış)", f"%{max_sharpe['return']*100:.2f}")
                    _r2.metric("Dönemin gerçek getirisi", f"%{max_sharpe['period_return']*100:.2f}", help=_opt_range)
                    st.metric("Geçmiş oynaklık (yıllık)", f"%{max_sharpe['volatility']*100:.2f}")
                    if max_sharpe["sharpe"] <= 0:
                        st.warning(f"Bu dönemde hiçbir dağılım faizi (yıllık %{opt_res['risk_free']*100:.1f}) geçemedi.")
                    
                    st.markdown("#### İdeal Dağılım (%):")
                    for sym, weight in max_sharpe["weights"].items():
                        st.write(f"- **{sym}**: %{weight*100:.1f}")
                        
                with w_col2:
                    st.info("Minimum Varyans Portföyü (En Düşük Oynaklık/Risk)")
                    _r1, _r2 = st.columns(2)
                    _r1.metric("Geçmiş getiri (yıllıklandırılmış)", f"%{min_vol['return']*100:.2f}")
                    _r2.metric("Dönemin gerçek getirisi", f"%{min_vol['period_return']*100:.2f}", help=_opt_range)
                    st.metric("Geçmiş oynaklık (yıllık)", f"%{min_vol['volatility']*100:.2f}")
                    
                    st.markdown("#### Korumacı Dağılım (%):")
                    for sym, weight in min_vol["weights"].items():
                        st.write(f"- **{sym}**: %{weight*100:.1f}")

elif mode == "Hisse Tarama":
    st.header("Yapay Zeka Destekli Filtreleme (Screener)")
    st.markdown("Piyasadaki hisseleri anlık olarak filtreler ve RSI'ı 70'in altında olup model skoru en yüksek 10 hisseyi listeler. Her birinde model geçmişte sınanır; naif tahmini geçemeyen skor sinyal sayılmaz. Tarama bir iki dakika sürebilir.")
    
    t_tab1, t_tab2, t_tab3 = st.tabs(["ABD Piyasası", "Borsa İstanbul (BİST)", "TEFAS Fonları"])
    
    with t_tab1:
        st.subheader("ABD Hisse Senedi Piyasası")
        us_price_filter = st.selectbox("Fiyat Filtresi (Penny Stocks / Düşük Ücretli vs.)", 
            ["Any", "Under $1", "Under $5", "Under $10", "Under $20", "Under $50", "Over $10", "Over $50"])
            
        us_sector_filter = st.selectbox("Şirketin Faaliyet Sektörü", [
            "Any", "Basic Materials (Hammadde)", "Communication Services (İletişim)", 
            "Consumer Cyclical (Döngüsel Tüketim)", "Consumer Defensive (Gıda/Sabit Tüketim)", 
            "Energy (Enerji)", "Financial (Finans)", "Healthcare (Sağlık)", 
            "Industrials (Sanayi)", "Real Estate (Emlak)", "Technology (Teknoloji)", "Utilities (Altyapı)"
        ])
        
        us_min_prob = st.slider("Yapay Zeka Minimum Yükseliş İhtimali (%)", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
        
        scan_us_btn = st.button("ABD Piyasasını Tara", type="primary")
        if scan_us_btn:
            # Finviz arka planı için Türkçe detayı kes (: "Technology (Teknoloji)" -> "Technology")
            raw_sector = us_sector_filter.split(" (")[0]
            with st.spinner("Finviz üzerinden piyasa filtreleri uygulanıyor ve model koşturuluyor… (1-2 dakika sürebilir)"):
                champions, scan_errors, scan_notice = screen_us_stocks(price_filter=us_price_filter, sector_filter=raw_sector, min_prob=us_min_prob)

            if scan_notice:
                st.warning(scan_notice)
            if scan_errors:
                st.caption("Tarama sirasinda atlanan veya veri yetersizligi nedeniyle elenen bazi semboller oldu. Ilk birkaci: " + " | ".join(scan_errors[:3]))

            if champions:
                st.info(f"Filtreleri geçen {len(champions)} hisse listelendi; {sum(c['Reliable'] for c in champions)} tanesinde model geçmiş sınamayı geçti.")
                for champ in champions:
                    with st.expander(f"{champ['Ticker']} — Fiyat: ${champ['Price']:.2f} | Model skoru: {champ['Prob']:.0f}/100 | RSI: {champ['RSI']:.1f}", expanded=False):
                        col_a, col_b, col_c = st.columns(3)
                        col_a.metric("Model skoru", f"{champ['Prob']:.0f} / 100", help="Kalibre edilmemiş skordur, olasılık değildir.")
                        col_b.metric("RSI", f"{champ['RSI']:.1f}")
                        col_c.metric("Fiyat", f"${champ['Price']:.2f}")
                        
                        show_scan_verdict(champ)
            else:
                st.warning("Bu kriterlerde uygun ABD hissesi bulunamadı. Fiyat filtresini veya minimum yükseliş ihtimalini düşürmeyi deneyin.")

    with t_tab2:
        st.subheader("Borsa İstanbul (BİST) Piyasası")
        
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            bist_index = st.selectbox("Tarama Endeksi", ["XU100", "XU050", "XU030", "XKTUM", "XBANK", "XUSIN"], index=0)
            bist_max_price = st.number_input("Maksimum Hisse Fiyatı (TL)", min_value=1.0, value=500.0, step=10.0)
            bist_min_prob = st.slider("Minimum Yükseliş İhtimali (%)", min_value=0.0, max_value=100.0, value=52.0, step=1.0)
        
        with col_b2:
            pe_max = st.number_input("Maksimum F/K Oranı (Opsiyonel)", min_value=0.0, value=0.0, step=1.0, help="0 = Filtre kapalı")
            pe_val = pe_max if pe_max > 0 else None
            
            mcap_min = st.number_input("Minimum Piyasa Değeri (Milyon TL) (Opsiyonel)", min_value=0.0, value=0.0, step=100.0, help="0 = Filtre kapalı")
            mcap_val = mcap_min if mcap_min > 0 else None
            
        scan_bist_btn = st.button("BİST Piyasasını Tara", type="primary")
        if scan_bist_btn:
            with st.spinner(f"BORSAPY: {bist_index} bileşenleri taranıyor, temel ve teknik analiz yapılıyor…"):
                champions, scan_errors, scan_notice = screen_bist_stocks(
                    index_name=bist_index,
                    max_price=bist_max_price,
                    min_prob=bist_min_prob,
                    pe_max=pe_val,
                    market_cap_min=mcap_val
                )

            if scan_notice:
                st.warning(scan_notice)
            if scan_errors:
                st.caption("Tarama sirasinda atlanan veya veri yetersizligi nedeniyle elenen bazi semboller oldu. Ilk birkaci: " + " | ".join(scan_errors[:3]))

            if champions:
                st.info(f"Filtreleri geçen {len(champions)} hisse listelendi; {sum(c['Reliable'] for c in champions)} tanesinde model geçmiş sınamayı geçti.")
                for champ in champions:
                    with st.expander(f"{champ['Ticker']} — Fiyat: {champ['Price']:.2f} TL | Model skoru: {champ['Prob']:.0f}/100 | RSI: {champ['RSI']:.1f}", expanded=False):
                        col_a, col_b, col_c = st.columns(3)
                        col_a.metric("Model skoru", f"{champ['Prob']:.0f} / 100", help="Kalibre edilmemiş skordur, olasılık değildir.")
                        col_b.metric("RSI", f"{champ['RSI']:.1f}")
                        col_c.metric("Fiyat", f"{champ['Price']:.2f} TL")
                        
                        if "Borsapy" in champ:
                            b_data = champ["Borsapy"]
                            st.markdown("###### Borsapy Temel Analiz")
                            b_c1, b_c2 = st.columns(2)
                            b_c1.metric("Son Temettü", b_data.get("Son Temettü", "-"))
                            b_c2.metric("Yabancı Oranı", b_data.get("Yabancı Oranı", "-"))
                        
                        show_scan_verdict(champ)
            else:
                st.warning("Bu fiyat aralığında modeli geçebilen BİST hissesi bulunamadı. Maksimum fiyatı artırın veya minimum ihtimali düşürün.")

    with t_tab3:
        st.subheader("TEFAS Fon Tarama")
        st.markdown("TEFAS'ta işlem gören fonları son 1 yıllık getiriye göre süzer. Geçmiş getiri geleceği göstermez; enflasyon ve mevduat faiziyle karşılaştırın.")
        
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            fund_type = st.radio("Fon Tipi", ["YAT (Yatırım Fonu)", "EMK (Emeklilik Fonu)"], horizontal=True)
            f_type = "YAT" if "YAT" in fund_type else "EMK"
        with col_f2:
            min_ret_1y = st.number_input("Minimum Yıllık Getiri (%)", min_value=0.0, value=50.0, step=5.0)
            
        if st.button("Fonları Filtrele", type="primary"):
            with st.spinner("TEFAS verileri analiz ediliyor…"):
                fund_df, f_err = screen_tefas_funds(fund_type=f_type, min_return_1y=min_ret_1y)
            
            if f_err:
                st.error(f"Hata: {f_err}")
            elif not fund_df.empty:
                st.info(f"Kriterlere uygun {len(fund_df)} fon bulundu.")
                st.dataframe(fund_df, width="stretch", hide_index=True)
            else:
                st.warning("Uygun fon bulunamadı.")

elif mode == "Makro Ekonomi":
    # Dashboard123'ün macro dashboard bileşenini entegre ettik
    try:
        # Zorla çevresel değişkene API yazalım ki başka hiçbir yere bakmasın
        fred_api_key = os.getenv("FRED_API_KEY", "").strip()
        if not fred_api_key:
            st.error("FRED_API_KEY .env icinde tanimli degil. Makro paneli acmak icin once anahtari ekleyin.")
            st.stop()

        os.environ["FRED_API_KEY"] = fred_api_key

        from components import macro_dashboard as _md

        # Standart Dark Tema renk kodları (Dashboard123 beklentisine uygun)
        colors = {
            "bg_main": "#0E1117",
            "bg_card": "#1E212A",
            "border": "#2D3139",
            "text": "#FAFAFA",
            "text_header": "#FFFFFF",
            "text_muted": "#A0A0A0",
            "green": "#28A745",
            "red": "#DC3545",
            "blue": "#007BFF"
        } 
        
        # Performans: Dashboard123'ün render_macro_dashboard'u 5 bölümün HEPSİNİ (onlarca FRED
        # serisi) her açılışta çiziyordu (~110 sn). Burada yalnızca seçili bölüm çizilir.
        _sections = {
            "Getiri Eğrisi": _md._render_yield_curve_tab,
            "Enflasyon": _md._render_inflation_tab,
            "Fed Politikası": _md._render_fed_policy_tab,
            "M2 vs Hisseler": _md._render_m2_tab,
            "PMI & Öncü Göstergeler": _md._render_pmi_tab,
        }
        st.header("Makro Göstergeler")
        _mc1, _mc2 = st.columns([6, 1])
        with _mc1:
            _sec = st.segmented_control("Bölüm", list(_sections), default="Getiri Eğrisi",
                                        key="macro_section", label_visibility="collapsed")
        with _mc2:
            if st.button("Yenile", key="refresh_macro_app", help="FRED verilerini yeniden çek",
                         width="stretch"):
                _md._clear_macro_cache()
                st.rerun()
        st.caption("Veriler, .env dosyanızdaki FRED_API_KEY ile FRED'den çekilir ve 6-24 saat önbellekte tutulur.")
        _sec = _sec or "Getiri Eğrisi"

        # Bölümün ihtiyaç duyduğu (önbellekli) FRED serilerini PARALEL ısıt; çizim sırasında
        # aynı fonksiyonlar önbellekten anında döner. Sıralı çekim ~60 sn sürüyordu.
        from services import fred_data as _fd
        _k = fred_api_key
        _prefetch = {
            "Getiri Eğrisi": [lambda: _fd.fetch_yield_curve(_k), lambda: _fd.fetch_spread_history(_k),
                              lambda: _fd.fetch_recession_periods(_k), lambda: _fd.fetch_10y1y_spread_history(_k),
                              lambda: _fd.fetch_sp500_pe_data(_k), lambda: _fd.fetch_international_yields(_k)],
            "Enflasyon": [lambda: _fd.fetch_inflation_data(_k), lambda: _fd.fetch_international_cpi_latest(_k)],
            "Fed Politikası": [lambda: _fd.fetch_fed_rate_data(_k)],
            "M2 vs Hisseler": [lambda: _fd.fetch_m2_data(_k)],
            "PMI & Öncü Göstergeler": [lambda: _fd.fetch_cli_latest(_k), lambda: _fd.fetch_recession_periods(_k)],
        }.get(_sec, [])
        if len(_prefetch) > 1:
            from concurrent.futures import ThreadPoolExecutor as _TPE
            from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
            _ctx = get_script_run_ctx()

            def _warm(fn):
                add_script_run_ctx(ctx=_ctx)
                try:
                    fn()
                except Exception:
                    pass  # hata olursa çizim sırasında normal yoldan tekrar denenir

            with st.spinner("FRED verileri çekiliyor…"):
                with _TPE(max_workers=len(_prefetch)) as _ex:
                    list(_ex.map(_warm, _prefetch))

        _sections[_sec](fred_api_key, colors, "dark")
        
    except ImportError as e:
        st.error("Dashboard123 'macro_dashboard' modülleri yüklenemedi. 'trade/Dashboard123-main' dizin yapısı kontrol edilmeli.")
        st.code(str(e))
    except Exception as e:
        st.error(f"FRED Veri çekme hatası: {str(e)}")
        import traceback
        st.code(traceback.format_exc())

elif mode == "Al-Sat Simülasyonu (Bot)":
    st.header("Yapay Zeka Destekli Otomatik Al-Sat (Paper Trading)")
    st.markdown("Kuralları geçmiş veriler üzerinde simüle eder. Hiçbiri kalıcı üstünlük kanıtlamış değildir; gerçek emir gönderilmez.")

    bt_tab3, bt_tab1, bt_tab2 = st.tabs(["Gün İçi İşlem Masası (ORB)", "Borsa (Paper Trading) Simülasyonu", "Kripto (CCXT) Canlı Bağlantı"])

    with bt_tab3:
        try:
            from day_trade_ui import render_day_trade_desk
            render_day_trade_desk(show_fig)
        except Exception as e:
            st.error(f"Gün içi işlem masası yüklenemedi: {e}")

    with bt_tab1:
        # ── Strateji Tanımları (araştırmaya dayalı) ──────────────────────────
        STRATEGY_INFO = {
            "Agresif Day Trading": {
                "desc": "RSI(5) < 30 + MACD kesişimi + Hacim patlaması (Vol Ratio > 1.5). Kısa vadeli, sık işlem.",
                "giriş": "RSI(5) 30'un altına düşüp tekrar çıkarken + MACD bullish kesişim + hacim ortalamanın 1.5 katı üstünde",
                "çıkış": "RSI(5) > 80 veya MACD bearish kesişim",
                "risk": "Yüksek",
                "uygun": "Kripto & volatil hisseler",
                "kaynak": "QuantifiedStrategies: RSI(5) stratejisi %80+ başarı oranı raporlandı",
            },
            "Güvenli Swing Trading": {
                "desc": "Williams %R(10) < -90 girişi, -20 çıkışı. Fiyat SMA200 üstünde. Backtest: sadece 2 negatif yıl (1993'ten beri).",
                "giriş": "Fiyat > SMA200 + Williams %R < -90 (aşırı satım)",
                "çıkış": "Williams %R > -20 (aşırı alım) veya fiyat SMA200 altına düşerse",
                "risk": "Düşük",
                "uygun": "BIST & ABD büyük şirketler",
                "kaynak": "QuantifiedStrategies: Williams %R swing trading için en iyi indikatör seçildi",
            },
            "Trend Takip (MACD+ADX)": {
                "desc": "MACD sıfır üstünde + ADX > 25 + +DI > -DI. Trend güçlü olduğu sürece pozisyonda kal.",
                "giriş": "MACD > sinyal + MACD > 0 + ADX > 25 + Plus_DI > Minus_DI",
                "çıkış": "MACD sinyal altına düşerse veya ADX < 20 (trend zayıflıyor)",
                "risk": "Orta",
                "uygun": "Güçlü trend dönemleri, her piyasa",
                "kaynak": "ForexTester backtest: MACD+ADX kombinasyonu güçlü trend teyidi sağlar",
            },
            "Ortalamaya Dönüş (Bollinger+RSI)": {
                "desc": "Bollinger alt bandı dokunuşu + RSI < 35 + VWAP sapması negatif. Mean-reversion.",
                "giriş": "Fiyat BB alt bandına değerse + RSI < 35 + Fiyat VWAP altında",
                "çıkış": "Fiyat BB orta bandına (SMA20) ulaştığında veya RSI > 65",
                "risk": "Düşük-Orta",
                "uygun": "Yatay piyasalar, konsolide hisseler",
                "kaynak": "Cloudzy/LiteFinance: BB + RSI kombinasyonu yatay piyasada etkili",
            },
            "Beat the Market (Zarattini/Aziz)": {
                "desc": "Kurumsal Day Trading: Noise Area kırılımı + VWAP Trailing Stop + Volatilite Hedefli Büyüklük. En fazla 4x kaldıraç; fiyat kayması ve borç maliyeti dahil değil.",
                "giriş": "Fiyat > Noise Area Üst Sınırı (veya < Alt Sınırı) + Sadece HH:00/HH:30 dilimleri",
                "çıkış": "VWAP Trailing Stop veya 16:00 Gün Kapanışı",
                "risk": "Orta-Yüksek",
                "uygun": "SPY, QQQ ve Yüksek Likiditeli Hisseler",
                "kaynak": "Concretum Research: Intraday Momentum Strategy for S&P500 ETF (2024)",
            },
        }

        # ── UI ────────────────────────────────────────────────────────────────
        col_left, col_right = st.columns([1, 1])

        with col_left:
            sim_ticker = st.text_input(
                "Hisse / Kripto Sembolü",
                "THYAO.IS",
                key="sim_ticker",
                help="BİST: THYAO.IS | ABD: AAPL | Kripto: BTC-USD"
            ).upper()
            sim_period = st.selectbox("Dönem", ["6mo", "1y", "2y"], index=1, key="sim_period")
            _bot_ccy = currency_label(sim_ticker)
            initial_balance = st.number_input(f"Başlangıç Bakiyesi ({_bot_ccy})", value=10000, step=1000, key="sim_balance")

        with col_right:
            st.markdown("#### Strateji Seçimi")
            strategy_mode = st.radio(
                "Strateji seçimi",
                ["YZ Otomatik Seçsin", "Ben Seçeyim"],
                key="strategy_mode",
                horizontal=True
            )
            if strategy_mode == "Ben Seçeyim":
                selected_strategy = st.selectbox(
                    "Strateji:",
                    list(STRATEGY_INFO.keys()),
                    key="selected_strat"
                )
            else:
                selected_strategy = None
                st.info("YZ, piyasa koşullarını analiz ederek en uygun stratejiyi otomatik belirleyecek.")

        # ── Strateji kartları ────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("##### Strateji Detayları")
        show_strats = [selected_strategy] if selected_strategy else list(STRATEGY_INFO.keys())
        cols = st.columns(len(show_strats))
        for col, sname in zip(cols, show_strats):
            info = STRATEGY_INFO[sname]
            with col:
                st.markdown(f"""
                <div style='background:#161A22;border-radius:10px;padding:12px;border:1px solid #262B36;height:100%'>
                <b style='color:#D9A441'>{sname}</b><br>
                <small style='color:#8B93A1'>{info['desc']}</small><br><br>
                <b style='color:#64ffda'>Giriş:</b> <small>{info['giriş']}</small><br>
                <b style='color:#ff6b6b'>Çıkış:</b> <small>{info['çıkış']}</small><br>
                <b>Risk:</b> {info['risk']} | <b>Uygun:</b> <small>{info['uygun']}</small><br>
                <small style='color:#4a5568'>{info['kaynak']}</small>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("")

        if st.button("Botu Başlat", type="primary", key="start_bot"):
            with st.spinner(f"{sim_ticker} için strateji analizi yapılıyor…"):
                try:
                    _eq_override = None  # intraday motorunun kendi equity serisi
                    if selected_strategy == "Beat the Market (Zarattini/Aziz)":
                        from intraday_strategy_engine import IntradayMomentumEngine
                        engine = IntradayMomentumEngine()
                        # Yahoo sınırı: 1 dk veri en fazla 8 gün, 5 dk veri 60 gün.
                        # Strateji 14 günlük sigma ısınması istediği için 60 günlük 5 dk veri kullanılır.
                        with st.spinner("5 dakikalık intraday veriler çekiliyor (son 60 gün)…"):
                            df_sim = engine.fetch_intraday_data(sim_ticker, period="60d", interval="5m")
                            final_ticker_sim = sim_ticker
                        if df_sim is None or df_sim.empty:
                            st.error(f"'{sim_ticker}' için intraday veri bulunamadı. Bu strateji SPY, QQQ gibi "
                                     "likit ABD sembolleri için tasarlanmıştır.")
                            st.stop()
                    else:
                        # Göstergelerin (SMA200, 52 hafta) ısınması için seçilen dönemden uzun
                        # geçmiş çekilir, hesaplamadan sonra seçilen döneme kırpılır.
                        _warmup = {"6mo": "2y", "1y": "2y", "2y": "5y"}.get(sim_period, "2y")
                        _months = {"6mo": 6, "1y": 12, "2y": 24}.get(sim_period, 12)
                        df_full, final_ticker_sim = safe_fetch(sim_ticker, _warmup)
                        df_full = calculate_technical_indicators(df_full)
                        _start = df_full.index[-1] - pd.DateOffset(months=_months)
                        df_sim = df_full[df_full.index > _start]
                        # Sadece stratejilerin kullandığı sütunlarda NaN olan satırlar atılır
                        _needed = ['Close', 'RSI', 'MACD', 'MACD_Signal', 'ADX', 'Plus_DI', 'Minus_DI',
                                   'SMA_200', 'BB_Lower', 'BB_Middle', 'Williams_R', 'Volume_Ratio', 'VWAP']
                        df_sim = df_sim.dropna(subset=[c for c in _needed if c in df_sim.columns])

                    if df_sim.empty:
                        st.error("Bu sembolün geçmişi göstergeleri hesaplamak için yetersiz "
                                 "(SMA200 için en az ~200 işlem günü gerekir). Daha eski bir sembol deneyin.")
                        st.stop()
                        
                    market_type = detect_market_type(final_ticker_sim)

                    # ── YZ Otomatik Strateji Seçimi ──────────────────────────
                    if strategy_mode == "YZ Otomatik Seçsin":
                        last = df_sim.iloc[-1]
                        adx_val  = last.get('ADX', 0)
                        rsi_val  = last.get('RSI', 50)
                        vol_r    = last.get('Volume_Ratio', 1)
                        bb_pos   = last.get('BB_Position', 0.5)
                        sma200   = last.get('SMA_200', last['Close'])
                        price    = last['Close']
                        wr_val   = last.get('Williams_R', -50)

                        # Piyasa rejimi tespiti
                        is_trending   = adx_val > 25
                        is_oversold   = rsi_val < 35
                        is_highvol    = vol_r > 1.5
                        above_sma200  = price > sma200
                        is_bb_low     = bb_pos < 0.2

                        # YZ karar mantığı
                        if is_trending and adx_val > 30:
                            auto_strategy = "Trend Takip (MACD+ADX)"
                            reason = f"ADX={adx_val:.1f} güçlü trend tespit edildi (>25)"
                        elif above_sma200 and wr_val < -80:
                            auto_strategy = "Güvenli Swing Trading"
                            reason = f"Fiyat SMA200 üstünde ve Williams %R={wr_val:.1f} aşırı satım"
                        elif is_oversold and is_bb_low:
                            auto_strategy = "Ortalamaya Dönüş (Bollinger+RSI)"
                            reason = f"RSI={rsi_val:.1f} aşırı satım + Bollinger alt bandı yakını"
                        elif is_highvol and market_type == 'crypto':
                            auto_strategy = "Agresif Day Trading"
                            reason = f"Kripto + yüksek hacim (Vol Ratio={vol_r:.1f}x)"
                        else:
                            auto_strategy = "Güvenli Swing Trading"
                            reason = "Belirsiz piyasa — en güvenli strateji seçildi"

                        selected_strategy = auto_strategy
                        st.success(f"YZ Kararı: **{auto_strategy}**")
                        st.caption(f"Sebep: {reason}")

                    st.markdown(f"#### ▶ Strateji: {selected_strategy}")

                    # ── Simülasyon Döngüsü (vektörleştirilmiş erişim) ──────────
                    balance  = float(initial_balance)
                    position = 0.0
                    trade_log   = []
                    equity_list = [balance]
                    commission  = 0.001  # %0.1

                    # ── Numpy dizilerine ön-çıkarma (DataFrame.iloc elimine) ──
                    import numpy as _np
                    _n_sim = len(df_sim)
                    _closes    = df_sim['Close'].values
                    _rsi_arr   = df_sim['RSI'].values if 'RSI' in df_sim.columns else _np.full(_n_sim, 50.0)
                    _macd_arr  = df_sim['MACD'].values if 'MACD' in df_sim.columns else _np.zeros(_n_sim)
                    _macd_s_arr= df_sim['MACD_Signal'].values if 'MACD_Signal' in df_sim.columns else _np.zeros(_n_sim)
                    _adx_arr   = df_sim['ADX'].values if 'ADX' in df_sim.columns else _np.zeros(_n_sim)
                    _pdi_arr   = df_sim['Plus_DI'].values if 'Plus_DI' in df_sim.columns else _np.zeros(_n_sim)
                    _mdi_arr   = df_sim['Minus_DI'].values if 'Minus_DI' in df_sim.columns else _np.zeros(_n_sim)
                    _sma200_arr= df_sim['SMA_200'].values if 'SMA_200' in df_sim.columns else _closes.copy()
                    _bbl_arr   = df_sim['BB_Lower'].values if 'BB_Lower' in df_sim.columns else _closes * 0.97
                    _bbm_arr   = df_sim['BB_Middle'].values if 'BB_Middle' in df_sim.columns else _closes.copy()
                    _wr_arr    = df_sim['Williams_R'].values if 'Williams_R' in df_sim.columns else _np.full(_n_sim, -50.0)
                    _vr_arr    = df_sim['Volume_Ratio'].values if 'Volume_Ratio' in df_sim.columns else _np.ones(_n_sim)
                    _vwap_arr  = df_sim['VWAP'].values if 'VWAP' in df_sim.columns else _closes.copy()
                    _sim_dates = df_sim.index

                    for i in range(1, _n_sim - 1):
                        cp = _closes[i]

                        rsi     = _rsi_arr[i]
                        macd    = _macd_arr[i]
                        macd_s  = _macd_s_arr[i]
                        adx_v   = _adx_arr[i]
                        plus_di = _pdi_arr[i]
                        minus_di= _mdi_arr[i]
                        sma200  = _sma200_arr[i]
                        bb_low  = _bbl_arr[i]
                        bb_mid  = _bbm_arr[i]
                        wr      = _wr_arr[i]
                        vol_r   = _vr_arr[i]
                        vwap    = _vwap_arr[i]

                        prev_macd   = _macd_arr[i - 1]
                        prev_macd_s = _macd_s_arr[i - 1]

                        buy_cond  = False
                        sell_cond = False

                        if selected_strategy == "Agresif Day Trading":
                            # RSI(5) yerine RSI(14) kullanıyoruz (mevcut indikatörden)
                            # Giriş: RSI aşırı satımdan çıkıyor + MACD bullish + yüksek hacim
                            buy_cond  = (rsi < 32 and
                                        macd > macd_s and
                                        prev_macd <= prev_macd_s and
                                        vol_r > 1.5)
                            sell_cond = (rsi > 75 or
                                        (macd < macd_s and prev_macd >= prev_macd_s))

                        elif selected_strategy == "Güvenli Swing Trading":
                            # Williams %R: < -80 giriş, > -25 çıkış + SMA200 filtresi
                            buy_cond  = (cp > sma200 and wr < -80)
                            sell_cond = (wr > -25 or cp < sma200)

                        elif selected_strategy == "Trend Takip (MACD+ADX)":
                            # MACD sıfır üstünde + ADX > 25 + +DI > -DI
                            buy_cond  = (macd > macd_s and
                                        macd > 0 and
                                        adx_v > 25 and
                                        plus_di > minus_di)
                            sell_cond = ((macd < macd_s and prev_macd >= prev_macd_s) or
                                        adx_v < 20)

                        elif selected_strategy == "Beat the Market (Zarattini/Aziz)":
                            # Bu strateji kendi motoruyla (intraday_strategy_engine) çalışır
                            # Bu yüzden döngü yerine doğrudan motoru çağırıp sonuçları alıyoruz
                            res, err = engine.run_backtest(df_sim, initial_balance=balance, commission=commission)
                            if err:
                                st.error(err)
                                st.stop()
                            
                            # Log ve Equity'yi senkronize et (motorun kendi zaman indeksiyle)
                            trade_log = res["trade_log"]
                            _eq_override = res["equity_curve"]
                            equity_list = _eq_override.tolist()
                            balance = res["final_balance"]
                            
                            # Döngüden çık (motor tüm süreci yönetti)
                            break

                        # İşlem uygula
                        if buy_cond and position == 0 and balance > 0:
                            shares   = balance / (cp * (1 + commission))
                            position = shares
                            balance  = 0.0
                            
                            tarih_str = _sim_dates[i].strftime("%d.%m.%Y")
                            trade_log.append({
                                "Tarih": tarih_str,
                                "İşlem": "AL",
                                "Fiyat": f"{cp:.4f}",
                                "Hisse": f"{shares:.4f}",
                                "Bakiye": "Pozisyonda"
                            })


                        elif sell_cond and position > 0:
                            proceeds = position * cp * (1 - commission)
                            balance  = proceeds
                            position = 0.0
                            
                            tarih_str = _sim_dates[i].strftime("%d.%m.%Y")
                            trade_log.append({
                                "Tarih": tarih_str,
                                "İşlem": "SAT",
                                "Fiyat": f"{cp:.4f}",
                                "Hisse": "-",
                                "Bakiye": f"{proceeds:,.2f} {_bot_ccy}"
                            })


                        equity_list.append(balance + position * cp)

                    # Dönem sonu açık pozisyonu kapat
                    final_price = df_sim['Close'].iloc[-1]
                    if position > 0:
                        proceeds = position * final_price * (1 - commission)
                        balance  = proceeds
                        trade_log.append({
                            "Tarih": df_sim.index[-1].strftime("%d.%m.%Y"),
                            "İşlem": "OTOMATİK KAPANIŞ",
                            "Fiyat": f"{final_price:.4f}",
                            "Hisse": "-",
                            "Bakiye": f"{proceeds:,.2f} {_bot_ccy}"
                        })

                    profit_pct  = (balance - initial_balance) / initial_balance * 100
                    # Al-tut, stratejinin işleme başlayabildiği ilk bardan ölçülür (gün içi motor 14 gün ısınır)
                    bah_close   = df_sim['Close'] if _eq_override is None else df_sim['Close'].loc[_eq_override.index[0]:]
                    bah_return  = (bah_close.iloc[-1] / bah_close.iloc[0] - 1) * 100
                    alfa        = profit_pct - bah_return
                    n_trades    = len([t for t in trade_log if "AL" in t["İşlem"] or "GİRİŞ" in t["İşlem"]])

                    # Equity eğrisi için index
                    if _eq_override is not None:
                        eq_series = _eq_override
                    else:
                        eq_index = df_sim.index[:len(equity_list)]
                        eq_series = pd.Series(equity_list[:len(eq_index)], index=eq_index)

                    # Max drawdown
                    roll_max  = eq_series.cummax()
                    drawdown  = (eq_series - roll_max) / roll_max * 100
                    max_dd    = drawdown.min()

                    # ── Sonuç Gösterimi ───────────────────────────────────────
                    st.success("Simülasyon tamamlandı!")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Son Bakiye", f"{balance:,.0f} {_bot_ccy}", f"{profit_pct:+.1f}%")
                    m2.metric("Buy & Hold Getiri", f"%{bah_return:+.1f}")
                    m3.metric("Alfa (Strateji − B&H)", f"%{alfa:+.1f}")
                    m4.metric("Max Drawdown", f"%{max_dd:.1f}")

                    c2_1, c2_2 = st.columns(2)
                    c2_1.metric("Toplam İşlem Sayısı", n_trades)
                    c2_2.metric("Başlangıç Sermaye", f"{initial_balance:,.0f} {_bot_ccy}")

                    # Equity eğrisi grafiği
                    import plotly.graph_objects as go
                    fig_eq = go.Figure()
                    fig_eq.add_trace(go.Scatter(
                        x=eq_series.index, y=eq_series.values,
                        mode='lines', name='Strateji',
                        line=dict(color='#D9A441', width=2)
                    ))
                    # Buy & Hold referans çizgisi
                    bah_vals = bah_close / bah_close.iloc[0] * initial_balance
                    fig_eq.add_trace(go.Scatter(
                        x=bah_vals.index, y=bah_vals.values,
                        mode='lines', name='Buy & Hold',
                        line=dict(color='#888', width=1, dash='dash')
                    ))
                    fig_eq.update_layout(
                        title=f"{final_ticker_sim} — {selected_strategy}",
                        xaxis_title="Tarih", yaxis_title=f"Portföy Değeri ({_bot_ccy})",
                        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                        font=dict(color="#D1D4DC"),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02),
                        height=350
                    )
                    show_fig(fig_eq)

                    # İşlem defteri
                    with st.expander("Detaylı İşlem Defteri", expanded=False):
                        if trade_log:
                            st.dataframe(pd.DataFrame(trade_log), width="stretch")
                        else:
                            st.warning("Bu dönemde hiç işlem sinyali üretilmedi.")

                    # ── Quantstats Tarzı Detaylı Rapor ───────────────────────
                    with st.expander("Detaylı Performans Raporu", expanded=False):
                        try:
                            eq_s  = eq_series.dropna()
                            if _eq_override is not None:
                                # Intraday seriyi günlük kapanışa indir; yıllıklandırma günlük getiriyle yapılır
                                eq_s = eq_s.resample("D").last().dropna()
                            rets  = eq_s.pct_change().dropna()
                            if len(rets) > 5:
                                import plotly.graph_objects as go

                                # Aylık getiri tablosu
                                st.markdown("##### Aylık Getiri Tablosu (%)")
                                show_monthly_table(rets)

                                # Gelişmiş metrikler
                                _pm = performance_metrics(eq_s, currency_label(final_ticker_sim))
                                ann_ret, sharpe, sortino = _pm["ann_ret"], _pm["sharpe"], _pm["sortino"]
                                dd_s, max_dd, calmar, win_rate = (_pm["drawdown"], _pm["max_dd"], _pm["calmar"],
                                                                  _pm["win_rate"])
                                best_day = rets.max() * 100
                                worst_day= rets.min() * 100

                                st.markdown("##### Gelişmiş Risk Metrikleri")
                                rm1, rm2, rm3, rm4 = st.columns(4)
                                rm1.metric("Yıllık Getiri",  f"%{ann_ret*100:.1f}")
                                rm2.metric("Sharpe Oranı",   f"{sharpe:.2f}",  help="Faizin üstündeki getirinin oynaklığa oranı. Sıfırın altı: para faizde dursaydı daha iyiydi.")
                                rm3.metric("Sortino Oranı",  f"{sortino:.2f}", help="Sadece negatif volatilite bazlı risk")
                                rm4.metric("Calmar Oranı",   f"{calmar:.2f}",  help="Yıllık getiri / Max Drawdown")

                                rm5, rm6, rm7, rm8 = st.columns(4)
                                rm5.metric("Max Drawdown",   f"%{max_dd:.1f}")
                                rm6.metric("Kazanma Günü",   f"%{win_rate:.1f}")
                                rm7.metric("En İyi Gün",     f"%{best_day:.2f}")
                                rm8.metric("En Kötü Gün",    f"%{worst_day:.2f}")

                                # Drawdown grafiği
                                fig_dd = go.Figure()
                                fig_dd.add_trace(go.Scatter(
                                    x=dd_s.index, y=dd_s.values,
                                    fill="tozeroy", mode="lines",
                                    line=dict(color="#EF5350", width=1),
                                    fillcolor="rgba(231,76,60,0.2)",
                                    name="Drawdown"
                                ))
                                fig_dd.update_layout(
                                    title="Drawdown Eğrisi (%)", xaxis_title="Tarih", yaxis_title="DD %",
                                    paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                                    font=dict(color="#D1D4DC"), height=220
                                )
                                show_fig(fig_dd)
                        except Exception as qe:
                            st.warning(f"Rapor üretilemedi: {qe}")

                except Exception as e:
                    st.error(f"Bot Hatası: {e}")
                    import traceback
                    st.code(traceback.format_exc())

    with bt_tab2:
        st.subheader("CCXT ile Gerçek Zamanlı Kripto Piyasa Monitörü")
        st.markdown("Dünyadaki kripto piyasasını **CCXT kütüphanesi** ile Binance motorundan saniyelik sıfır gecikmeyle (Live) çeker.")
        try:
            import ccxt
            exchange = ccxt.binance({'enableRateLimit': True})

            crypto_ticker = st.text_input("Kripto Çifti (Örn: BTC/USDT, ETH/USDT, XRP/USDT)", "BTC/USDT", key="crypto_ticker").upper()

            if st.button("Miktarı ve Defteri Canlı Çek", type="primary"):
                with st.spinner(f"Binance üzerinden {crypto_ticker} defteri ve anlık tick'i alınıyor…"):
                    ticker   = exchange.fetch_ticker(crypto_ticker)
                    order_book = exchange.fetch_order_book(crypto_ticker, limit=7)

                    cc1, cc2, cc3 = st.columns(3)
                    cc1.metric("Anlık Fiyat (CCXT Live)", f"${ticker['last']}")
                    cc2.metric("24s Fiyat Değişimi", f"%{ticker['percentage']:.2f}")
                    cc3.metric("24s Hacim", f"{ticker['baseVolume']:,.2f} {crypto_ticker.split('/')[0]}")

                    st.divider()
                    st.subheader("Binance Canlı Sipariş Defteri (Order Book)")
                    o1, o2 = st.columns(2)
                    with o1:
                        st.markdown("##### Bekleyen Alış Emirleri (Bids)")
                        for bid in order_book['bids']:
                            st.success(f"Fiyat: **${bid[0]:.4f}** | Miktar: {bid[1]:.4f}")
                    with o2:
                        st.markdown("##### Bekleyen Satış Emirleri (Asks)")
                        for ask in order_book['asks']:
                            st.error(f"Fiyat: **${ask[0]:.4f}** | Miktar: {ask[1]:.4f}")

                    st.info("**Gelişmiş Fikir:** CCXT kütüphanesi sisteme entegre edildiği için ilerleyen aşamada kendi API Anahtarlarınızı girerek, yandaki simülasyon botunun ürettiği Al/Sat kararlarını burası üzerinden doğrudan Binance hesabınıza gönderen otomatik bir tüccar (trader) oluşturabilirsiniz!")

        except ImportError:
            st.error("ccxt kütüphanesi bulunamadı! Lütfen sistemi 'BASLAT.bat' üzerinden tekrar başlattığınızdan emin olun.")
        except Exception as e:
            st.error(f"CCXT Bağlantı Hatası: Borsa geçici olarak yanıt vermiyor olabilir veya sembol yanlış. Detay: {str(e)}")

elif mode == "Quant-AI Sinyal Motoru":


    st.header("Quant-AI Sinyal Motoru")
    st.markdown(
        """Akademik yöntemler **(Kakushadze & Serur – 151 Trading Strategies)** üzerine inşa edilmiş 
        12 kantitatif strateji modülü paralel olarak hesaplanır ve tek bir **konsensüs sinyal**e dönüştürülür.
        Sezgiye değil **matematiksel modellere** dayanır."""
    )

    # ── Sidebar controls ───────────────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.subheader("Analiz Parametreleri")
    qai_ticker = st.sidebar.text_input(
        "Hisse / Kripto Sembolü", "AAPL",
        help="Örn: AAPL, BTC-USD, THYAO, SPY",
        key="qai_ticker"
    ).upper()
    qai_sentiment_toggle = st.sidebar.toggle(
        "FinBERT Haber Duygusu (yavaş)", value=False,
        help="Açık iken gerçek haber analizi yapılır. Kapalı iken nötr kabul edilir."
    )
    qai_btn = st.sidebar.button("Sinyal Üret", type="primary", key="qai_analyze_btn")

    if qai_btn:
        st.session_state["qai_run"] = True
        st.session_state["qai_active_ticker"] = qai_ticker

    if st.session_state.get("qai_run", False):
        _ticker = st.session_state.get("qai_active_ticker", qai_ticker)

        try:
            from quant_ai_engine import run_quant_ai_analysis
            import json

            # ── Data loading ────────────────────────────────────────────
            with st.spinner(f"{_ticker} için piyasa verisi yükleniyor…"):
                _df, _final_ticker = safe_fetch(_ticker, "2y")
                _df = calculate_technical_indicators(_df)

            # ── Sentiment (optional) ────────────────────────────────────
            _sentiment_score = 0.0
            if qai_sentiment_toggle:
                with st.spinner("FinBERT haber analizi yapılıyor…"):
                    try:
                        _sentiment_score, _ = get_finbert_sentiment(_final_ticker)
                    except RuntimeError as _news_err:
                        _sentiment_score = None
                        st.warning(f"{_news_err}")
                if _sentiment_score is None:
                    st.warning("Haber duygusu alınamadı; bu oy sayıma nötr olarak girdi.")
                    _sentiment_score = 0.0

            # ── Run engine ──────────────────────────────────────────────
            with st.spinner("12 strateji modülü hesaplanıyor…"):
                result = run_quant_ai_analysis(_df, _sentiment_score)

            _signal     = result["consensus_signal"]
            _conf       = result["confidence_score"]
            _regime     = result["market_regime"]
            _primary    = result["primary_strategy_triggered"]
            _summary    = result["analysis_summary"]
            _breakdown  = result["strategy_breakdown"]
            _risk       = result["risk_management"]
            _detail     = result.get("_detail", {})
            _votes      = _detail.get("votes", {})
            _price      = _detail.get("current_price", float(_df["Close"].iloc[-1]))

            # ═══════════════════════════════════════════════════════════
            # 1. CONSENSUS SIGNAL BADGE
            # ═══════════════════════════════════════════════════════════
            badge_class = {"BUY": "quant-buy", "SELL": "quant-sell", "HOLD": "quant-hold"}.get(_signal, "quant-hold")
            badge_tr    = {"BUY": "AL", "SELL": "SAT", "HOLD": "BEKLE"}.get(_signal, "BEKLE")

            st.markdown(f"""
            <div class='quant-badge {badge_class}'>
                {badge_tr}&nbsp;({_signal})
            </div>
            <p style='text-align:center;color:#8B93A1;font-size:0.85rem;margin-top:4px;'>
                Analiz edilen sembol: <strong style='color:#D1D4DC'>{esc(_final_ticker)}</strong> &nbsp;|&nbsp;
                Güncel fiyat: <strong style='color:#D1D4DC'>{_price:,.4f}</strong>
            </p>
            """, unsafe_allow_html=True)
            st.warning(olcum_notu(QUANT, detect_market_type(_final_ticker)))
            if _signal != "HOLD":
                _gain = abs(_risk["suggested_take_profit"] - _price)
                _loss = abs(_price - _risk["suggested_stop_loss"])
                _rr_note = (f" Ayrıca bu planda hedefe uzaklık ({_gain:,.2f}) stopa uzaklıktan ({_loss:,.2f}) küçük: "
                            "bir kayıp, birden çok kazancı siler." if _gain < _loss else "")
                st.error("**Gerçek para için uygun değil.** Bu sinyal geçmiş ölçümlerde rastgele zamanlamadan "
                         "ayırt edilemedi." + _rr_note)

            st.markdown("---")

            # ═══════════════════════════════════════════════════════════
            # 2. TOP METRICS ROW
            # ═══════════════════════════════════════════════════════════
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Uzlaşı Skoru",    f"%{_conf}",
                      help="Stratejilerin kaçının aynı yönde oy verdiğini gösterir; olasılık değildir. "
                           "Stratejiler aynı fiyat verisinden türediği için uzlaşı olduğundan güçlü görünebilir.")
            m2.metric("Piyasa Rejimi",   _regime)
            m3.metric("Birincil Strateji", _primary[:32] + ("..." if len(_primary) > 32 else ""))
            m4.metric("Haber Duygusu",   _breakdown["sentiment"])

            # Confidence bar
            bar_color = "#26A69A" if _signal == "BUY" else "#EF5350" if _signal == "SELL" else "#8B93A1"
            st.markdown(f"""
            <div style='background:#161A22;border-radius:8px;padding:4px 8px;margin-bottom:6px;'>
                <div style='font-size:0.72rem;color:#8B93A1;'>UZLAŞI SKORU (OLASILIK DEĞİLDİR)</div>
                <div style='background:#262B36;border-radius:6px;height:18px;overflow:hidden;'>
                    <div style='background:{bar_color};width:{_conf}%;height:100%;border-radius:6px;
                                transition:width 1s ease;display:flex;align-items:center;
                                padding-left:8px;font-size:0.72rem;color:#fff;font-weight:700;'>
                        {_conf}%
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.info(f"**Analiz Özeti:** {_summary}")
            st.divider()

            # ═══════════════════════════════════════════════════════════
            # 3. STRATEGY BREAKDOWN  (5 modules)
            # ═══════════════════════════════════════════════════════════
            st.subheader("Strateji Modülü Döküm Paneli")
            st.caption("Her modül bağımsız akademik formülle hesaplanır, ardından birleştirilir.")

            # Helper to render vote badge
            def _vote_badge(v):
                if v > 0:  return "<span class='vote-bull'>▲ YUKARI</span>"
                if v < 0:  return "<span class='vote-bear'>▼ AŞAĞI</span>"
                return "<span class='vote-neut'>━ NÖTR</span>"

            _mom_d   = _detail.get("momentum", {})
            _ma_d    = _detail.get("moving_avg", {})
            _pivot_d = _detail.get("pivot", {})
            _don_d   = _detail.get("donchian", {})
            _sent_d  = _detail.get("sentiment", {})

            # --- Row 1: Momentum + MA ---
            col_s1, col_s2 = st.columns(2)

            with col_s1:
                st.markdown(f"""
                <div class='quant-card'>
                    <div class='quant-label'>§3.1 — Fiyat Momentumu</div>
                    <div class='quant-value' style='margin:6px 0;'>{int(_votes.get('momentum', 0) or 0):+d} oy &nbsp;&nbsp;{_vote_badge(_votes.get('momentum',0))}</div>
                    <table style='width:100%;font-size:0.82rem;color:#A3AAB8;'>
                        <tr><td>Kümülatif Getiri</td><td align='right'><b>%{_mom_d.get('cumulative_return_pct', 0):+.2f}</b></td></tr>
                        <tr><td>Risk-Adj. Getiri</td><td align='right'><b>{_mom_d.get('risk_adjusted_return', 0):+.3f}</b></td></tr>
                        <tr><td>Aylık Volatilite</td><td align='right'><b>%{_mom_d.get('monthly_volatility_pct', 0):.2f}</b></td></tr>
                        <tr><td>Formasyon Periyodu</td><td align='right'>{_mom_d.get('formation_months', 12)} ay</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

            with col_s2:
                st.markdown(f"""
                <div class='quant-card'>
                    <div class='quant-label'>§3.12/3.13 — İkili & Üçlü Hareketli Ortalama</div>
                    <div class='quant-value' style='margin:6px 0;'>{int(_votes.get('moving_avg', 0) or 0):+d} oy &nbsp;&nbsp;{_vote_badge(_votes.get('moving_avg',0))}</div>
                    <table style='width:100%;font-size:0.82rem;color:#A3AAB8;'>
                        <tr><td>SMA-5</td>  <td align='right'><b>{_ma_d.get('sma5', 0):.4f}</b></td></tr>
                        <tr><td>SMA-20</td> <td align='right'><b>{_ma_d.get('sma20', 0):.4f}</b></td></tr>
                        <tr><td>SMA-50</td> <td align='right'><b>{_ma_d.get('sma50', 0):.4f}</b></td></tr>
                        <tr><td>İkili MA Cross</td><td align='right'>{_ma_d.get('two_ma_crossover','—')}</td></tr>
                        <tr><td>Üçlü MA Hizalama</td><td align='right'>{_ma_d.get('three_ma_alignment','—')}</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

            # --- Row 2: Pivot + Donchian ---
            col_s3, col_s4 = st.columns(2)

            with col_s3:
                st.markdown(f"""
                <div class='quant-card'>
                    <div class='quant-label'>§3.14 — Pivot Destek &amp; Direnç</div>
                    <div class='quant-value' style='margin:6px 0;'>{int(_votes.get('pivot', 0) or 0):+d} oy &nbsp;&nbsp;{_vote_badge(_votes.get('pivot',0))}</div>
                    <table style='width:100%;font-size:0.82rem;color:#A3AAB8;'>
                        <tr><td>Pivot Merkez (C)</td><td align='right'><b>{_pivot_d.get('pivot_centre', 0):.4f}</b></td></tr>
                        <tr><td>Direnç (R)</td>      <td align='right'><b style='color:#EF5350'>{_pivot_d.get('resistance', 0):.4f}</b></td></tr>
                        <tr><td>Destek (S)</td>      <td align='right'><b style='color:#26A69A'>{_pivot_d.get('support', 0):.4f}</b></td></tr>
                        <tr><td>Bar Genişliği</td>   <td align='right'>%{_pivot_d.get('band_pct', 0):.2f}</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

            with col_s4:
                st.markdown(f"""
                <div class='quant-card'>
                    <div class='quant-label'>§3.15 — Donchian Kanal Kırılımı</div>
                    <div class='quant-value' style='margin:6px 0;'>{int(_votes.get('donchian', 0) or 0):+d} oy &nbsp;&nbsp;{_vote_badge(_votes.get('donchian',0))}</div>
                    <table style='width:100%;font-size:0.82rem;color:#A3AAB8;'>
                        <tr><td>Üst Bant (B_up)</td>    <td align='right'><b style='color:#EF5350'>{_don_d.get('donchian_upper', 0):.4f}</b></td></tr>
                        <tr><td>Alt Bant (B_down)</td>  <td align='right'><b style='color:#26A69A'>{_don_d.get('donchian_lower', 0):.4f}</b></td></tr>
                        <tr><td>Kanal Genişliği</td>    <td align='right'>%{_don_d.get('channel_width_pct', 0):.2f}</td></tr>
                        <tr><td>Fiyat Konumu</td>       <td align='right'>%{_don_d.get('price_position_pct', 50):.1f} (kanalda)</td></tr>
                        <tr><td>Periyot</td>            <td align='right'>{_don_d.get('channel_period', 20)} gün</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

            # --- Row 3: Sentiment full width ---
            st.markdown(f"""
            <div class='quant-card'>
                <div class='quant-label'>§18.3 — Naïve Bayes Haber Duygusu (FinBERT NLP)</div>
                <div class='quant-value' style='margin:6px 0;'>{int(_votes.get('sentiment', 0) or 0):+d} oy &nbsp;&nbsp;{_vote_badge(_votes.get('sentiment',0))}
                    &nbsp;&nbsp;<span style='color:#A3AAB8;font-size:0.9rem;font-weight:400;'>Ham Skor: {_sent_d.get('raw_score', 0):+.4f}</span>
                </div>
                <div style='font-size:0.88rem;color:#8B93A1;'>
                    FinBERT (ProsusAI/finbert) ile analiz edilen güncel haber başlıklarının duygu ağırlıklı ortalaması.
                    {'Duygu analizi bu çalışmada devre dışı bırakıldı (sidebar geçişi ile açın).' if not qai_sentiment_toggle else f'Tespit edilen duygu: <strong style="color:#D1D4DC">{_sent_d.get("label")}</strong>'}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.divider()

            # ═══════════════════════════════════════════════════════════
            # 4. VOTE SCOREBOARD
            # ═══════════════════════════════════════════════════════════
            st.subheader("Oy Sayım Tablosu")
            _tb = _votes.get("total_bull", 0)
            _ts = _votes.get("total_bear", 0)
            _tn = _votes.get("total_neutral", 0)
            _total_strategies = _tb + _ts + _tn  # dinamik toplam (şu an 12)

            vc1, vc2, vc3 = st.columns(3)
            vc1.metric("Yükseliş Oyu", f"{_tb} / {_total_strategies}")
            vc2.metric("Düşüş Oyu",   f"{_ts} / {_total_strategies}")
            vc3.metric("Nötr Oy",      f"{_tn} / {_total_strategies}")

            # Visual scoreboard table
            _strategy_rows = [
                ("Price Momentum",        "§3.1",      _votes.get("momentum", 0)),
                ("İkili Hareketli Ort.",  "§3.12",     _votes.get("moving_avg", 0)),
                ("Pivot Destek/Direnç",   "§3.14",     _votes.get("pivot", 0)),
                ("Donchian Kanal",        "§3.15",     _votes.get("donchian", 0)),
                ("Haber Duygusu NLP",     "§18.3",     _votes.get("sentiment", 0)),
                ("ASO Duygu Osc.",        "ASO",       _votes.get("aso", 0)),
                ("Bollinger + RSI",       "BB+RSI",    _votes.get("bb_rsi", 0)),
                ("MACD + EMA",            "Freqtrade", _votes.get("macd_ema", 0)),
                ("Adaptive MACD v2.4",   "MACD-v2.4", _votes.get("macd_v24", 0)),
                ("StochRSI v2.4",         "StRSI-v2.4",_votes.get("stochrsi_v24", 0)),
                ("WaveTrend v5.0 PRO",    "WT-v5.0",   _votes.get("wavetrend", 0)),
                ("Bollinger Hunter v5.7", "BBH-v5.7",  _votes.get("bbhunter", 0)),
            ]
            _arrows = {1: "▲ Yukarı", -1: "▼ Aşağı", 0: "━ Nötr"}
            _colors = {1: "#26A69A",  -1: "#EF5350",  0: "#8B93A1"}

            table_html = "<table style='width:100%;border-collapse:collapse;'>"
            table_html += "<tr style='border-bottom:1px solid #262B36;'><th style='text-align:left;color:#8B93A1;padding:6px;'>Strateji</th><th style='color:#8B93A1;'>Referans</th><th style='color:#8B93A1;'>Sinyal</th></tr>"
            for name, ref, vote in _strategy_rows:
                color = _colors[vote]
                label = _arrows[vote]
                table_html += (f"<tr style='border-bottom:1px solid #161A22;'>"
                               f"<td style='padding:7px 6px;color:#D1D4DC;'>{name}</td>"
                               f"<td style='text-align:center;color:#8B93A1;font-size:0.8rem;'>{ref}</td>"
                               f"<td style='text-align:center;color:{color};font-weight:700;'>{label}</td></tr>")
            table_html += "</table>"
            st.markdown(table_html, unsafe_allow_html=True)

            st.divider()

            # ═══════════════════════════════════════════════════════════
            # 5. RISK MANAGEMENT PANEL
            # ═══════════════════════════════════════════════════════════
            st.subheader("Risk Yönetimi Paneli")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Stop-Loss",     f"{_risk['suggested_stop_loss']:,.4f}")
            r2.metric("Take-Profit",   f"{_risk['suggested_take_profit']:,.4f}")
            r3.metric("Risk/Ödül",     _risk["risk_reward_ratio"])
            r4.metric("Risk Seviyesi", _risk["risk_level"])

            # Contextual ATR note
            _atr_pct = _detail.get("atr_pct", 0)
            if _atr_pct > 3.0:
                st.error(f"Piyasa **çok oynak** (ATR = %{_atr_pct:.2f}). Stop-Loss seviyeleri slipaj riskine karşı geniş tutulmuştur.")
            elif _atr_pct > 1.5:
                st.warning(f"Orta oynaklık (ATR = %{_atr_pct:.2f}). Pozisyon büyüklüğünüzü buna göre sınırlayın.")
            else:
                st.success(f"Düşük oynaklık (ATR = %{_atr_pct:.2f}). Stop-Loss seviyelerine güvenle yaklaşılabilir.")

            st.divider()

            # ═══════════════════════════════════════════════════════════
            # 6. RAW JSON OUTPUT (developer panel)
            # ═══════════════════════════════════════════════════════════
            import json as _json
            with st.expander("Ham JSON Çıktısı (Geliştiriciler İçin)"):
                _export = {k: v for k, v in result.items() if k != "_detail"}
                st.code(_json.dumps(_export, indent=2, ensure_ascii=False), language="json")

        except Exception as _e:
            st.error(f"Quant-AI Motor Hatası: {str(_e)}")
            import traceback
            st.code(traceback.format_exc())

# ══════════════════════════════════════════════════════════════════════════════
#  BACKTEST SİMÜLATÖRÜ
# quant_ai_engine sinyallerini geçmiş veri üzerinde simüle eder
# Look-ahead bias yok | Komisyon dahil | Equity Curve görselleştirme
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "Backtest Simülatörü":


    st.header("Backtest Simülatörü")
    st.markdown(
        """Quant-AI Sinyal Motoru'nun **kendisini** geçmişteki her gün için, yalnızca o güne kadarki veriyle
        çalıştırır: 12 strateji, en az **6/12 oy** ile AL/SAT. Sinyal t günü kapanışından üretilir, işlem t+1
        gününün **açılış fiyatından** gerçekleşir; komisyon ve ATR tabanlı kayma her alım ve satımda ayrı uygulanır.
        Tek fark: geçmişe dönük haber toplanamadığı için haber duygusu oyu nötrdür."""
    )

    # ── Sidebar: Backtest Parametreleri ──────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.subheader("Backtest Parametreleri")

    bt_ticker = st.sidebar.text_input(
        "Hisse / Kripto Sembolü", "AAPL",
        help="Örn: AAPL, BTC-USD, THYAO.IS, SPY",
        key="bt_ticker_input"
    ).upper()

    bt_period = st.sidebar.selectbox(
        "Test Periyodu",
        options=["6mo", "1y", "2y"],
        index=1,
        format_func=lambda x: {"6mo": "Son 6 Ay", "1y": "Son 1 Yıl", "2y": "Son 2 Yıl"}[x],
        key="bt_period_select"
    )

    bt_capital = st.sidebar.number_input(
        "Başlangıç Sermayesi",
        min_value=100.0, max_value=10_000_000.0,
        value=10_000.0, step=1000.0,
        format="%.2f",
        key="bt_capital_input"
    )

    bt_commission = st.sidebar.slider(
        "İşlem Komisyonu (%)",
        min_value=0.0, max_value=0.5,
        value=0.1, step=0.05,
        help="Her alım VE satım işlemi için ayrı ayrı uygulanır.",
        key="bt_comm_slider"
    )

    bt_slippage_factor = st.sidebar.slider(
        "Dinamik Slippage Çarpanı (ATR)",
        min_value=0.0, max_value=1.0,
        value=0.10, step=0.05,
        help="ATR_Pct * Çarpan oranında dolum fiyatı kaydırılır. 0 = Kayma yok.",
        key="bt_slip_factor_slider"
    )

    bt_start_btn = st.sidebar.button(
        "Backtest'i Başlat", type="primary", key="bt_start_btn"
    )

    if bt_start_btn:
        st.session_state["bt_run"]    = True
        st.session_state["bt_params"] = {
            "ticker"    : bt_ticker,
            "period"    : bt_period,
            "capital"   : bt_capital,
            "commission": bt_commission / 100.0,   # % → ondalık
            "slippage_factor": bt_slippage_factor,
        }

    # ── Çalıştırma Bloğu ─────────────────────────────────────────────────────
    if st.session_state.get("bt_run", False):
        params  = st.session_state.get("bt_params", {})
        _ticker = params.get("ticker", bt_ticker)
        _period = params.get("period", bt_period)
        _cap    = params.get("capital", bt_capital)
        _comm   = params.get("commission", bt_commission / 100.0)
        _slip_factor = params.get("slippage_factor", 0.10)

        try:
            from backtest_engine import BacktestEngine

            # Aşamalı progress bar
            prog = st.progress(0, text="Piyasa verisi indiriliyor…")

            # Momentum 13 ay geriye baktığı için test döneminden öncesi de indirilir
            with st.spinner(f"{_ticker} için {_period} veri çekiliyor…"):
                _bt_df, _bt_ticker = safe_fetch(_ticker, "5y")
                _bt_df = calculate_technical_indicators(_bt_df)
            _bt_ccy = currency_label(_bt_ticker)
            _bt_start = _bt_df.index[-1] - pd.DateOffset(months={"6mo": 6, "1y": 12, "2y": 24}[_period])
            prog.progress(20, text="Canlı sinyal motoru geçmiş günlerde çalıştırılıyor…")

            engine = BacktestEngine(
                df=_bt_df,
                initial_capital=_cap,
                commission_pct=_comm,
                slippage_factor=_slip_factor,
                start=_bt_start,
                progress=lambda r: prog.progress(20 + int(r * 75),
                                                 text="Canlı sinyal motoru geçmiş günlerde çalıştırılıyor…"),
            )
            bt_result = engine.run()
            prog.progress(100, text="Backtest tamamlandı!")
            prog.empty()

            # ── Sonuçları aç ──────────────────────────────────────────────────
            _eq       = bt_result['equity_curve']
            _ret      = bt_result['total_return_pct']
            _hit      = bt_result['hit_rate_pct']
            _dd       = bt_result['max_drawdown_pct']
            _sharpe   = bt_result['sharpe_ratio']
            _sortino  = bt_result['sortino_ratio']
            _trades   = bt_result['total_trades']
            _final    = bt_result['final_capital']
            _bnh      = bt_result['buy_and_hold_pct']
            _log      = bt_result['trade_log']
            _sig_df   = bt_result['signals_df']
            _period_label = {"6mo": "6 Ay", "1y": "1 Yıl", "2y": "2 Yıl"}.get(_period, _period)

            # Aynı para faizde dursaydı; ikinci seri, stratejinin boşta beklettiği nakde de faiz işletir
            _faiz = cash_returns(tuple(_eq.index[1:]), _bt_ccy)
            _faiz_ret = _nakit_ret = float('nan')
            if _faiz is not None:
                _faiz_ret = ((1 + _faiz).prod() - 1) * 100
                _g = _eq.pct_change().iloc[1:]
                _bosta = bt_result['idle_days'].values
                _nakit_ret = (np.prod((1 + _g.values) * np.where(_bosta, 1 + _faiz.values, 1.0)) - 1) * 100
            _faiz_txt = "" if np.isnan(_faiz_ret) else (
                f"&nbsp;|&nbsp; Faizde dursaydı: <b>{_faiz_ret:+.2f}%</b>")

            # ════════════════════════════════════════════════════════════════
            # BÖLÜM 1: BAŞLIK & ÖZET BADGE
            # ════════════════════════════════════════════════════════════════
            badge_color = "#26A69A" if _ret >= 0 else "#EF5350"
            vs_bnh_diff = round(_ret - _bnh, 2)
            vs_label    = f"+{vs_bnh_diff}%" if vs_bnh_diff >= 0 else f"{vs_bnh_diff}%"
            vs_color    = "#26A69A" if vs_bnh_diff >= 0 else "#EF5350"

            st.markdown(f"""
            <div class='hero' style='border-left-color:{badge_color}'>
                <div class='label'>Backtest Sonucu — {esc(_bt_ticker)} / {_period_label}</div>
                <div class='big' style='color:{badge_color}'>
                    Net Getiri: {_ret:+.2f}%
                </div>
                <div class='meta'>
                    Başlangıç: <b>{_cap:,.2f} {_bt_ccy}</b>
                    &nbsp;→&nbsp; Son Değer: <b style='color:{badge_color}'>{_final:,.2f} {_bt_ccy}</b>
                    &nbsp;|&nbsp; Al-Tut (Buy &amp; Hold): <b>{_bnh:+.2f}%</b>
                    &nbsp;|&nbsp; Quant-AI farkı: <b style='color:{vs_color}'>{vs_label}</b>
                    {_faiz_txt}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ════════════════════════════════════════════════════════════════
            # BÖLÜM 2: 4'LÜ METRİK KARTI SATIRI
            # ════════════════════════════════════════════════════════════════
            mc1, mc2, mc3, mc4 = st.columns(4)

            mc1.metric(
                "Son Sermaye",
                f"{_final:,.2f} {_bt_ccy}",
                f"{_ret:+.2f}%",
                delta_color="normal"
            )
            mc2.metric(
                "Kazanma Oranı (Hit Rate)",
                f"%{_hit:.1f}",
                f"{_trades} işlem",
                delta_color="off"
            )
            mc3.metric(
                "Max Drawdown",
                f"%{_dd:.2f}",
                delta_color="off"
            )
            mc4.metric(
                "Sharpe / Sortino",
                f"{_sharpe:.2f} / {_sortino:.2f}",
                delta_color="off"
            )

            # İkinci satır: Al-tut karşılaştırması
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Al-Tut Getirisi",   f"%{_bnh:+.2f}")
            rc2.metric("Quant-AI vs Al-Tut", f"%{vs_bnh_diff:+.2f}",
                       delta_color="normal")
            rc3.metric("Toplam Komisyon & Slippage", f"{(bt_result.get('total_slippage_cost', 0.0)):,.2f} {_bt_ccy}", f"Slippage Faktör: {_slip_factor}x ATR", delta_color="off")
            rc4.metric("Test Periyodu",     _period_label)

            # Üçüncü satır: şans testi ve (BIST için) USD bazında getiri
            _psr, _psr_bnh = bt_result.get('psr_pct', float('nan')), bt_result.get('psr_vs_bnh_pct', float('nan'))
            pc1, pc2, pc3, pc4 = st.columns(4)
            pc1.metric("Sharpe > 0 Olasılığı", "-" if np.isnan(_psr) else f"%{_psr:.0f}", delta_color="off",
                       help="Probabilistic Sharpe Ratio: getiri serisinin uzunluğu ve kuyruk riski hesaba "
                            "katıldığında stratejinin gerçekten kazandırıyor olma olasılığı. %95 altı şanstan "
                            "ayırt edilemez.")
            pc2.metric("Al-Tutu Geçme Olasılığı", "-" if np.isnan(_psr_bnh) else f"%{_psr_bnh:.0f}",
                       delta_color="off",
                       help="Aynı test, stratejinin günlük getirisi eksi al-tut getirisi üzerinde.")
            if _bt_ccy == "TL":
                _fx = usdtry_change(_eq.index[1], _eq.index[-1])
                if not np.isnan(_fx):
                    _ret_usd = ((1 + _ret / 100) / (1 + _fx) - 1) * 100
                    _bnh_usd = ((1 + _bnh / 100) / (1 + _fx) - 1) * 100
                    pc3.metric("Strateji (USD bazında)", f"%{_ret_usd:+.2f}", delta_color="off")
                    pc4.metric("Al-Tut (USD bazında)", f"%{_bnh_usd:+.2f}", delta_color="off",
                               help=f"Bu dönemde USD/TRY %{_fx*100:+.1f} değişti. Nakitte beklenen TL de değer kaybeder.")
            # Dördüncü satır: aynı para faizde dursaydı
            if not np.isnan(_faiz_ret):
                fc1, fc2, fc3, fc4 = st.columns(4)
                fc1.metric("Faizde Dursaydı", f"%{_faiz_ret:+.2f}", delta_color="off")
                fc2.metric("Quant-AI vs Faiz", f"%{_ret - _faiz_ret:+.2f}", delta_color="off")
                fc3.metric("Al-Tut vs Faiz", f"%{_bnh - _faiz_ret:+.2f}", delta_color="off")
                fc4.metric("Quant-AI + Nakit Faizi", f"%{_nakit_ret:+.2f}", delta_color="off",
                           help="Strateji hissede olmadığı günlerde parayı faizde tutsaydı elde edeceği sonuç.")
                _son_faiz = list(TCMB_FAIZ.items())[-1]
                st.caption(
                    "Faiz varsayımı: vergi ve gider sonrası para piyasası fonu için TCMB politika faizinin %80'i. "
                    f"Kayıtlı son faiz %{_son_faiz[1]} ({pd.Timestamp(_son_faiz[0]):%d.%m.%Y})."
                    if _bt_ccy == "TL" else
                    "Faiz varsayımı: 13 haftalık ABD hazine bonosu (^IRX), vergi öncesi.")

            if not np.isnan(_psr) and _psr < 95:
                st.warning("Bu sonuç istatistiksel olarak şanstan ayırt edilemiyor (Sharpe > 0 olasılığı %95'in "
                           "altında). Birden çok ayar ya da sembol deneyip en iyisini seçtiyseniz gerçek olasılık "
                           "daha da düşüktür.")

            st.divider()

            # ════════════════════════════════════════════════════════════════
            # BÖLÜM 3: EQUITY CURVE (Sermaye Eğrisi) — Plotly İnteraktif
            # ════════════════════════════════════════════════════════════════
            st.subheader("Sermaye Eğrisi (Equity Curve)")
            st.caption(
                "Günlük portföy değerinin zaman içindeki seyri. "
                "Açık pozisyonlar anlık piyasa fiyatından (mark-to-market) değerlenir."
            )

            fig_eq = go.Figure()

            # Quant-AI eğrisi
            fig_eq.add_trace(go.Scatter(
                x=_eq.index, y=_eq.values,
                name="Quant-AI Stratejisi",
                line=dict(color="#26A69A" if _ret >= 0 else "#EF5350", width=2.5),
                hovertemplate="%{x|%d.%m.%Y}<br>Sermaye: %{y:,.2f}<extra></extra>"
            ))

            # Al-Tut karşılaştırma eğrisi
            bnh_series = bt_result['bnh_curve']
            fig_eq.add_trace(go.Scatter(
                x=bnh_series.index, y=bnh_series.values,
                name="Al & Tut (Buy & Hold)",
                line=dict(color="#D9A441", width=1.5, dash="dot"),
                hovertemplate="%{x|%d.%m.%Y}<br>Al-Tut: %{y:,.2f}<extra></extra>"
            ))

            if _faiz is not None:
                _faiz_eq = _cap * (1 + _faiz).cumprod()
                fig_eq.add_trace(go.Scatter(
                    x=_faiz_eq.index, y=_faiz_eq.values,
                    name="Faizde dursaydı",
                    line=dict(color="#8B93A1", width=1.5),
                    hovertemplate="%{x|%d.%m.%Y}<br>Faiz: %{y:,.2f}<extra></extra>"
                ))

            # Başlangıç referans çizgisi
            fig_eq.add_hline(
                y=_cap, line_dash="dash",
                line_color="#4a4d5a", line_width=1,
                annotation_text=f"Başlangıç: {_cap:,.0f} {_bt_ccy}",
                annotation_position="bottom left"
            )

            fig_eq.update_layout(
                template="plotly_dark",
                height=420,
                paper_bgcolor="#0e1117",
                plot_bgcolor="#0e1117",
                legend=dict(orientation="h", yanchor="bottom", y=1.01,
                            xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=0, r=0, t=30, b=0),
                xaxis=dict(showgrid=True, gridcolor="#161A22",
                           zeroline=False, tickformat="%b %Y"),
                yaxis=dict(showgrid=True, gridcolor="#161A22",
                           zeroline=False, tickformat=",.0f"),
                hovermode="x unified"
            )
            show_fig(fig_eq)

            # Drawdown grafiği
            roll_max_eq  = _eq.cummax()
            drawdown_ser = (_eq - roll_max_eq) / roll_max_eq * 100

            st.markdown(
                "<p style='font-size:0.9rem;color:#8B93A1;margin:4px 0 2px 0;'>"
                "<b>Geri Çekilme (Drawdown) Grafiği</b></p>",
                unsafe_allow_html=True
            )
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=drawdown_ser.index, y=drawdown_ser.values,
                name="Max Drawdown",
                fill='tozeroy', fillcolor="rgba(231,76,60,0.15)",
                line=dict(color="#EF5350", width=1.5),
                hovertemplate="%{x|%d.%m.%Y}<br>Drawdown: %{y:.2f}%<extra></extra>"
            ))
            fig_dd.update_layout(
                template="plotly_dark", height=200,
                paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                margin=dict(l=0, r=0, t=4, b=0),
                xaxis=dict(showgrid=True, gridcolor="#161A22", tickformat="%b %Y"),
                yaxis=dict(showgrid=True, gridcolor="#161A22", ticksuffix="%"),
                showlegend=False
            )
            show_fig(fig_dd)

            st.divider()

            # ════════════════════════════════════════════════════════════════
            # BÖLÜM 4: DETAY PANELLERI (tab yapısı)
            # ════════════════════════════════════════════════════════════════
            det_tab1, det_tab2 = st.tabs(["İşlem Geçmişi (Trade Log)",
                                          "Günlük Sinyal Tablosu"])

            with det_tab1:
                st.caption(
                    "Her satır bir tamamlanmış alım veya satım işlemini gösterir. "
                    "Komisyon her işlemde net fiyata yansıtılmıştır."
                )
                if _log:
                    log_df = pd.DataFrame(_log)
                    # Sinyale göre renkli rozet
                    def _badge_html(tip):
                        if "ALIŞ" in str(tip):    return "<span class='bt-badge-buy'>ALIŞ</span>"
                        if "SATIŞ" in str(tip):   return "<span class='bt-badge-sell'>SATIŞ</span>"
                        return "<span class='bt-badge-hold'>KAPANIŞ</span>"

                    log_df['_badge'] = log_df['tip'].apply(_badge_html)

                    # Gösterilecek sütunlar
                    show_cols = [c for c in
                                 ['işlem_no', 'tip', 'tarih', 'fiyat', 'ham_fiyat', 'slippage',
                                  'getiri_pct', 'komisyon_pct', 'sl', 'tp', 'not']
                                 if c in log_df.columns]
                    rename_map = {
                        'işlem_no':    '#',
                        'tip':         'İşlem Tipi',
                        'tarih':       'Tarih',
                        'fiyat':       'Gerçekleşen Fiyat',
                        'ham_fiyat':   'Ham Fiyat',
                        'slippage':    'Kayma (Slip)',
                        'getiri_pct':  'Getiri %',
                        'komisyon_pct':'Komisyon %',
                        'sl':          'Stop-Loss',
                        'tp':          'Take-Profit',
                        'not':         'Not',
                    }
                    st.dataframe(
                        log_df[show_cols].rename(columns=rename_map),
                        width="stretch",
                        hide_index=True
                    )
                else:
                    st.info("Bu periyotta sinyal eşiğini (≥6/12 oy) aşan işlem oluşmadı. "
                            "Daha uzun bir test periyodu deneyin.")

            with det_tab2:
                st.caption(
                    "Her gün için Quant-AI'ın ürettiği oy ve sinyal dağılımı. "
                    "+1 = Yukarı oy, -1 = Aşağı oy, 0 = Nötr."
                )
                # En son 100 günü göster (performans için)
                show_sig = _sig_df.tail(100).copy()

                # Sinyal sütununu emoji ile zenginleştir
                sig_map = {'BUY': 'AL', 'SELL': 'SAT', 'HOLD': 'BEKLE'}
                show_sig['Sinyal'] = show_sig['Sinyal'].map(sig_map).fillna('BEKLE')

                st.dataframe(
                    show_sig,
                    width="stretch",
                    height=380
                )
                st.caption("Tablo son 100 işlem gününü göstermektedir.")

        except Exception as _bt_err:
            st.error(f"Backtest Motoru Hatası: {str(_bt_err)}")
            import traceback
            st.code(traceback.format_exc())

elif mode == "Performans Raporu (Quantstats)":
    st.header("Detaylı Performans & Risk Analizi")
    st.markdown("Herhangi bir hisse veya portföy için Quantstats tarzı kapsamlı rapor üretin.")

    qs_col1, qs_col2 = st.columns([2, 1])
    with qs_col1:
        qs_ticker  = st.text_input("Hisse / Kripto Sembolü", "THYAO.IS", key="qs_ticker").upper()
    with qs_col2:
        qs_period  = st.selectbox("Dönem", ["1y", "2y", "3y", "5y"], index=1, key="qs_period")

    if st.button("Rapor Oluştur", type="primary"):
        with st.spinner(f"{qs_ticker} için rapor hazırlanıyor…"):
            try:
                import plotly.graph_objects as go
                import plotly.express as px

                df_qs, final_qs = safe_fetch(qs_ticker, qs_period)
                close = df_qs["Close"].squeeze()
                _pm   = performance_metrics(close, currency_label(final_qs))
                rets  = _pm["rets"]
                ann_ret, ann_vol, sharpe, sortino = _pm["ann_ret"], _pm["ann_vol"], _pm["sharpe"], _pm["sortino"]
                dd_s, max_dd, calmar, win_rate = _pm["drawdown"], _pm["max_dd"], _pm["calmar"], _pm["win_rate"]
                skew     = float(rets.skew())
                kurt     = float(rets.kurt())
                best_day = rets.max() * 100
                worst_day= rets.min() * 100
                total_ret= (close.iloc[-1] / close.iloc[0] - 1) * 100

                # Başlık badge
                bc = "#26A69A" if total_ret >= 0 else "#EF5350"
                st.markdown(f"""
                <div class='hero' style='border-left-color:{bc}'>
                    <div class='label'>
                        Performans Raporu — {esc(final_qs)} / {qs_period}
                    </div>
                    <div class='big' style='color:{bc}'>
                        {total_ret:+.2f}% Toplam Getiri
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Metrik kartları
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Yıllık Getiri",  f"%{ann_ret*100:.1f}")
                c2.metric("Sharpe",          f"{sharpe:.2f}")
                c3.metric("Sortino",         f"{sortino:.2f}")
                c4.metric("Calmar",          f"{calmar:.2f}")

                c5,c6,c7,c8 = st.columns(4)
                c5.metric("Max Drawdown",    f"%{max_dd:.1f}")
                c6.metric("Yıllık Volatilite",f"%{ann_vol*100:.1f}")
                c7.metric("Kazanma Günü",    f"%{win_rate:.1f}")
                c8.metric("Skewness",        f"{skew:.2f}")
                st.caption("Yıllık getiri bileşiktir. Sharpe ve Sortino, paranın faizde kazanacağı getirinin üstünü ölçer"
                           + (f" (bu dönemde yıllık %{_pm['cash_annual']*100:.1f})." if _pm["cash_annual"] is not None
                              else "; faiz verisi alınamadığı için sıfır kabul edildi."))

                # Aylık getiri ısı haritası
                st.markdown("---")
                st.markdown("##### Aylık Getiri Isı Haritası (%)")
                show_monthly_table(rets)

                # Fiyat + Drawdown grafikleri yan yana
                st.markdown("---")
                gcol1, gcol2 = st.columns(2)
                with gcol1:
                    fig_p = go.Figure()
                    fig_p.add_trace(go.Scatter(x=close.index, y=close.values, mode="lines",
                        line=dict(color="#D9A441", width=2), name="Fiyat"))
                    fig_p.update_layout(title="Fiyat Grafiği", height=280,
                        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                        font=dict(color="#D1D4DC"), margin=dict(l=10,r=10,t=40,b=10))
                    show_fig(fig_p)

                with gcol2:
                    fig_d = go.Figure()
                    fig_d.add_trace(go.Scatter(x=dd_s.index, y=dd_s.values, mode="lines",
                        fill="tozeroy", line=dict(color="#EF5350", width=1),
                        fillcolor="rgba(231,76,60,0.2)", name="Drawdown"))
                    fig_d.update_layout(title="Drawdown (%)", height=280,
                        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                        font=dict(color="#D1D4DC"), margin=dict(l=10,r=10,t=40,b=10))
                    show_fig(fig_d)

                # Getiri dağılımı
                fig_hist = px.histogram(rets * 100, nbins=60, title="Günlük Getiri Dağılımı (%)",
                    color_discrete_sequence=["#D9A441"])
                fig_hist.update_layout(
                    paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                    font=dict(color="#D1D4DC"), height=280, showlegend=False,
                    xaxis_title="Günlük Getiri (%)", yaxis_title="Frekans"
                )
                show_fig(fig_hist)

            except Exception as e:
                st.error(f"Rapor hatası: {e}")
                import traceback; st.code(traceback.format_exc())
