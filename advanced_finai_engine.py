"""
Gelişmiş FinAI Motoru (Advanced FinAI Engine)
Borsa Claude v3 / Hisse Avcısı için yeni nesil açık kaynaklı araçların entegrasyonu:
 1. ai-hedge-fund (Buffett, Graham, Lynch, Druckenmiller, Munger Ajanları)
 2. TradingAgents (Boğa vs Ayı Münazara ve Hakem Konsensüsü)
 3. FinRobot (3 Aşamalı DuPont Analizi ve Kurumsal Şirket Karnesi)
 4. Freqtrade (Akıllı Trailing Stop-Loss, Kademeli Alım DCA ve Dinamik ROI)
 5. ai-berkshire (10 Maddelik Warren Buffett Moat & Güvenlik Marjı Kontrol Listesi)
 6. FinRL & Rejim Duyarlı Dinamik Portföy Rejimleri
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# 1. AI-HEDGE-FUND: EFSANEVİ YATIRIMCILAR KURULU (Buffett, Graham, Lynch, Druckenmiller, Munger)
# ==============================================================================
class LegendaryInvestorsEngine:
    """
    ai-hedge-fund projesindeki yatırımcı persona mimarisine dayanan
    efsanevi yatırımcılar analiz motoru.
    """

    @staticmethod
    def analyze_stock(ticker: str, info: Dict[str, Any], tech_summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        pe = info.get('trailingPE') or info.get('forwardPE') or 0.0
        pb = info.get('priceToBook') or 0.0
        roe = (info.get('returnOnEquity') or 0.0) * 100.0
        has_roe = info.get('returnOnEquity') is not None
        profit_margin = (info.get('profitMargins') or 0.0) * 100.0
        debt_to_equity = info.get('debtToEquity') or 0.0
        current_ratio = info.get('currentRatio') or 0.0
        fcf = info.get('freeCashflow') or 0.0
        peg = info.get('pegRatio') or 0.0
        rev_growth = (info.get('revenueGrowth') or 0.0) * 100.0
        rsi = (tech_summary or {}).get('rsi', 50.0)
        trend = (tech_summary or {}).get('trend', 'Yatay')

        # 1. Warren Buffett: Moat, yüksek ROE, düşük borç, istikrarlı nakit akışı
        buffett_score = 50
        buffett_reasons = []
        if not has_roe:
            buffett_reasons.append("Özkaynak karlılığı verisi yok.")
        elif roe >= 15.0:
            buffett_score += 25
            buffett_reasons.append(f"Özkaynak Karlılığı (%{roe:.1f}) yüksek, güçlü ekonomik hendek (moat) işareti.")
        elif 0 < roe < 10.0:
            buffett_reasons.append(f"Özkaynak Karlılığı (%{roe:.1f}) düşük; puan verilmedi.")
        elif roe > 0:
            buffett_score += 5
            buffett_reasons.append(f"Özkaynak Karlılığı (%{roe:.1f}) makul ancak olağanüstü değil.")
        else:
            buffett_score -= 25
            buffett_reasons.append("Özkaynak karlılığı negatif veya sermaye erimesi mevcut.")

        if debt_to_equity > 0 and debt_to_equity < 100.0:
            buffett_score += 15
            buffett_reasons.append(f"Borç/Özkaynak oranı (%{debt_to_equity:.1f}) muhafazakar seviyede.")
        elif debt_to_equity >= 200.0:
            buffett_score -= 20
            buffett_reasons.append(f"Yüksek borçluluk (%{debt_to_equity:.1f}) finansal esnekliği kısıtlıyor.")

        if profit_margin >= 15.0:
            buffett_score += 10
            buffett_reasons.append(f"Net Kar Marjı (%{profit_margin:.1f}) fiyatlama gücünü gösteriyor.")

        buffett_signal = "BULLISH" if buffett_score >= 70 else ("BEARISH" if buffett_score <= 40 else "NEUTRAL")

        # 2. Benjamin Graham: Derin değer, ucuzluk, güvenlik marjı (P/E * P/B < 22.5)
        graham_score = 50
        graham_reasons = []
        graham_multiplier = pe * pb if (pe > 0 and pb > 0) else 999.0
        if 0 < graham_multiplier <= 22.5:
            graham_score += 35
            graham_reasons.append(f"Graham Çarpanı (F/K x PD/DD = {graham_multiplier:.1f} <= 22.5) klasik güvenlik marjı sunuyor.")
        elif graham_multiplier > 50.0:
            graham_score -= 30
            graham_reasons.append(f"Değerleme çarpanları (F/K x PD/DD = {graham_multiplier:.1f}) derin değer kriterlerine göre pahalı.")

        if current_ratio >= 1.5:
            graham_score += 15
            graham_reasons.append(f"Cari Oran ({current_ratio:.2f} >= 1.5) net likidite kalkanı sağlıyor.")
        elif 0 < current_ratio < 1.0:
            graham_score -= 15
            graham_reasons.append(f"Cari Oran ({current_ratio:.2f} < 1.0) kısa vadeli likidite baskısı oluşturabilir.")

        graham_signal = "BULLISH" if graham_score >= 65 else ("BEARISH" if graham_score <= 40 else "NEUTRAL")

        # 3. Peter Lynch: Büyüme (GARP) & PEG Oranı (PEG < 1.0 cazip, PEG > 2.0 pahalı)
        lynch_score = 50
        lynch_reasons = []
        if 0 < peg <= 1.0:
            lynch_score += 35
            lynch_reasons.append(f"PEG Oranı ({peg:.2f} <= 1.0) büyümesine kıyasla hissenin kelepir olduğunu gösteriyor.")
        elif peg > 2.0:
            lynch_score -= 25
            lynch_reasons.append(f"PEG Oranı ({peg:.2f} > 2.0) büyüme hızına göre primli fiyatlandığını gösteriyor.")
        
        if rev_growth >= 20.0:
            lynch_score += 15
            lynch_reasons.append(f"Yıllık Ciro Büyümesi (%{rev_growth:.1f}) hızlı büyüyen şirket liginde.")
        elif rev_growth < 0:
            lynch_score -= 20
            lynch_reasons.append("Ciro daralması büyüme hikayesini zedeliyor.")

        lynch_signal = "BULLISH" if lynch_score >= 65 else ("BEARISH" if lynch_score <= 40 else "NEUTRAL")

        # 4. Stanley Druckenmiller: Makro likidite, momentum ve trend gücü
        druck_score = 50
        druck_reasons = []
        if trend in ['Güçlü Yükseliş', 'Yükseliş Trendi'] and 45 <= rsi <= 70:
            druck_score += 35
            druck_reasons.append(f"Güçlü fiyat momentumu ve trend ({trend}, RSI: {rsi:.1f}) likidite akışını teyit ediyor.")
        elif trend in ['Güçlü Düşüş', 'Düşüş Trendi']:
            druck_score -= 30
            druck_reasons.append(f"Trend düşüş yönünde ({trend}); trendin karşısında durulmamalı.")
        
        if rsi < 30:
            druck_score += 10
            druck_reasons.append(f"RSI ({rsi:.1f}) aşırı satımda, asimetrik yukarı dönüş riski/ödülü yüksek.")

        druck_signal = "BULLISH" if druck_score >= 65 else ("BEARISH" if druck_score <= 40 else "NEUTRAL")

        # 5. Charlie Munger: Rasyonellik, kalitesiz işlerden kaçınma, bileşik getiri
        munger_score = int((buffett_score * 0.6) + (graham_score * 0.4))
        munger_reasons = []
        if roe >= 18.0 and pb < 8.0:
            munger_reasons.append("Yüksek sermaye getirisi ve adil fiyatlama harika bir bileşik getiri makinesi vadediyor.")
        else:
            munger_reasons.append("İş modeli veya çarpan dengesi Munger rasyonellik filtresinde orta düzeyde.")
        munger_signal = "BULLISH" if munger_score >= 65 else ("BEARISH" if munger_score <= 40 else "NEUTRAL")

        # Sınırda: eşiği 5 puandan az farkla geçen karar, oranlar biraz oynasa değişir
        def _near(signal, score, bull_at):
            return (signal == "BULLISH" and score - bull_at < 5) or (signal == "BEARISH" and 40 - score < 5)

        borderline = {
            "Warren Buffett": _near(buffett_signal, buffett_score, 70),
            "Benjamin Graham": (_near(graham_signal, graham_score, 65)
                                or (graham_signal == "BULLISH" and 21.4 <= graham_multiplier <= 22.5)),
            "Peter Lynch": _near(lynch_signal, lynch_score, 65),
            "Stanley Druckenmiller": _near(druck_signal, druck_score, 65),
            "Charlie Munger": _near(munger_signal, munger_score, 65),
        }
        # Temel puana girmeyenler: biri fiyat trendine bakar, diğeri ilk ikisinin karışımıdır
        not_counted = {
            "Stanley Druckenmiller": "Temel puana girmez: yalnızca fiyat trendine bakar.",
            "Charlie Munger": "Ayrı oy sayılmaz: Buffett ve Graham puanlarının karışımıdır.",
        }

        investors = {
            "Warren Buffett": {
                "signal": buffett_signal,
                "confidence": min(95, max(15, buffett_score)),
                "focus": "Ekonomik Hendek (Moat) & Özkaynak Karlılığı",
                "summary": " ".join(buffett_reasons) or "Finansallar dengeli seyrediyor."
            },
            "Benjamin Graham": {
                "signal": graham_signal,
                "confidence": min(95, max(15, graham_score)),
                "focus": "Derin Değer & Güvenlik Marjı (F/K x PD/DD)",
                "summary": " ".join(graham_reasons) or "Değerleme çarpanları makul aralıkta."
            },
            "Peter Lynch": {
                "signal": lynch_signal,
                "confidence": min(95, max(15, lynch_score)),
                "focus": "Büyüme Hızı & PEG Rasyosu",
                "summary": " ".join(lynch_reasons) or "Büyüme göstergeleri normal seviyede."
            },
            "Stanley Druckenmiller": {
                "signal": druck_signal,
                "confidence": min(95, max(15, druck_score)),
                "focus": "Makro Likidite, Trend & Fiyat Momentumu",
                "summary": " ".join(druck_reasons) or "Piyasa momentumu nötr seyrediyor."
            },
            "Charlie Munger": {
                "signal": munger_signal,
                "confidence": min(95, max(15, munger_score)),
                "focus": "Rasyonel Sermaye Tahsisi & Bileşik Getiri",
                "summary": " ".join(munger_reasons) or "Rasyonellik kriterleri nötr."
            }
        }

        for name, inv in investors.items():
            inv["borderline"] = borderline[name]
            inv["counted"] = name not in not_counted
            inv["note"] = not_counted.get(name, "")

        voters = [inv for inv in investors.values() if inv["counted"]]

        def _label(signals):
            bulls, bears = signals.count("BULLISH"), signals.count("BEARISH")
            if bulls and bears:
                return "karışık"
            return "olumlu" if bulls >= 2 else "olumsuz" if bears >= 2 else "nötr"

        signals = [inv["signal"] for inv in voters]
        bull_count, bear_count = signals.count("BULLISH"), signals.count("BEARISH")
        neutral_count = len(signals) - bull_count - bear_count
        label = _label(signals)
        # Sınırdaki oylar nötr sayılınca sonuç değişiyorsa genel sonuç da sınırdadır
        is_borderline = (label in ("olumlu", "olumsuz")
                         and _label(["NEUTRAL" if inv["borderline"] else inv["signal"] for inv in voters]) != label)
        avg_confidence = int(np.mean([inv['confidence'] for inv in voters]))
        consensus_signal = f"Temel puan: {label}" + (", sınırda" if is_borderline else "")

        return {
            "investors": investors,
            "consensus": {
                "signal": consensus_signal,
                "direction": {"olumlu": 1, "olumsuz": -1}.get(label, 0),
                "borderline": is_borderline,
                "bull_votes": bull_count,
                "bear_votes": bear_count,
                "neutral_votes": neutral_count,
                "average_confidence": avg_confidence
            }
        }


def summarize_signals(trend_up: int, trend_total: int, fundamental: Dict[str, Any],
                      ml: Optional[Dict[str, Any]], kronos: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Bütün göstergeleri tek sonuçta toplar. Sınavını geçemeyen tahminler sayılmaz.

    trend_up / trend_total: olumlu trend koşulu sayısı / bakılan koşul sayısı.
    fundamental: analyze_stock()['consensus'] ya da None. ml: train_ml_model(return_details=True)
    çıktısı ya da None. kronos: {'pct', 'test'} ya da None (çalıştırılmadı).
    Dönüş: {'headline', 'detail', 'direction', 'rows': [{'name','text','direction'}]};
    direction None ise satır sayılmamıştır.
    """
    rows, strong = [], []

    def add(name, text, direction, solid=True):
        rows.append({"name": name, "text": text, "direction": direction})
        if direction and solid:
            strong.append(direction)

    if not trend_total:
        add("Trend", "Yeterli veri yok", None)
    else:
        t_dir = 1 if trend_up == trend_total else -1 if trend_up == 0 else 0
        add("Trend", {1: "Yükseliş", -1: "Düşüş", 0: "Karışık"}[t_dir]
            + f" ({trend_total} koşulun {trend_up} tanesi olumlu)", t_dir)

    if not fundamental:
        add("Bilanço kuralları", "Veri yok", None)
    else:
        text = fundamental["signal"].replace("Temel puan: ", "").capitalize()
        add("Bilanço kuralları", text, fundamental["direction"], solid=not fundamental["borderline"])

    if not ml:
        add("ML modeli", "Eğitilemedi, sayılmadı", None)
    elif not ml["accuracy"] - ml["baseline_accuracy"] >= 3:
        add("ML modeli", "Naif tahmini geçemedi, sayılmadı", None)
    elif not ml["calibrated"]:
        add("ML modeli", "Olasılık kalibre edilemedi, sayılmadı", None)
    else:
        diff = ml["up_prob"] - ml["base_rate"]
        add("ML modeli", f"Yükseliş olasılığı ortalamaya göre {diff:+.0f} puan",
            1 if diff >= 10 else -1 if diff <= -10 else 0)

    if not kronos:
        add("Kronos", "Çalıştırılmadı", None)
    elif not kronos["test"].get("reliable"):
        add("Kronos", "Sınanamadı, sayılmadı" if "n" not in kronos["test"]
            else "Geçmiş sınamayı geçemedi, sayılmadı", None)
    else:
        add("Kronos", f"Tahmin {kronos['pct'] * 100:+.1f}%", 1 if kronos["pct"] > 0 else -1)

    dirs = [r["direction"] for r in rows if r["direction"]]
    direction = 0
    if 1 in dirs and -1 in dirs:
        headline = "Göstergeler çelişiyor, net sinyal yok"
    elif len(strong) >= 2:
        direction = strong[0]
        headline = f"Göstergeler aynı yönde: {'olumlu' if direction > 0 else 'olumsuz'}"
    else:
        headline = "Net sinyal yok"
    detail = ("Aynı yönü göstermeleri kazanç garantisi değildir." if direction else
              "Bu ekrana bakarak yön tahmini yapmak için yeterli dayanak yok.")
    return {"headline": headline, "detail": detail, "direction": direction, "rows": rows}


# ==============================================================================
# 2. TRADINGAGENTS: BOĞA VS AYI MÜNAZARA MOTORU (Bull vs Bear Debate Engine)
# ==============================================================================
class BullBearDebateEngine:
    @staticmethod
    def generate_debate(ticker: str, df: pd.DataFrame, info: Dict[str, Any]) -> Dict[str, Any]:
        last_close = float(df['Close'].iloc[-1])
        rsi = float(df['RSI'].iloc[-1]) if 'RSI' in df.columns else 50.0
        macd = float(df['MACD'].iloc[-1]) if 'MACD' in df.columns else 0.0
        macd_sig = float(df['MACD_Signal'].iloc[-1]) if 'MACD_Signal' in df.columns else 0.0
        sma_50 = float(df['SMA_50'].iloc[-1]) if 'SMA_50' in df.columns else last_close
        sma_200 = float(df['SMA_200'].iloc[-1]) if 'SMA_200' in df.columns else last_close
        # Bugünün mumu gün içinde yarımdır; hacmi tam günlerle karşılaştırılamaz, son tamamlanan gün alınır.
        volume = df['Volume']
        if len(volume) > 21 and pd.Timestamp(df.index[-1]).date() >= pd.Timestamp.now().date():
            volume = volume.iloc[:-1]
        vol_change = float((volume.iloc[-1] / (volume.tail(20).mean() + 1e-5) - 1) * 100)

        pe = info.get('trailingPE') or 0.0
        roe = info['returnOnEquity'] * 100.0 if info.get('returnOnEquity') is not None else None

        bull_arguments = []
        bear_arguments = []

        if pd.isna(sma_200):
            pass  # geçmiş kısa, ortalama hesaplanamadı
        elif last_close > sma_200:
            bull_arguments.append(f"Fiyat 200 günlük hareketli ortalamanın ({sma_200:.2f}) üzerinde; uzun vadeli ana trend yukarı.")
        else:
            bear_arguments.append(f"Fiyat 200 günlük hareketli ortalamanın ({sma_200:.2f}) altında; uzun vadeli ayı piyasası baskısı sürüyor.")

        if pd.isna(sma_50):
            pass  # geçmiş kısa, ortalama hesaplanamadı
        elif last_close > sma_50:
            bull_arguments.append(f"Kısa vadeli 50 günlük ortalamanın ({sma_50:.2f}) üzerinde dinamik momentum korunuyor.")
        else:
            bear_arguments.append(f"50 günlük hareketli ortalama ({sma_50:.2f}) aşılamadı, kısa vadeli satış baskısı var.")

        if macd > macd_sig:
            bull_arguments.append("MACD sinyal çizgisinin üstünde (Alıcılı momentum sürüyor).")
        else:
            bear_arguments.append("MACD sinyal çizgisinin altında seyrediyor (Satıcılı güç devam ediyor).")

        if rsi < 35:
            bull_arguments.append(f"RSI ({rsi:.1f}) aşırı satım bölgesinde; teknik tepki ve dipten dönüş ihtimali yüksek.")
        elif rsi > 70:
            bear_arguments.append(f"RSI ({rsi:.1f}) aşırı alım bölgesinde; kar realizasyonu ve düzeltme riski artmış durumda.")
        # 35-70 arası nötrdür, iki tarafa da yazılmaz

        if vol_change > 30:
            bull_arguments.append(f"İşlem hacmi 20 günlük ortalamanın %{vol_change:.1f} üzerinde; kurumsal ilgi teyit ediliyor.")
        elif vol_change < -30:
            bear_arguments.append(f"İşlem hacmi zayıf (Ortalamanın %{abs(vol_change):.1f} altında); hacimsiz fiyat hareketleri tuzağa açık.")

        if roe is None:
            pass  # veri yok
        elif roe >= 15.0:
            bull_arguments.append(f"Özkaynak karlılığı (%{roe:.1f}) yüksek; şirket özkaynağını verimli kullanıyor.")
        else:
            bear_arguments.append(f"Özkaynak karlılığı (%{roe:.1f}) düşük; sermaye verimliliği soru işaretleri barındırıyor.")

        if 0 < pe < 15:
            bull_arguments.append(f"F/K oranı ({pe:.1f}) değerlemeyi oldukça çekici kılıyor.")
        elif pe >= 25:
            bear_arguments.append(f"F/K oranı ({pe:.1f}) gelecekteki yüksek büyümeyi peşin fiyatlamış; hayal kırıklığı toleransı sıfır.")

        bull_score = len(bull_arguments)
        bear_score = len(bear_arguments)
        total_pts = bull_score + bear_score
        bull_pct = int((bull_score / total_pts) * 100) if total_pts > 0 else 50
        bear_pct = 100 - bull_pct

        counts = f"{bull_score} olumlu, {bear_score} olumsuz madde var"
        if bull_pct >= 65:
            verdict = f"Olumlu maddeler ağır basıyor ({counts})."
        elif bear_pct >= 65:
            verdict = f"Olumsuz maddeler ağır basıyor ({counts})."
        else:
            verdict = f"İki taraf birbirine yakın ({counts})."

        # Risk/ödül oranı verilmez: giriş, stop ve hedef olmadan hesaplanamaz.
        # Bunun yerine fiyatın son 60 gündeki yeri ölçülür.
        recent = df.tail(60)
        high_60 = float(recent['High'].max()) if 'High' in df.columns else float(recent['Close'].max())
        low_60 = float(recent['Low'].min()) if 'Low' in df.columns else float(recent['Close'].min())

        return {
            "bull_side": {
                "stance": "Yükseliş Beklentisi (Boğa)",
                "power_score": bull_pct,
                "arguments": bull_arguments
            },
            "bear_side": {
                "stance": "Düşüş/Düzeltme Riski (Ayı)",
                "power_score": bear_pct,
                "arguments": bear_arguments
            },
            "referee_verdict": {
                "decision": verdict,
                "range_60d": {
                    "high": high_60,
                    "low": low_60,
                    "to_high_pct": (high_60 / last_close - 1) * 100,
                    "to_low_pct": (low_60 / last_close - 1) * 100,
                },
                "bull_weight": bull_pct,
                "bear_weight": bear_pct
            }
        }


# ==============================================================================
# 3. FINROBOT: KURUMSAL ŞİRKET KARNESİ & 3 AŞAMALI DUPONT ANALİZİ
# ==============================================================================
class FinRobotCorporateEngine:
    @staticmethod
    def calculate_dupont_and_health(info: Dict[str, Any]) -> Dict[str, Any]:
        net_margin = (info.get('profitMargins') or 0.0) * 100.0
        roa = (info.get('returnOnAssets') or 0.0) * 100.0
        roe = (info.get('returnOnEquity') or 0.0) * 100.0

        # Eksik veri sahte varsayılanlarla doldurulmaz; hesaplanamayan değer None olur.
        if net_margin > 0 and roa > 0:
            asset_turnover = round(roa / net_margin, 2)
        else:
            asset_turnover = None

        if roa > 0 and roe > 0:
            financial_leverage = round(roe / roa, 2)
        elif info.get('debtToEquity') is not None:
            financial_leverage = round(1.0 + info['debtToEquity'] / 100.0, 2)
        else:
            financial_leverage = None

        dupont_insights = []
        if net_margin >= 15.0:
            dupont_insights.append("Karlılık Motoru: Şirket yüksek kar marjı ile katma değeri yüksek ürün/hizmet satıyor.")
        elif net_margin > 0:
            dupont_insights.append("Karlılık Motoru: Marjlar ılımlı, maliyet baskısı yakından izlenmeli.")
        else:
            dupont_insights.append("Karlılık Uyarısı: Net kar marjı negatif.")

        if asset_turnover is None:
            dupont_insights.append("Verimlilik: Aktif devir hızı için yeterli veri yok.")
        elif asset_turnover >= 1.2:
            dupont_insights.append("Verimlilik: Varlıklarını çok hızlı nakde ve satışa dönüştürüyor (Yüksek ciro verimliliği).")
        else:
            dupont_insights.append("Verimlilik: Varlık devir hızı ılımlı, kapasite kullanım oranı artırılabilir.")

        if financial_leverage is None:
            dupont_insights.append("Kaldıraç: Finansal kaldıraç için yeterli veri yok.")
        elif financial_leverage >= 3.0:
            dupont_insights.append("Kaldıraç Riski: ROE'nin önemli kısmı yüksek borç ve finansal kaldıraç sayesinde yüksek görünüyor.")
        elif financial_leverage < 2.0:
            dupont_insights.append("Muhafazakar Bilanço: Düşük borç ve güçlü özkaynak yapısıyla organik karlılık.")
        else:
            dupont_insights.append("Dengeli Kaldıraç: Borç/özkaynak dengesi optimize edilmiş.")

        health_score = 50
        current_ratio = info.get('currentRatio')
        if current_ratio is not None:
            if current_ratio >= 1.5:
                health_score += 15
            elif current_ratio < 1.0:
                health_score -= 15

        quick_ratio = info.get('quickRatio')
        if quick_ratio is not None and quick_ratio >= 1.0:
            health_score += 10

        debt_to_equity = info.get('debtToEquity')
        if debt_to_equity is not None:
            if debt_to_equity < 80.0:
                health_score += 15
            elif debt_to_equity > 200.0:
                health_score -= 15

        if roe > 15.0:
            health_score += 10

        health_score = int(np.clip(health_score, 10, 98))
        if health_score >= 75:
            health_status = "KAYA GİBİ SAĞLAM (Düşük İflas & Finansal Risk)"
        elif health_score >= 50:
            health_status = "ORTALAMA SAĞLIK (Yönetilebilir Borç & Denge)"
        else:
            health_status = "YÜKSEK RİSK (Borç Baskısı & Zayıf Likidite)"

        return {
            "dupont": {
                "roe": round(roe, 2),
                "net_profit_margin_pct": round(net_margin, 2),
                "asset_turnover": asset_turnover,
                "financial_leverage": financial_leverage,
                "insights": dupont_insights
            },
            "financial_health": {
                "score": health_score,
                "status": health_status,
                "current_ratio": round(current_ratio, 2) if current_ratio is not None else None,
                "quick_ratio": round(quick_ratio, 2) if quick_ratio is not None else None,
                "debt_to_equity": round(debt_to_equity, 2) if debt_to_equity is not None else None
            }
        }


# ==============================================================================
# 4. FREQTRADE: AKILLI TRAILING STOP-LOSS, KADEMELİ DCA & DİNAMİK ROI MOTORU
# ==============================================================================
class FreqtradeRiskEngine:
    @staticmethod
    def calculate_smart_stops(current_price: float, atr: float, volatility: float = 0.02) -> Dict[str, Any]:
        if current_price <= 0:
            return {}

        atr_val = atr if (atr and atr > 0) else (current_price * volatility)

        hard_stop_distance = max(current_price * 0.03, atr_val * 1.5)
        hard_stop_price = round(current_price - hard_stop_distance, 2)
        hard_stop_pct = round((hard_stop_distance / current_price) * 100, 2)

        trailing_activation_pct = 3.0
        trailing_activation_price = round(current_price * (1 + trailing_activation_pct / 100), 2)
        trailing_delta_pct = 2.0

        minimal_roi_table = [
            {"Sure": "0 - 15 Dakika (Hızlı Kırılım)", "Hedef Kar": "%5.0 Kar Al", "Fiyat": round(current_price * 1.05, 2)},
            {"Sure": "15 - 60 Dakika (Momentum)", "Hedef Kar": "%3.5 Kar Al", "Fiyat": round(current_price * 1.035, 2)},
            {"Sure": "1 - 4 Saat (Trend Takibi)", "Hedef Kar": "%2.2 Kar Al", "Fiyat": round(current_price * 1.022, 2)},
            {"Sure": "Gün Sonu / Dinamik Koruma", "Hedef Kar": "%1.2 Kar Al", "Fiyat": round(current_price * 1.012, 2)},
        ]

        dca_steps = [
            {"Kademe": "1. Kademe (Mevcut Giriş)", "Fiyat": round(current_price, 2), "Portföy Payı": "%40", "Mesafe": "%0.0"},
            {"Kademe": "2. Kademe (İlk Destek / -1 ATR)", "Fiyat": round(current_price - atr_val, 2), "Portföy Payı": "%30", "Mesafe": f"-%{(atr_val/current_price)*100:.1f}"},
            {"Kademe": "3. Kademe (Güçlü Destek / -2 ATR)", "Fiyat": round(current_price - (2 * atr_val), 2), "Portföy Payı": "%30", "Mesafe": f"-%{(2*atr_val/current_price)*100:.1f}"},
        ]

        return {
            "current_price": current_price,
            "hard_stop": {
                "price": hard_stop_price,
                "pct_distance": hard_stop_pct
            },
            "trailing_stop": {
                "activation_price": trailing_activation_price,
                "activation_pct": trailing_activation_pct,
                "trail_delta_pct": trailing_delta_pct,
                "description": f"Fiyat {trailing_activation_price:.2f} seviyesine ulaşırsa iz süren stop tetiklenir ve zirvenin %{trailing_delta_pct} altını kilitler."
            },
            "minimal_roi": minimal_roi_table,
            "dca_plan": dca_steps
        }


# ==============================================================================
# 5. AI-BERKSHIRE: 10 MADDELİK WARREN BUFFETT MOAT & GÜVENLİK MARJI KONTROLÜ
# ==============================================================================
class BerkshireMoatEngine:
    @staticmethod
    def evaluate_checklist(info: Dict[str, Any]) -> Dict[str, Any]:
        pe = info.get('trailingPE') or 0.0
        pb = info.get('priceToBook') or 0.0
        roe = (info.get('returnOnEquity') or 0.0) * 100.0
        margin = (info.get('profitMargins') or 0.0) * 100.0
        debt_to_equity = info.get('debtToEquity') or 0.0
        current_ratio = info.get('currentRatio') or 0.0
        fcf = info.get('freeCashflow') or 0.0
        div_yield = (info.get('dividendYield') or 0.0) * 100.0

        checklist = [
            {
                "id": 1,
                "kural": "Yetkinlik Dairesi & Anlaşılır İş Modeli",
                # Önceden her zaman True idi; artık faaliyet tanımı verisi varsa geçer.
                "durum": bool(info.get('longBusinessSummary') and info.get('sector')),
                "aciklama": ("Şirketin ana faaliyet alanı ve gelir modeli net olarak tanımlanabilir."
                             if info.get('longBusinessSummary') else "Faaliyet/sektör tanımı verisi bulunamadı.")
            },
            {
                "id": 2,
                "kural": "Yüksek Özkaynak Karlılığı (ROE >= %15)",
                "durum": roe >= 15.0,
                "aciklama": f"Şirket ROE değeri: %{roe:.1f} (Hedef: >= %15)"
            },
            {
                "id": 3,
                "kural": "Fiyatlama Gücü (Net Marj >= %12)",
                "durum": margin >= 12.0,
                "aciklama": f"Net kar marjı: %{margin:.1f} (Hedef: >= %12)"
            },
            {
                "id": 4,
                "kural": "Düşük / Yönetilebilir Borçluluk (Borç/Özkaynak < 100)",
                "durum": 0 < debt_to_equity < 100.0,
                "aciklama": f"Borç/Özkaynak oranı: %{debt_to_equity:.1f} (Hedef: < %100)"
            },
            {
                "id": 5,
                "kural": "Pozitif Serbest Nakit Akışı (FCF > 0)",
                "durum": fcf > 0,
                "aciklama": "Şirket operasyonlarından net nakit yaratıyor ve büyümesini kendi fonluyor." if fcf > 0 else "Nakit akışı negatif veya kısıtlı."
            },
            {
                "id": 6,
                "kural": "Güçlü Kısa Vadeli Likidite (Cari Oran >= 1.3)",
                "durum": current_ratio >= 1.3,
                "aciklama": f"Cari oran: {current_ratio:.2f} (Hedef: >= 1.3)"
            },
            {
                "id": 7,
                "kural": "Aşırı Fiyatlanmamış Değerleme (F/K < 20)",
                "durum": 0 < pe < 20.0,
                "aciklama": f"F/K oranı: {pe:.1f} (Hedef: < 20)"
            },
            {
                "id": 8,
                "kural": "Graham Güvenlik Marjı (F/K x PD/DD <= 30)",
                "durum": (0 < (pe * pb) <= 30.0) if (pe > 0 and pb > 0) else False,
                "aciklama": f"Graham Çarpanı: {(pe * pb):.1f} (Hedef: <= 30)"
            },
            {
                "id": 9,
                "kural": "Hissedar Dostu Sermaye Politikası (Temettü veya Geri Alım)",
                "durum": div_yield > 0.0 or roe > 20.0,
                "aciklama": f"Temettü verimi: %{div_yield:.2f}, ROE: %{roe:.1f} (Hedef: temettü ödemesi veya ROE > %20)"
            },
            {
                "id": 10,
                "kural": "Uzun Vadeli Ekonomik Hendek (Moat Dayanıklılığı)",
                "durum": (roe >= 15.0 and margin >= 10.0),
                "aciklama": f"ROE %{roe:.1f} ve net marj %{margin:.1f} (Hedef: ROE >= %15 ve marj >= %10)"
            }
        ]

        # Verisi olmayan madde "Kaldı" sayılmaz: durum None olur ve puana girmez.
        needs = {1: ('longBusinessSummary', 'sector'), 2: ('returnOnEquity',), 3: ('profitMargins',),
                 4: ('debtToEquity',), 5: ('freeCashflow',), 6: ('currentRatio',), 7: ('trailingPE',),
                 8: ('trailingPE', 'priceToBook'), 9: ('dividendYield',), 10: ('returnOnEquity', 'profitMargins')}
        for item in checklist:
            if any(info.get(k) is None for k in needs[item['id']]) and not item['durum']:
                item['durum'], item['aciklama'] = None, "Veri yok; puana katılmadı."
        scored = [item for item in checklist if item['durum'] is not None]
        passed_count = sum(1 for item in scored if item['durum'])
        score = int(passed_count / len(scored) * 100) if scored else 0

        if len(scored) < 6:
            rating = "YETERSİZ VERİ (Değerlendirilemedi)"
        elif score >= 80:
            rating = "BERKSHIRE KALİTESİNDE (Mükemmel Şirket)"
        elif score >= 60:
            rating = "İYİ SEVİYE (Birkaç Eksikle Sağlam Şirket)"
        elif score >= 40:
            rating = "ORTALAMA (Döngüsel veya Borçlu)"
        else:
            rating = "BUFFETT FİLTRESİNDEN GEÇEMEDİ (Yüksek Risk)"

        return {
            "score": score,
            "passed_rules": passed_count,
            "total_rules": len(scored),
            "rating": rating,
            "checklist": checklist
        }


# ==============================================================================
# 6. FINRL: PİYASA REJİMİ & DİNAMİK PORTFÖY REJİM TESPİTİ
# ==============================================================================
class FinRLPortfolioEngine:
    @staticmethod
    def detect_market_regime(df: pd.DataFrame) -> Dict[str, Any]:
        if len(df) < 30:
            return {"regime": "Yetersiz Veri", "action": "İzlemede Kal"}

        recent_returns = df['Close'].pct_change().dropna().tail(20)
        volatility = float(recent_returns.std() * np.sqrt(252)) * 100.0
        sma_20 = float(df['Close'].rolling(20).mean().iloc[-1])
        sma_50 = float(df['Close'].rolling(50).mean().iloc[-1]) if len(df) >= 50 else sma_20
        last_price = float(df['Close'].iloc[-1])

        if last_price > sma_20 and sma_20 > sma_50 and volatility < 35.0:
            regime = "BOĞA REJİMİ (Risk-On / Agresif Büyüme)"
            recommended_allocation = {"Hisse Senedi": "%80", "Nakit / Para Piyasası": "%15", "Altın / Koruma": "%5"}
            tactics = "Trend takibi stratejileri ve momentum pozisyonları optimize çalışır."
        elif last_price < sma_20 and volatility >= 40.0:
            regime = "AYI & YÜKSEK VOLATİLİTE REJİMİ (Risk-Off / Savunma)"
            recommended_allocation = {"Hisse Senedi": "%30", "Nakit / Para Piyasası": "%50", "Altın / Koruma": "%20"}
            tactics = "Zarar kesler sıkılaştırılmalı, kademeli alım ve nakit rezervi korunmalı."
        else:
            regime = "YATAY / GEÇİŞ REJİMİ (Seçici Piyasa)"
            recommended_allocation = {"Hisse Senedi": "%55", "Nakit / Para Piyasası": "%35", "Altın / Koruma": "%10"}
            tactics = "Destek-direnç salınımları (Mean Reversion) ve temettü hisseleri öne çıkar."

        return {
            "regime": regime,
            "volatility_pct": round(volatility, 1),
            "recommended_allocation": recommended_allocation,
            "tactics": tactics
        }