"""Gün içi işlem araç seti: açılış aralığı kırılımı (ORB), risk kapısı,
pozisyon boyutu ve Monte Carlo "Zaman Makinesi".

Fikirler Jakeschincariol/day-trader-skill (MIT) paketinden alındı; kod BIST ve
ABD seansları için sıfırdan yazıldı. Streamlit'e bağımlı değildir.

Kavramlar
---------
- Açılış aralığı (OR): seansın ilk N dakikasının en yüksek / en düşük fiyatı.
- Kırılım: aralık bittikten sonra kapanışı OR tepesinin üstünde olan ilk tamamlanmış bar.
  Giriş o barın kapanışıdır.
- Plan: zarar kesme (stop) aralığın ortası (veya dibi), hedef = giriş + R x risk.
  Pozisyon seans bitmeden kapatılır.
- Boyut: adet = işlem başı en fazla zarar / hisse başına risk (nakit ve pozisyon
  sınırıyla kırpılır).
- Risk kapısı: her emir kurallardan "Geçti" almadan açılmaz.

Hiçbir fonksiyon aracı kuruma emir göndermez. Eğitim amaçlıdır, yatırım tavsiyesi değildir.
"""
from __future__ import annotations

import json
import math
import os
import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd

from price_guard import clean_prices

BAR_MINUTES = 5
TR_DAYS = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]

# Sürekli işlem seansları. BIST'te 09:55 açılış seansı barı (hacimsiz) ve 18:00
# sonrası kapanış seansı filtrelenir.
SESSIONS = {
    "bist": {"tz": "Europe/Istanbul", "open": time(10, 0), "close": time(18, 0),
             "flat": time(17, 50), "no_entry": time(17, 0), "currency": "TL"},
    "us": {"tz": "America/New_York", "open": time(9, 30), "close": time(16, 0),
           "flat": time(15, 55), "no_entry": time(15, 30), "currency": "$"},
}

# borsapy ile XU030 alınamazsa kullanılan likit BIST hisseleri.
BIST_LIQUID = [
    "AKBNK", "ALARK", "ASELS", "ASTOR", "BIMAS", "EKGYO", "ENKAI", "EREGL", "FROTO",
    "GARAN", "GUBRF", "HEKTS", "ISCTR", "KCHOL", "KONTR", "KRDMD", "MGROS", "OYAKC",
    "PETKM", "PGSUS", "SAHOL", "SASA", "SISE", "TCELL", "THYAO", "TOASO", "TTKOM",
    "TUPRS", "YKBNK", "ULKER",
]
US_LIQUID = [
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD",
    "AVGO", "NFLX", "PLTR", "COIN", "MU", "INTC", "BAC", "JPM", "XOM", "UBER",
]


# ─────────────────────────────────────────────────────────────────────────────
# Yardımcılar
# ─────────────────────────────────────────────────────────────────────────────
def normalize_ticker(sym: str, market: str) -> str:
    s = (sym or "").strip().upper()
    if not s:
        return s
    if market == "bist" and not s.endswith(".IS"):
        s = s + ".IS"
    return s


def _add_minutes(t: time, minutes: int) -> time:
    return (datetime.combine(datetime(2000, 1, 1), t) + timedelta(minutes=minutes)).time()


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        if "Ticker" in (df.columns.names or []):
            df = df.droplevel("Ticker", axis=1)
        else:
            df = df.droplevel(1, axis=1)
    return df


def clean_session(df: pd.DataFrame, market: str, now: datetime | None = None) -> pd.DataFrame:
    """Veriyi piyasa saat dilimine çevirir, sürekli seans dışındaki barları atar
    ve henüz tamamlanmamış son barı düşürür."""
    if df is None or df.empty:
        return pd.DataFrame()
    cfg = SESSIONS[market]
    df = _flatten(df).copy()
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = clean_prices(df[keep].dropna(subset=["Open", "High", "Low", "Close"]))
    if df.empty:
        return df
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    df.index = idx.tz_convert(cfg["tz"])
    t = df.index.time
    df = df[(t >= cfg["open"]) & (t < cfg["close"])]
    now = now or datetime.now(tz=df.index.tz)
    if len(df) and df.index[-1] + timedelta(minutes=BAR_MINUTES) > now:
        df = df.iloc[:-1]
    return df


def fetch_intraday(ticker: str, market: str, period: str = "60d") -> pd.DataFrame:
    """Tek sembol için 5 dakikalık barlar (Yahoo en fazla 60 gün verir)."""
    import yfinance as yf
    raw = yf.download(ticker, period=period, interval="5m", progress=False, auto_adjust=False)
    return clean_session(raw, market)


def fetch_intraday_many(tickers: list[str], market: str, period: str = "5d") -> dict:
    """Birden çok sembol için toplu 5 dakikalık veri. {sembol: df}"""
    import yfinance as yf
    if not tickers:
        return {}
    raw = yf.download(tickers, period=period, interval="5m", progress=False,
                      group_by="ticker", auto_adjust=False, threads=True)
    out = {}
    for tk in tickers:
        try:
            sub = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
            out[tk] = clean_session(sub, market)
        except Exception:
            out[tk] = pd.DataFrame()
    return out


def fetch_daily_many(tickers: list[str], period: str = "6mo") -> dict:
    import yfinance as yf
    if not tickers:
        return {}
    raw = yf.download(tickers, period=period, interval="1d", progress=False,
                      group_by="ticker", auto_adjust=True, threads=True)
    out = {}
    for tk in tickers:
        try:
            sub = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
            out[tk] = clean_prices(_flatten(sub).dropna(subset=["Close"]))
        except Exception:
            out[tk] = pd.DataFrame()
    return out


def bist_universe() -> tuple[list[str], str]:
    """XU030 bileşenleri (borsapy varsa), yoksa sabit likit liste."""
    try:
        import borsapy as bp
        syms = bp.Index("XU030").component_symbols
        if syms:
            return list(syms), "XU030 bileşenleri (borsapy)"
    except Exception:
        pass
    return list(BIST_LIQUID), "Sabit likit BIST listesi (borsapy yok)"


# ─────────────────────────────────────────────────────────────────────────────
# Açılış aralığı kırılımı
# ─────────────────────────────────────────────────────────────────────────────
def opening_range(day: pd.DataFrame, market: str, or_minutes: int = 15):
    """Günün açılış aralığı. Barlar eksikse (ör. işlem durdurma) None döner."""
    cfg = SESSIONS[market]
    end = _add_minutes(cfg["open"], or_minutes)
    t = day.index.time
    rng = day[(t >= cfg["open"]) & (t < end)]
    if len(rng) < or_minutes // BAR_MINUTES:
        return None
    return {"high": float(rng["High"].max()), "low": float(rng["Low"].min()),
            "volume": float(rng["Volume"].sum()) if "Volume" in rng else 0.0, "end": end}


def _complete_until(day: pd.DataFrame, market: str, upto) -> bool:
    """Seans açılışından 'upto' barına kadar 5 dakikalık barlarda boşluk var mı?"""
    cfg = SESSIONS[market]
    part = day[day.index <= upto]
    if part.empty or part.index[0].time() != cfg["open"]:
        return False
    gaps = part.index.to_series().diff().dropna()
    return bool((gaps <= pd.Timedelta(minutes=BAR_MINUTES)).all())


def find_orb_entry(day: pd.DataFrame, market: str, or_minutes: int = 15,
                   no_entry: time | None = None):
    """Aralık sonrası kapanışı OR tepesini aşan ilk tamamlanmış bar."""
    cfg = SESSIONS[market]
    no_entry = no_entry or cfg["no_entry"]
    rng = opening_range(day, market, or_minutes)
    if rng is None:
        return None, None
    after = day[day.index.time >= rng["end"]]
    for ts, bar in after.iterrows():
        bar_end = _add_minutes(ts.time(), BAR_MINUTES)
        if bar_end > no_entry:
            break
        if bar["Close"] > rng["high"]:
            if not _complete_until(day, market, ts):
                return rng, None
            return rng, {"time": ts, "fill_time": bar_end, "price": float(bar["Close"])}
    return rng, None


def make_plan(entry: float, or_high: float, or_low: float, stop_mode: str = "orta",
              r_multiple: float = 1.0):
    """Zarar kesme ve hedef. stop_mode: 'orta' (aralığın ortası) | 'dip' (aralığın dibi)."""
    stop = (or_high + or_low) / 2 if stop_mode == "orta" else or_low
    risk = entry - stop
    if risk <= 0:
        return None
    return {"entry": entry, "stop": stop, "target": entry + r_multiple * risk,
            "risk_per_share": risk, "r_multiple": r_multiple}


# BIST pay piyasası fiyat adımları (fiyat aralığının üst sınırı, adım)
_BIST_TICKS = [(20, 0.01), (50, 0.02), (100, 0.05), (250, 0.10), (500, 0.25),
               (1000, 0.50), (2500, 1.00)]


def tick_size(price: float, market: str) -> float:
    """Fiyat adımı. BIST: 20 TL altı 0,01 ... 250-500 TL 0,25 ... 2500 TL üstü 2,50. ABD: 0,01."""
    if market != "bist":
        return 0.01
    for upper, step in _BIST_TICKS:
        if price < upper:
            return step
    return 2.50


def round_tick(price: float, market: str, how: str = "nearest") -> float:
    """Fiyatı geçerli fiyat adımına yuvarlar. how: 'up' | 'down' | 'nearest'."""
    step = tick_size(price, market)
    n = price / step
    if how == "up":
        n = math.ceil(n - 1e-9)
    elif how == "down":
        n = math.floor(n + 1e-9)
    else:
        n = round(n)
    return round(n * step, 4)


def stop_limit_plan(or_high: float, or_low: float, market: str, stop_mode: str = "orta",
                    r_multiple: float = 1.0, limit_ticks: int = 3):
    """Kırılım olmadan önce aracı kuruma bırakılacak plan.

    - Alış: stop limit emri. Tetik = OR tepesinin bir fiyat adımı üstü; limit = tetik +
      limit_ticks adım (fiyat sıçrarsa en fazla bu fiyattan alınır).
    - Satış: kâr al = hedef, zarar durdur = stop.
    Risk en kötü dolum (limit fiyatı) üzerinden hesaplanır; hedef de limitten R katıdır."""
    trigger = round_tick(or_high + tick_size(or_high, market), market, "up")
    limit = round_tick(trigger + limit_ticks * tick_size(trigger, market), market, "nearest")
    raw_stop = (or_high + or_low) / 2 if stop_mode == "orta" else or_low
    stop = round_tick(raw_stop, market, "down")
    risk = limit - stop
    if risk <= 0:
        return None
    target = round_tick(limit + r_multiple * risk, market, "up")
    return {"trigger": trigger, "limit": limit, "entry": limit, "stop": stop, "target": target,
            "risk_per_share": risk, "r_multiple": r_multiple}


def find_stop_limit_fill(bars: pd.DataFrame, trigger: float, limit: float,
                         cancel_at: time | None = None):
    """Stop limit alış emrinin dolumunu bulur.
    Fiyat tetiğe değince emir 'limit' fiyatlı alışa dönüşür; açılış limitin üstündeyse
    fiyat limite geri inene kadar dolmaz. cancel_at saatinde dolmamış emir iptal sayılır.
    Dönüş: (durum, zaman, fiyat) durum: 'doldu' | 'kaçtı' | 'tetiklenmedi'."""
    triggered = False
    for ts, bar in bars.iterrows():
        if cancel_at is not None and ts.time() >= cancel_at:
            break
        if not triggered:
            if bar["High"] < trigger:
                continue
            triggered = True
            if bar["Open"] < trigger:
                return "doldu", ts, float(trigger)
        if bar["Open"] <= limit:
            return "doldu", ts, float(bar["Open"])
        if bar["Low"] <= limit:
            return "doldu", ts, float(limit)
    return ("kaçtı" if triggered else "tetiklenmedi"), None, None


def position_size(max_loss: float, entry: float, stop: float, cash: float,
                  max_position_pct: float = 100.0, capital: float | None = None) -> dict:
    """adet = en fazla zarar / hisse başına risk; nakit ve pozisyon sınırıyla kırpılır."""
    risk = entry - stop
    if risk <= 0 or entry <= 0:
        return {"shares": 0, "reason": "Zarar kesme girişin altında olmalı"}
    by_risk = math.floor(max_loss / risk)
    by_cash = math.floor(cash / entry)
    cap = capital if capital is not None else cash
    by_pos = math.floor(cap * max_position_pct / 100.0 / entry)
    shares = max(0, min(by_risk, by_cash, by_pos))
    limit = "risk" if shares == by_risk else ("nakit" if shares == by_cash else "pozisyon sınırı")
    return {"shares": shares, "by_risk": by_risk, "by_cash": by_cash, "by_position": by_pos,
            "limited_by": limit, "cost": shares * entry, "max_loss": shares * risk}


def simulate_exit(bars: pd.DataFrame, entry: float, stop: float, target: float,
                  flat: time):
    """Girişten sonraki barlarda çıkışı bulur. Aynı barda hem stop hem hedef
    görülürse ihtiyatlı davranılır: önce stop."""
    for ts, bar in bars.iterrows():
        if ts.time() >= flat:
            return float(bar["Open"]), "Seans sonu", ts
        if bar["Low"] <= stop:
            return float(min(bar["Open"], stop)), "Zarar kesme", ts
        if bar["High"] >= target:
            return float(max(bar["Open"], target)), "Hedef", ts
    if len(bars):
        return float(bars["Close"].iloc[-1]), "Seans sonu", bars.index[-1]
    return entry, "Veri yok", None


def r_result(entry, exit_price, risk, commission_pct):
    pnl = exit_price - entry - commission_pct / 100.0 * (entry + exit_price)
    return pnl / risk if risk > 0 else 0.0, pnl


def orb_backtest(df: pd.DataFrame, market: str, or_minutes: int = 15,
                 stop_mode: str = "orta", r_multiple: float = 1.0,
                 commission_pct: float = 0.1, no_entry: time | None = None,
                 entry_mode: str = "dokunus", limit_ticks: int = 3):
    """Geçmiş her seansta ORB kurallarını uygular. Dönüş: (işlemler_df, özet).

    entry_mode:
      'dokunus'  — önceden bırakılmış stop limit alış (Midas'taki gibi). Fiyat tetiğe
                   değince limit fiyatına kadar dolar. Dolum barında stop da görülürse
                   ihtiyatla stop sayılır.
      'kapanis'  — 5 dakikalık bar OR tepesinin üstünde kapanınca, kapanış fiyatından giriş.
    R, plandaki risk (dokunus: limit - stop) üzerinden ölçülür."""
    cfg = SESSIONS[market]
    no_entry = no_entry or cfg["no_entry"]
    rows, days, missed = [], 0, 0
    if df is None or df.empty:  # Yahoo veri vermediğinde clean_session boş tablo döner
        return pd.DataFrame(), {"days": 0, "trades": 0, "missed": 0}
    for d, day in df.groupby(df.index.date):
        days += 1
        if entry_mode == "dokunus":
            rng = opening_range(day, market, or_minutes)
            if rng is None:
                continue
            plan = stop_limit_plan(rng["high"], rng["low"], market, stop_mode, r_multiple, limit_ticks)
            if not plan:
                continue
            after_or = day[day.index.time >= rng["end"]]
            status, fts, fill = find_stop_limit_fill(after_or, plan["trigger"], plan["limit"], no_entry)
            if status == "kaçtı":
                missed += 1
            if status != "doldu":
                continue
            fill_bar = day.loc[fts]
            fill_time = fts.strftime("%H:%M")
            if fill_bar["Low"] <= plan["stop"]:
                exit_px, reason, ets = plan["stop"], "Zarar kesme", fts
            else:
                exit_px, reason, ets = simulate_exit(day[day.index > fts], fill, plan["stop"],
                                                     plan["target"], cfg["flat"])
            entry_px = fill
        else:
            rng, sig = find_orb_entry(day, market, or_minutes, no_entry)
            if not sig:
                continue
            plan = make_plan(sig["price"], rng["high"], rng["low"], stop_mode, r_multiple)
            if not plan:
                continue
            entry_px, fill_time = plan["entry"], sig["fill_time"].strftime("%H:%M")
            exit_px, reason, ets = simulate_exit(day[day.index > sig["time"]], entry_px, plan["stop"],
                                                 plan["target"], cfg["flat"])
        pnl = exit_px - entry_px - commission_pct / 100.0 * (entry_px + exit_px)
        r = pnl / plan["risk_per_share"]
        rows.append({"Tarih": d, "Giriş saati": fill_time,
                     "Giriş": entry_px, "Stop": plan["stop"], "Hedef": plan["target"],
                     "Çıkış": exit_px, "Çıkış nedeni": reason,
                     "Çıkış saati": ets.strftime("%H:%M") if ets is not None else "-",
                     "R": r, "Hisse başı K/Z": pnl})
    trades = pd.DataFrame(rows)
    summary = {"days": days, "trades": len(trades), "missed": missed}
    if len(trades):
        wins = trades["R"] > 0
        summary.update({
            "win_rate": float(wins.mean() * 100),
            "avg_r": float(trades["R"].mean()),
            "total_r": float(trades["R"].sum()),
            "avg_win_r": float(trades.loc[wins, "R"].mean()) if wins.any() else 0.0,
            "avg_loss_r": float(trades.loc[~wins, "R"].mean()) if (~wins).any() else 0.0,
            "max_dd_r": float((trades["R"].cumsum() - trades["R"].cumsum().cummax()).min()),
            "exit_counts": trades["Çıkış nedeni"].value_counts().to_dict(),
        })
    return trades, summary


# ─────────────────────────────────────────────────────────────────────────────
# Günlük kurulumlar (günlük kapanışlarla)
# ─────────────────────────────────────────────────────────────────────────────
def _rsi_wilder(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def daily_setups(daily: pd.DataFrame) -> list[str]:
    """20 gün kırılımı, bayrak, SMA20 geri alımı, aşırı satım, aşırı satımdan dönüş."""
    c = daily["Close"].dropna()
    if len(c) < 30:
        return []
    out = []
    if c.iloc[-1] > c.iloc[-21:-1].max():
        out.append("20 gün kırılımı")
    pole = c.iloc[-6] / c.iloc[-16] - 1
    last5 = c.iloc[-5:]
    if pole > 0.10 and (last5.max() / last5.min() - 1) < 0.05:
        out.append("Boğa bayrağı")
    sma = c.rolling(20).mean()
    if c.iloc[-2] < sma.iloc[-2] and c.iloc[-1] > sma.iloc[-1]:
        out.append("SMA20 geri alındı")
    rsi = _rsi_wilder(c)
    if rsi.iloc[-1] < 30:
        out.append("Aşırı satım (RSI<30)")
    if rsi.iloc[-2] < 30 and c.iloc[-1] > c.iloc[-2]:
        out.append("Aşırı satımdan dönüş")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Tarama
# ─────────────────────────────────────────────────────────────────────────────
SCAN_ORDER = {"Bekleyen emir kur": 0, "Tetiklendi, limit içinde": 1, "Aralığın altına düştü": 2,
              "Kaçtı (kovalama)": 3, "Tetiklendi, stop oldu": 4, "Giriş saati geçti": 5,
              "Aralık oluşmadı": 6, "Veri yok": 7}
PLACEABLE = ("Bekleyen emir kur", "Tetiklendi, limit içinde", "Aralığın altına düştü")


def scan_orb(tickers: list[str], market: str, or_minutes: int = 15,
             stop_mode: str = "orta", r_multiple: float = 1.0, limit_ticks: int = 3,
             with_daily: bool = True, now: datetime | None = None) -> pd.DataFrame:
    """Son seans için stop limit planı ve durumu + günlük kurulumlar.

    Durumlar:
      Bekleyen emir kur         fiyat henüz tetiğe değmedi; stop limit alış bırakılabilir
      Tetiklendi, limit içinde  tetik görüldü ama son fiyat hâlâ limitin altında/eşit
      Kaçtı (kovalama)          tetik görüldü, fiyat limitin üstünde
      Aralığın altına düştü     tetiklenmedi, fiyat aralık dibinin altında (emir bırakılabilir, zayıf)
      Tetiklendi, stop oldu     tetik görüldü, fiyat sonra zarar durdurun altına indi
      Giriş saati geçti         son giriş saati geçti (bugün için emir bırakılmaz)"""
    cfg = SESSIONS[market]
    now_t = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=cfg["tz"])
    intraday = fetch_intraday_many(tickers, market, period="5d")
    daily = fetch_daily_many(tickers) if with_daily else {}
    rows = []
    for tk in tickers:
        df = intraday.get(tk)
        row = {"Sembol": tk.replace(".IS", ""), "Durum": "Veri yok"}
        if df is None or df.empty:
            rows.append(row)
            continue
        last_day = df.index[-1].date()
        days = sorted(set(df.index.date))
        day = df[df.index.date == last_day]
        prev = df[df.index.date != last_day]
        last = float(day["Close"].iloc[-1])
        row.update({"Seans": last_day.strftime("%d.%m"), "Son fiyat": last,
                    "Veri saati": _add_minutes(day.index[-1].time(), BAR_MINUTES).strftime("%H:%M")})
        rng = opening_range(day, market, or_minutes)
        if rng is None:
            row["Durum"] = "Aralık oluşmadı"
        else:
            prev_or = [opening_range(prev[prev.index.date == d], market, or_minutes) for d in days[:-1]]
            prev_vols = [p["volume"] for p in prev_or if p and p["volume"] > 0]
            if prev_vols and rng["volume"] > 0:
                row["Göreli hacim"] = rng["volume"] / float(np.mean(prev_vols))
            plan = stop_limit_plan(rng["high"], rng["low"], market, stop_mode, r_multiple, limit_ticks)
            if plan:
                row.update({"Tetik": plan["trigger"], "Limit": plan["limit"], "Stop": plan["stop"],
                            "Hedef": plan["target"], "Tetiğe mesafe %": (plan["trigger"] / last - 1) * 100})
                after = day[day.index.time >= rng["end"]]
                hit = after[after["High"] >= plan["trigger"]]
                is_today = last_day == now_t.date()
                if is_today and now_t.time() >= cfg["no_entry"]:
                    row["Durum"] = "Giriş saati geçti"
                elif hit.empty:
                    row["Durum"] = "Bekleyen emir kur" if last >= rng["low"] else "Aralığın altına düştü"
                else:
                    row["Tetik saati"] = hit.index[0].strftime("%H:%M")
                    if last <= plan["stop"]:
                        row["Durum"] = "Tetiklendi, stop oldu"
                    elif last <= plan["limit"]:
                        row["Durum"] = "Tetiklendi, limit içinde"
                    else:
                        row["Durum"] = "Kaçtı (kovalama)"
            else:
                row["Durum"] = "Aralık oluşmadı"
        if with_daily and tk in daily and not daily[tk].empty:
            row["Günlük kurulum"] = ", ".join(daily_setups(daily[tk])) or "-"
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_o"] = out["Durum"].map(SCAN_ORDER).fillna(9)
    sort_cols = ["_o"] + (["Göreli hacim"] if "Göreli hacim" in out else [])
    out = out.sort_values(sort_cols, ascending=[True] + [False] * (len(sort_cols) - 1))
    return out.drop(columns="_o").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Risk kapısı
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class RiskRules:
    capital: float = 100000.0
    max_loss_per_trade: float = 1000.0
    daily_loss_limit: float = 3000.0
    max_trades_per_day: int = 3
    min_rr: float = 1.0
    max_position_pct: float = 25.0
    entry_start: time = time(10, 15)
    entry_end: time = time(17, 0)
    check_time: bool = True


def check_order(order: dict, rules: RiskRules, today_trades: list[dict],
                market: str, now: datetime | None = None) -> tuple[bool, list[dict]]:
    """Emri kurallardan geçirir. order: {entry, stop, target, shares}.
    today_trades: bugünkü defter kayıtları ({'pnl', 'status': 'bekliyor'|'açık'|'kapalı'|'iptal', 'risk', 'cost'}).
    Bekleyen emirler en kötü durum (limitten dolum, stopta çıkış) ile açık sayılır.
    Dönüş: (hepsi geçti mi, [{'Kural', 'Sonuç', 'Ayrıntı'}])"""
    cfg = SESSIONS[market]
    cur = cfg["currency"]
    entry, stop, target, shares = (float(order.get(k, 0) or 0) for k in ("entry", "stop", "target", "shares"))
    shares = int(shares)
    risk_ps = entry - stop
    trade_risk = shares * risk_ps
    today_trades = [t for t in today_trades if t.get("status") != "iptal"]
    realized = sum(t.get("pnl", 0.0) for t in today_trades if t.get("status") == "kapalı")
    live = [t for t in today_trades if t.get("status") in ("açık", "bekliyor")]
    open_risk = sum(t.get("risk", 0.0) for t in live)
    open_cost = sum(t.get("cost", 0.0) for t in live)
    cash = rules.capital + realized - open_cost
    checks = []

    def add(name, ok, detail):
        checks.append({"Kural": name, "Sonuç": "Geçti" if ok else "Kaldı", "Ayrıntı": detail})

    add("Geçerli plan", shares > 0 and risk_ps > 0 and target > entry,
        f"Stop {stop:.2f} < giriş {entry:.2f} < hedef {target:.2f}, adet {shares}")
    add("İşlem başı en fazla zarar", 0 < trade_risk <= rules.max_loss_per_trade + 1e-9,
        f"{trade_risk:,.2f} {cur} / sınır {rules.max_loss_per_trade:,.2f} {cur}")
    rr = (target - entry) / risk_ps if risk_ps > 0 else 0
    add("Getiri / risk oranı", rr >= rules.min_rr - 1e-9, f"{rr:.2f} / en az {rules.min_rr:.2f}")
    worst_day = -min(realized, 0) + open_risk + trade_risk
    add("Günlük zarar limiti", worst_day <= rules.daily_loss_limit + 1e-9,
        f"Bugünkü zarar {-min(realized, 0):,.2f} + açık risk {open_risk:,.2f} + bu işlem {trade_risk:,.2f} "
        f"= {worst_day:,.2f} / sınır {rules.daily_loss_limit:,.2f} {cur}")
    add("Günlük işlem sayısı", len(today_trades) < rules.max_trades_per_day,
        f"Bugün {len(today_trades)} işlem / sınır {rules.max_trades_per_day}")
    cost = shares * entry
    add("Nakit", cost <= cash + 1e-9, f"Tutar {cost:,.2f} / kullanılabilir {cash:,.2f} {cur}")
    pos_lim = rules.capital * rules.max_position_pct / 100
    add("Pozisyon büyüklüğü", cost <= pos_lim + 1e-9,
        f"Tutar {cost:,.2f} / sınır {pos_lim:,.2f} {cur} (%{rules.max_position_pct:.0f})")
    if rules.check_time:
        now_t = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=cfg["tz"])
        now_t = now_t.tz_localize(cfg["tz"]) if now_t.tzinfo is None else now_t.tz_convert(cfg["tz"])
        weekday_ok = now_t.weekday() < 5
        in_win = weekday_ok and rules.entry_start <= now_t.time() <= rules.entry_end
        add("Giriş saati", in_win,
            f"Şimdi {TR_DAYS[now_t.weekday()]} {now_t.strftime('%H:%M')} ({cfg['tz']}) / pencere "
            f"{rules.entry_start.strftime('%H:%M')}-{rules.entry_end.strftime('%H:%M')}")
    ok = all(c["Sonuç"] == "Geçti" for c in checks)
    return ok, checks


GATE_MIN_TRADES, GATE_MIN_T, GATE_MIN_PAPER = 30, 2.0, 20


def real_money_gate(bt_trades: pd.DataFrame, journal: list[dict], market: str) -> tuple[bool, list[dict]]:
    """Plan gerçek parayla girilebilir mi? Ölçütler sabittir; sonuca göre gevşetilmemelidir.

    1) Aynı ayarlarla ORB geçmiş testi: en az 30 işlem, komisyon dahil ortalama R > 0 ve t >= 2.
    2) Paper defteri: bu piyasada en az 20 kapalı işlem ve toplamda kâr.
    Geçmek kazanç garantisi değildir; 30 hissede denenirse şansla geçen de çıkar."""
    r = bt_trades["R"].astype(float) if bt_trades is not None and len(bt_trades) else pd.Series(dtype=float)
    n, mean = len(r), float(r.mean()) if len(r) else 0.0
    sd = float(r.std()) if n > 1 else 0.0
    t = mean / (sd / n ** 0.5) if sd > 0 else 0.0
    closed = [x for x in journal if x.get("market") == market and x.get("status") == "kapalı"]
    pnl = sum(x.get("pnl", 0.0) for x in closed)
    rows = [("Geçmiş testte işlem sayısı", n >= GATE_MIN_TRADES, f"{n} / en az {GATE_MIN_TRADES}"),
            ("Geçmiş testte kazanç (komisyon dahil)", mean > 0 and t >= GATE_MIN_T,
             f"İşlem başı {mean:+.2f}R, t = {t:.1f} / en az {GATE_MIN_T:.0f}"),
            ("Paper defterinde işlem sayısı", len(closed) >= GATE_MIN_PAPER,
             f"{len(closed)} kapalı işlem / en az {GATE_MIN_PAPER}"),
            ("Paper defterinde kazanç", bool(closed) and pnl > 0, f"Toplam {pnl:+,.2f} {SESSIONS[market]['currency']}")]
    return all(ok for _, ok, _ in rows), [{"Kural": k, "Sonuç": "Geçti" if ok else "Kaldı", "Ayrıntı": d}
                                          for k, ok, d in rows]


# ─────────────────────────────────────────────────────────────────────────────
# Zaman Makinesi (Monte Carlo)
# ─────────────────────────────────────────────────────────────────────────────
def _bar_ratio_matrix(df: pd.DataFrame, market: str, slots: list[time]):
    """Gün x zaman dilimi matrisleri: her bar için (yüksek, düşük, kapanış) / önceki kapanış."""
    hi, lo, cl = [], [], []
    for _, day in df.groupby(df.index.date):
        prev_close = day["Close"].shift(1)
        prev_close.iloc[0] = day["Open"].iloc[0]
        r = pd.DataFrame({"h": (day["High"] / prev_close).values,
                          "l": (day["Low"] / prev_close).values,
                          "c": (day["Close"] / prev_close).values}, index=day.index.time)
        r = r[~r.index.duplicated()].reindex(slots)
        if r["c"].isna().mean() > 0.2:
            continue
        r = r.fillna(1.0)
        hi.append(r["h"].values); lo.append(r["l"].values); cl.append(r["c"].values)
    if not cl:
        return None
    return np.array(hi), np.array(lo), np.array(cl)


def time_machine(df: pd.DataFrame, market: str, entry: float, stop: float, target: float,
                 start: time, n_sims: int = 10000, commission_pct: float = 0.1,
                 seed: int | None = 42, n_paths: int = 60) -> dict | None:
    """Hissenin kendi geçmiş 5 dakikalık barlarından, her zaman dilimi için ayrı
    örnekleme yaparak n_sims sanal seans üretir. Pozisyon 'start' saatinde
    'entry' fiyatından açılır; stop, hedef veya seans sonu ile kapanır.
    Aynı barda ikisi birden görülürse stop sayılır. Bu bir simülasyondur, tahmin değildir."""
    cfg = SESSIONS[market]
    slots = []
    t = start
    while t < cfg["flat"]:
        slots.append(t)
        t = _add_minutes(t, BAR_MINUTES)
    if not slots or entry <= stop or target <= entry:
        return None
    mats = _bar_ratio_matrix(df, market, slots)
    if mats is None:
        return None
    H, L, C = mats
    n_days, n_slots = C.shape
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_days, size=(n_sims, n_slots))
    cols = np.arange(n_slots)
    c = C[pick, cols]
    h = H[pick, cols]
    l = L[pick, cols]
    close_path = entry * np.cumprod(c, axis=1)
    prev = np.concatenate([np.full((n_sims, 1), entry), close_path[:, :-1]], axis=1)
    high_path = prev * h
    low_path = prev * l

    big = n_slots + 1
    stop_hit = np.where((low_path <= stop).any(axis=1), (low_path <= stop).argmax(axis=1), big)
    tgt_hit = np.where((high_path >= target).any(axis=1), (high_path >= target).argmax(axis=1), big)
    outcome = np.where((stop_hit <= tgt_hit) & (stop_hit < big), 0,
                       np.where(tgt_hit < big, 1, 2))  # 0 stop, 1 hedef, 2 seans sonu
    exit_px = np.where(outcome == 0, stop, np.where(outcome == 1, target, close_path[:, -1]))
    risk = entry - stop
    pnl = exit_px - entry - commission_pct / 100.0 * (entry + exit_px)
    r = pnl / risk
    show = min(n_paths, n_sims)
    return {
        "n_sims": n_sims, "n_days": n_days, "slots": slots,
        "p_stop": float((outcome == 0).mean() * 100),
        "p_target": float((outcome == 1).mean() * 100),
        "p_flat": float((outcome == 2).mean() * 100),
        "flat_win": float(((outcome == 2) & (r > 0)).mean() * 100),
        "exp_r": float(r.mean()), "median_r": float(np.median(r)),
        "p5_r": float(np.percentile(r, 5)), "p95_r": float(np.percentile(r, 95)),
        "win_rate": float((r > 0).mean() * 100),
        "r_values": r, "sample_paths": close_path[:show], "outcomes": outcome[:show],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Paper işlem defteri (JSON dosyası)
# ─────────────────────────────────────────────────────────────────────────────
JOURNAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "day_trade_journal.json")


def load_journal(path: str | None = None) -> list[dict]:
    path = path or JOURNAL_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_journal(trades: list[dict], path: str | None = None) -> None:
    path = path or JOURNAL_PATH
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(trades, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def today_trades(trades: list[dict], market: str) -> list[dict]:
    today = pd.Timestamp.now(tz=SESSIONS[market]["tz"]).strftime("%Y-%m-%d")
    return [t for t in trades if t.get("date") == today and t.get("market") == market]


def open_trade(trades: list[dict], market: str, ticker: str, entry: float, stop: float,
               target: float, shares: int, trigger: float | None = None) -> dict:
    """trigger verilirse kayıt 'bekliyor' (stop limit alış) olarak açılır; 'entry' limit fiyatıdır."""
    now = pd.Timestamp.now(tz=SESSIONS[market]["tz"])
    pending = trigger is not None
    rec = {"id": f"{now.strftime('%Y%m%d%H%M%S')}-{ticker}-{uuid.uuid4().hex[:6]}",
           "date": now.strftime("%Y-%m-%d"), "opened": now.strftime("%H:%M"), "market": market,
           "ticker": ticker, "trigger": trigger, "limit": entry if pending else None,
           "entry": entry, "stop": stop, "target": target, "shares": int(shares),
           "risk": (entry - stop) * shares, "cost": entry * shares,
           "status": "bekliyor" if pending else "açık", "filled": None if pending else now.strftime("%H:%M"),
           "exit": None, "pnl": 0.0, "reason": ""}
    trades.append(rec)
    return rec


def _settle(t: dict, exit_price: float, reason: str, when: str, commission_pct: float):
    gross = (exit_price - t["entry"]) * t["shares"]
    comm = commission_pct / 100.0 * (t["entry"] + exit_price) * t["shares"]
    t.update({"status": "kapalı", "exit": float(exit_price), "pnl": float(gross - comm),
              "reason": reason, "closed": when})


def update_journal(trades: list[dict], bars_for, commission_pct: float = 0.1,
                   now: datetime | None = None) -> list[str]:
    """Bekleyen ve açık kayıtları gelen barlarla ilerletir (paper simülasyon).
    bars_for(ticker, market) -> 5 dakikalık barlar. Dönüş: değişiklik mesajları.

    bekliyor -> açık    fiyat tetiğe değip limit içinde dolduysa
    bekliyor -> iptal   son giriş saatine kadar dolmadıysa
    açık     -> kapalı  zarar durdur / kâr al görüldüyse veya kapanış saati geldiyse"""
    msgs = []
    for t in trades:
        if t.get("status") not in ("bekliyor", "açık"):
            continue
        cfg = SESSIONS[t["market"]]
        now_t = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=cfg["tz"])
        try:
            df = bars_for(t["ticker"], t["market"])
        except Exception:
            continue
        if df is None or df.empty:
            continue
        day = df[df.index.strftime("%Y-%m-%d") == t["date"]]
        data_end = (day.index[-1] + timedelta(minutes=BAR_MINUTES)) if len(day) else None
        day_over = t["date"] < now_t.strftime("%Y-%m-%d") or now_t.time() >= cfg["close"]
        if t["status"] == "bekliyor":
            hh, mm = map(int, t["opened"].split(":"))
            since = day[day.index.time >= time(hh, mm - mm % BAR_MINUTES)]
            status, fts, fill = find_stop_limit_fill(since, t["trigger"], t["limit"], cfg["no_entry"])
            if status == "doldu":
                t.update({"status": "açık", "entry": fill, "filled": fts.strftime("%H:%M"),
                          "risk": (fill - t["stop"]) * t["shares"], "cost": fill * t["shares"]})
                msgs.append(f"{t['ticker']}: stop limit alış {fill:.2f} fiyatından doldu ({t['filled']}).")
            else:
                past_cutoff = day_over or (data_end is not None and data_end.time() >= cfg["no_entry"])
                if past_cutoff:
                    t.update({"status": "iptal", "reason": "Kaçtı" if status == "kaçtı" else "Tetiklenmedi"})
                    msgs.append(f"{t['ticker']}: alış emri {t['reason'].lower()}, iptal sayıldı.")
                continue
        # açık pozisyon: dolum barından sonraki barlar
        hh, mm = map(int, t["filled"].split(":"))
        fill_ts = time(hh, mm - mm % BAR_MINUTES)
        fill_bar = day[day.index.time == fill_ts]
        if len(fill_bar) and t.get("trigger") is not None and fill_bar["Low"].iloc[0] <= t["stop"]:
            _settle(t, t["stop"], "Zarar durdur", t["filled"], commission_pct)
        else:
            for ts, bar in day[day.index.time > fill_ts].iterrows():
                if ts.time() >= cfg["flat"]:
                    _settle(t, float(bar["Open"]), "Seans sonu", ts.strftime("%H:%M"), commission_pct)
                    break
                if bar["Low"] <= t["stop"]:
                    _settle(t, float(min(bar["Open"], t["stop"])), "Zarar durdur", ts.strftime("%H:%M"), commission_pct)
                    break
                if bar["High"] >= t["target"]:
                    _settle(t, float(max(bar["Open"], t["target"])), "Kâr al", ts.strftime("%H:%M"), commission_pct)
                    break
            else:
                if day_over and len(day):
                    _settle(t, float(day["Close"].iloc[-1]), "Seans sonu", "kapanış", commission_pct)
        if t["status"] == "kapalı":
            msgs.append(f"{t['ticker']}: {t['reason'].lower()} ile kapandı, K/Z {t['pnl']:+,.2f}.")
    return msgs


def close_trade(trades: list[dict], trade_id: str, exit_price: float, reason: str,
                commission_pct: float = 0.1) -> dict | None:
    for t in trades:
        if t["id"] == trade_id and t["status"] == "açık":
            gross = (exit_price - t["entry"]) * t["shares"]
            comm = commission_pct / 100.0 * (t["entry"] + exit_price) * t["shares"]
            t.update({"status": "kapalı", "exit": exit_price, "pnl": gross - comm, "reason": reason,
                      "closed": pd.Timestamp.now(tz=SESSIONS[t["market"]]["tz"]).strftime("%H:%M")})
            return t
    return None


def cancel_trade(trades: list[dict], trade_id: str) -> dict | None:
    """Bekleyen (dolmamış) alış emrini iptal eder."""
    for t in trades:
        if t["id"] == trade_id and t["status"] == "bekliyor":
            t.update({"status": "iptal", "reason": "Elle iptal"})
            return t
    return None
