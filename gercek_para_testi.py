"""Gerçek para güvenliği testleri: veri birimleri, hata gösterimi, risk kapısı, emir köprüsü.

İnternet gerekmez. Çalıştırma: py gercek_para_testi.py   (kalan test varsa çıkış kodu 1)
"""
import json
import logging
import os
import sys
import tempfile
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
logging.disable(logging.WARNING)  # Streamlit'in "bare mode" uyarıları

import numpy as np
import pandas as pd

import advanced_finai_engine as eng
import day_trade_toolkit as dt
import extension_server as srv
import stock_analyzer as sa

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"  {'GEÇTİ' if ok else 'KALDI'}  {name}" + (f"  ({detail})" if detail and not ok else ""))


print("1. Temel veri birimleri")
aapl = sa.normalize_info({"dividendYield": 0.33, "currency": "USD", "financialCurrency": "USD", "priceToBook": 50.0})
check("Temettü %0,33 kesre çevrilir", abs(aapl["dividendYield"] - 0.0033) < 1e-9)
check("Aynı para biriminde PD/DD değişmez", aapl["priceToBook"] == 50.0)
raw = {"currency": "TRY", "financialCurrency": "USD", "priceToBook": 20.0, "enterpriseToEbitda": 9.0}
thy = sa.normalize_info(raw, fx=lambda a, b: 40.0)
check("Farklı para biriminde PD/DD kurla düzelir", abs(thy["priceToBook"] - 0.5) < 1e-9 and thy["enterpriseToEbitda"] is None)
check("Kur yoksa yanlış PD/DD gösterilmez", sa.normalize_info(raw, fx=lambda a, b: None)["priceToBook"] is None)

print("2. Eksik veri 'Kaldı' sayılmaz")
moat = eng.BerkshireMoatEngine.evaluate_moat({"returnOnEquity": 0.3, "profitMargins": 0.2}) \
    if hasattr(eng.BerkshireMoatEngine, "evaluate_moat") else None
if moat is None:
    from ai_integrations import run_berkshire_moat_analysis
    moat = run_berkshire_moat_analysis({"returnOnEquity": 0.3, "profitMargins": 0.2})
by_id = {c["id"]: c for c in moat["checklist"]}
check("F/K yoksa madde 'Veri yok'", by_id[7]["durum"] is None and moat["total_rules"] < 10)
check("Az veriyle kalite notu verilmez", "YETERSİZ" in moat["rating"], moat["rating"])

print("3. Hatalar gizlenmez")
_items, _pipe = sa.yahoo_news_items, sa.get_sentiment_pipeline


class _BrokenTranslator:
    def __init__(self, **_):
        pass

    def translate(self, _):
        raise ConnectionError("429")


sa.get_sentiment_pipeline = lambda: (lambda texts, **k: [{"label": "positive", "score": 0.9} for _ in texts])
_tv, sa.fetch_tradingview_news = sa.fetch_tradingview_news, lambda t: [{"title": "Kâr arttı", "link": "", "source": "TV"}]
_mi, sa.fetch_midas_news = sa.fetch_midas_news, lambda t: []
_news = getattr(sa.get_finbert_sentiment, "__wrapped__", sa.get_finbert_sentiment)
sa.yahoo_news_items = lambda *a, **k: []
_real, sa.GoogleTranslator = sa.GoogleTranslator, _BrokenTranslator
try:
    _news("TESTX")
    check("Çeviri hatası nötr skor gibi dönmez", False, "istisna oluşmadı")
except RuntimeError:
    check("Çeviri hatası nötr skor gibi dönmez", True)
except Exception as exc:
    check("Çeviri hatası nötr skor gibi dönmez", False, repr(exc))
sa.yahoo_news_items = lambda *a, **k: [{"title": "Company profit rises", "link": ""}]
_, _read = _news("TESTY")
check("Çevrilemeyen haber sayısı bildirilir", len(_read) == 1 and _read[0]["skipped"] == 1)
sa.GoogleTranslator, sa.yahoo_news_items, sa.get_sentiment_pipeline = _real, _items, _pipe
sa.fetch_tradingview_news, sa.fetch_midas_news = _tv, _mi

print("4. Risk ölçüleri")
_days = pd.bdate_range("2025-01-01", periods=60)
check("Gerçek TL faizi risk ölçüsüne girer",
      sa.performance_metrics(pd.Series(np.linspace(100, 101, 60), index=_days), "TL")["cash_annual"] > 0.1)
days = pd.bdate_range("2025-01-01", "2025-12-31")
rng = np.random.default_rng(1)
flat = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.03, len(days))), index=days)
_cash, sa.cash_returns = sa.cash_returns, lambda idx, cur: pd.Series(np.r_[0, np.full(len(idx) - 1, 0.001)], index=idx)
m = sa.performance_metrics(flat, "TL")
years = (days[-1] - days[0]).days / 365.25
check("Yıllık getiri bileşiktir", abs(m["ann_ret"] - ((flat.iloc[-1] / flat.iloc[0]) ** (1 / years) - 1)) < 1e-9)
steady = pd.Series(100 * np.cumprod(np.where(np.arange(len(days)) % 2, 1.0008, 1.0009)), index=days)
check("Faizin altında kalan getirinin Sharpe'ı eksidir", sa.performance_metrics(steady, "TL")["sharpe"] < 0)
closes = {t: pd.DataFrame({"Close": 100 * np.cumprod(1 + rng.normal(0.002, 0.02, len(days)))}, index=days)
          for t in ("AAA", "BBB", "CCC")}
_fetch, sa.fetch_data = sa.fetch_data, lambda t, **k: (closes[t], t)
opt = getattr(sa.calculate_portfolio_optimization, "__wrapped__", sa.calculate_portfolio_optimization)
a, b = opt(list(closes)), opt(list(closes))
check("Portföy eniyilemesi her seferinde aynı sonucu verir", a["max_sharpe"]["weights"] == b["max_sharpe"]["weights"])
check("Çözüm 5000 rastgele denemenin hepsinden iyi",
      a["max_sharpe"]["sharpe"] >= a["results"][2].max() - 1e-9 and a["min_vol"]["volatility"] <= a["results"][1].min() + 1e-9
      and np.argmax(a["results"][2]) == 0)
sa.cash_returns, sa.fetch_data = _cash, _fetch

print("5. Gerçek para kapısı")
paper = [{"market": "bist", "status": "kapalı", "pnl": 10.0}] * 20
good = pd.DataFrame({"R": [1.0, 0.8, -0.5] * 20})
check("İyi test + kârlı defter geçer", dt.real_money_gate(good, paper, "bist")[0])
check("Zararlı geçmiş test kalır", not dt.real_money_gate(-good, paper, "bist")[0])
check("Az işlem kalır", not dt.real_money_gate(good.head(9), paper, "bist")[0])
check("Boş test kalır", not dt.real_money_gate(pd.DataFrame(), paper, "bist")[0])
check("Defter boşsa kalır", not dt.real_money_gate(good, [], "bist")[0])
check("Başka piyasanın defteri sayılmaz", not dt.real_money_gate(good, paper, "us")[0])

print("6. Emir köprüsü")
with tempfile.TemporaryDirectory() as tmp:
    srv.ORDERS_FILE, srv.DATA_FILE, srv.TOKEN_FILE = (os.path.join(tmp, n) for n in ("o.json", "d.json", "t"))
    c, H = srv.app.test_client(), {"X-Token": srv.load_token()}
    order = {"ticker": "THYAO.IS", "action": "buy", "quantity": 5}
    post = lambda body, **h: c.post("/api/send_order", json=body, headers={**H, **h})
    check("Anahtarsız emir reddedilir", c.post("/api/send_order", json=order).status_code == 401)
    check("Anahtarsız kuyruk okunamaz", c.get("/api/pending_orders").status_code == 401)
    check("Web sayfası anahtarla bile reddedilir", post(order, Origin="https://kotu.example").status_code == 403)
    check("Yabancı Host reddedilir", post(order, Host="kotu.example").status_code == 403)
    bad = [{**order, "quantity": q} for q in (0, -5, 1.5, "5", True, 10**9)] + \
          [{**order, "action": "HOLD"}, {**order, "ticker": "<img>"}, {**order, "price": -1}, [], None]
    check("Geçersiz emirler reddedilir", all(post(x).status_code in (400, 415) for x in bad))
    r = post(order)
    check("Geçerli emir kuyruğa girer", r.status_code == 200 and len(c.get("/api/pending_orders", headers=H).json) == 1)
    check("Aynı emir iki kez girmez", post(order).status_code == 409)
    upd = lambda st: c.post("/api/update_order_status", json={"id": r.json["order"]["id"], "status": st}, headers=H)
    check("'executed' durumu kabul edilmez", upd("executed").status_code == 400)
    check("Hazırlanan emir yeniden işlenmez", upd("prepared").status_code == 200 and upd("prepared").status_code == 409)
    post({**order, "ticker": "AAPL"})
    old = srv.load_orders()
    old[-1]["created"] -= srv.ORDER_TTL + 1
    srv._write(srv.ORDERS_FILE, old + [{"id": 1, "ticker": "AGROT", "action": "BUY", "quantity": 1, "status": "pending"}])
    check("Eski ve tarihsiz emirler zaman aşımına uğrar", c.get("/api/pending_orders", headers=H).json == [])
js = open(os.path.join(srv.BASE, "chrome_extension", "content.js"), encoding="utf-8").read()
check("Eklenti tek bir düğmeye (Al/Sat) basar", js.count(".click()") == 1 and "candidates[0].click()" in js)

print(f"\nSONUÇ: {'HEPSİ GEÇTİ' if not fails else f'{fails} TEST KALDI'}")
sys.exit(1 if fails else 0)
