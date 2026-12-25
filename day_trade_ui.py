"""'Gün İçi İşlem Masası' sekmesi: ORB taraması, stop limit planı + risk kapısı,
Midas emir kartı, Zaman Makinesi, ORB geçmiş testi ve paper işlem defteri.

Veri ~15 dk gecikmeli olduğu için kırılım kovalanmaz: plan, kırılım olmadan önce
aracı kuruma stop limit alış + kâr al / zarar durdur satış olarak bırakılır; emri
aracı kurum gerçek zamanlı tetikler.

app.py içinden `render_day_trade_desk(show_fig)` ile çağrılır. Hesaplar
day_trade_toolkit.py'dedir. Hiçbir yer aracı kuruma emir göndermez.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import day_trade_toolkit as dt

_UP, _DOWN, _ACCENT, _MUTED = "#26A69A", "#EF5350", "#D9A441", "#8B93A1"
_MARKETS = {"Borsa İstanbul": "bist", "ABD": "us"}
_PLAN_KEYS = ("dt_trigger", "dt_limit", "dt_stop", "dt_target")


@st.cache_data(ttl=120, show_spinner=False)
def _intraday(ticker: str, market: str) -> pd.DataFrame:
    return dt.fetch_intraday(ticker, market, period="60d")


@st.cache_data(ttl=120, show_spinner=False)
def _scan(tickers: tuple, market: str, or_minutes: int, stop_mode: str, r_mult: float,
          limit_ticks: int) -> pd.DataFrame:
    return dt.scan_orb(list(tickers), market, or_minutes, stop_mode, r_mult, limit_ticks)


@st.cache_data(ttl=3600, show_spinner=False)
def _bist_universe():
    return dt.bist_universe()


def _layout(fig, title, height=320):
    fig.update_layout(title=title, height=height, paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                      font=dict(color="#D1D4DC"), margin=dict(l=10, r=10, t=40, b=10),
                      showlegend=False)
    fig.update_xaxes(gridcolor="#1f2430")
    fig.update_yaxes(gridcolor="#1f2430")
    return fig


def _card(label, value, sub="", tone="neu"):
    st.markdown(f"<div class='bt-card'><div class='bt-label'>{label}</div>"
                f"<div class='bt-val-{tone}'>{value}</div><div class='bt-sub'>{sub}</div></div>",
                unsafe_allow_html=True)


def _tone(x):
    return "pos" if x > 0 else ("neg" if x < 0 else "neu")


def _set_plan(ticker, trigger, limit, stop, target):
    st.session_state["dt_ticker"] = ticker
    for k, v in zip(_PLAN_KEYS, (trigger, limit, stop, target)):
        st.session_state[k] = float(round(v, 4))


def _plan_from_last_session(ticker, market, or_minutes, stop_mode, r_mult, limit_ticks):
    """Callback: son seansın açılış aralığından stop limit planı üretir."""
    try:
        df = _intraday(ticker, market)
        if df.empty:
            st.session_state["dt_msg"] = f"{ticker} için gün içi veri alınamadı."
            return
        day = df[df.index.date == df.index[-1].date()]
        rng = dt.opening_range(day, market, or_minutes)
        if rng is None:
            st.session_state["dt_msg"] = "Son seansta açılış aralığı henüz oluşmadı."
            return
        plan = dt.stop_limit_plan(rng["high"], rng["low"], market, stop_mode, r_mult, limit_ticks)
        if plan is None:
            st.session_state["dt_msg"] = "Bu aralıktan geçerli bir plan çıkmadı."
            return
        _set_plan(ticker, plan["trigger"], plan["limit"], plan["stop"], plan["target"])
        last = float(day["Close"].iloc[-1])
        after = day[day.index.time >= rng["end"]]
        seen = bool((after["High"] >= plan["trigger"]).any())
        if last > plan["limit"]:
            msg = (f"Dikkat: son fiyat ({last:.2f}) limitin ({plan['limit']:.2f}) üstünde, kırılım kaçtı. "
                   "Kovalama; emir ancak fiyat limite geri inerse dolar.")
        elif last >= plan["trigger"]:
            msg = (f"Son fiyat ({last:.2f}) tetik ile limit arasında; emir girildiği anda dolabilir. "
                   "Veri 15 dk gecikmeli, Midas'taki anlık fiyata bak.")
        else:
            msg = (f"Plan hazır. Son fiyat {last:.2f}, tetiğe mesafe %{(plan['trigger'] / last - 1) * 100:.2f}; "
                   "emir fiyat tetiğe çıkınca çalışır.")
            if seen and last <= plan["stop"]:
                msg += " Not: bugün tetik bir kez görüldü, sonra fiyat zarar durdurun altına indi (başarısız kırılım)."
            elif seen:
                msg += " Not: bugün tetik bir kez görüldü, fiyat sonra geri çekildi."
        st.session_state["dt_msg"] = msg
    except Exception as e:
        st.session_state["dt_msg"] = f"Plan çıkarılamadı: {e}"


def _open_paper(market, ticker, trigger, limit, stop, target, shares):
    """Callback: onaylanan planı deftere 'bekliyor' olarak yazar, onay kutusunu sıfırlar."""
    journal = dt.load_journal()
    dt.open_trade(journal, market, ticker, limit, stop, target, shares, trigger=trigger)
    dt.save_journal(journal)
    st.session_state["dt_confirm"] = False
    st.session_state["dt_opened"] = (f"{ticker} stop limit alış emri paper deftere yazıldı. Defter, emri gelen "
                                     "fiyatlarla takip eder; gerçek emir gönderilmez.")


def _midas_card(ticker, market, trigger, limit, stop, target, shares, cfg):
    sym = ticker.replace(".IS", "")
    cur = cfg["currency"]
    st.markdown("##### Midas emir kartı")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown(f"**1. Alış: Stop limit emri**  \n"
                        f"Hisse: **{sym}**  \n"
                        f"Stop (tetik) fiyatı: **{trigger:,.2f} {cur}**  \n"
                        f"Limit fiyatı: **{limit:,.2f} {cur}**  \n"
                        f"Adet: **{shares:,}**  \n"
                        f"Geçerlilik: Günlük")
            st.caption("Fiyat tetiğe değince en fazla limit fiyatından alım yapılır. Fiyat limitin üstüne "
                       "sıçrarsa emir dolmaz; bu, kovalamayı engeller.")
    with b:
        with st.container(border=True):
            st.markdown(f"**2. Alış gerçekleşince satış: Kâr al / zarar durdur**  \n"
                        f"Kâr al: **{target:,.2f} {cur}**  \n"
                        f"Zarar durdur: **{stop:,.2f} {cur}**  \n"
                        f"Adet: **{shares:,}**")
            st.caption("Midas'ta iki seviyeden biri gerçekleşince diğerinin iptal edildiğini emir ekranında "
                       "kontrol et.")
    st.markdown(f"**3. Saat kuralları:** Alış emri {cfg['no_entry'].strftime('%H:%M')}'e kadar dolmazsa iptal et. "
                f"Pozisyon {cfg['flat'].strftime('%H:%M')}'de hâlâ açıksa kâr al / zarar durdur emrini iptal edip "
                "**piyasa emri** ile sat.")


# ─────────────────────────────────────────────────────────────────────────────
def render_day_trade_desk(show_fig):
    st.subheader("Gün İçi İşlem Masası: Açılış Aralığı Kırılımı")
    st.caption("Veriler Yahoo'dan 5 dakikalık barlarla ve yaklaşık 15 dakika gecikmeli gelir. Bu yüzden "
               "kırılım kovalanmaz: plan, kırılımdan önce Midas'a stop limit alış ve kâr al / zarar durdur "
               "satış olarak bırakılır, emri aracı kurum gerçek zamanlı tetikler. Hiçbir emir buradan "
               "gönderilmez. Yatırım tavsiyesi değildir.")

    # ── Ayarlar ─────────────────────────────────────────────────────────────
    with st.expander("Kurallar ve risk ayarları", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        market_label = c1.radio("Piyasa", list(_MARKETS), key="dt_market_label", horizontal=True)
        market = _MARKETS[market_label]
        cfg = dt.SESSIONS[market]
        cur = cfg["currency"]
        capital = c2.number_input(f"Sermaye ({cur})", 1000.0, 1e9,
                                  100000.0 if market == "bist" else 10000.0, 1000.0, key=f"dt_cap_{market}")
        max_loss = c3.number_input(f"İşlem başı en fazla zarar ({cur})", 1.0, 1e8,
                                   capital * 0.01, 10.0, key=f"dt_maxloss_{market}",
                                   help="Önerilen: sermayenin %0.5 - %1'i")
        daily_lim = c4.number_input(f"Günlük zarar limiti ({cur})", 1.0, 1e8,
                                    capital * 0.03, 10.0, key=f"dt_daily_{market}")
        c5, c6, c7, c8 = st.columns(4)
        max_trades = c5.number_input("Günde en fazla işlem", 1, 50, 3, key="dt_maxtrades")
        min_rr = c6.number_input("En düşük getiri/risk", 0.1, 10.0, 1.0, 0.1, key="dt_minrr")
        max_pos = c7.number_input("Tek pozisyon sınırı (sermaye %)", 1.0, 100.0, 25.0, 1.0, key="dt_maxpos")
        commission = c8.number_input("Komisyon (her yön, %)", 0.0, 1.0, 0.1, 0.01, key="dt_comm",
                                     help="Alış ve satışta ayrı ayrı uygulanır.")
        c9, c10, c11, c12, c13 = st.columns(5)
        or_minutes = c9.selectbox("Açılış aralığı (dk)", [5, 15, 30, 60], index=1, key="dt_or")
        stop_mode = c10.selectbox("Zarar durdur", ["orta", "dip"], key="dt_stopmode",
                                  format_func=lambda x: "Aralığın ortası" if x == "orta" else "Aralığın dibi")
        r_mult = c11.number_input("Hedef (R katı)", 0.5, 5.0, 1.0, 0.25, key="dt_rmult")
        limit_ticks = int(c12.number_input("Limit payı (fiyat adımı)", 0, 20, 3, 1, key="dt_limticks",
                                           help="Stop limit alışta limit fiyatı, tetiğin kaç fiyat adımı üstünde "
                                                "olsun. Büyük pay daha çok dolum, daha pahalı giriş demektir."))
        check_time = c13.checkbox("Giriş saatini denetle", True, key="dt_checktime",
                                  help="Kapalıyken piyasa dışında da paper emir bırakılabilir.")
        or_end = dt._add_minutes(cfg["open"], or_minutes)
        st.caption(f"Seans {cfg['open'].strftime('%H:%M')}-{cfg['close'].strftime('%H:%M')} ({cfg['tz']}). "
                   f"Açılış aralığı {cfg['open'].strftime('%H:%M')}-{or_end.strftime('%H:%M')}; 15 dk gecikmeyle "
                   f"aralık en erken {dt._add_minutes(or_end, 15).strftime('%H:%M')}'te kesinleşir. Alış emri "
                   f"{cfg['no_entry'].strftime('%H:%M')}'e kadar geçerli, açık pozisyon "
                   f"{cfg['flat'].strftime('%H:%M')}'de kapatılır.")

    # Piyasa değişince önceki piyasanın planı ve sonuçları taşınmasın
    if st.session_state.get("dt_last_market") != market:
        st.session_state["dt_last_market"] = market
        st.session_state["dt_ticker"] = "THYAO.IS" if market == "bist" else "AAPL"
        for k in _PLAN_KEYS:
            st.session_state[k] = 0.0
        for k in ("dt_tm_res", "dt_bt_res", "dt_bt_ticker"):
            st.session_state.pop(k, None)

    rules = dt.RiskRules(capital=capital, max_loss_per_trade=max_loss, daily_loss_limit=daily_lim,
                         max_trades_per_day=int(max_trades), min_rr=min_rr, max_position_pct=max_pos,
                         entry_start=or_end, entry_end=cfg["no_entry"], check_time=check_time)

    # Defteri gelen fiyatlarla ilerlet (bekleyen -> doldu/iptal, açık -> kâr al/zarar durdur)
    journal = dt.load_journal()
    msgs = dt.update_journal(journal, _intraday, commission)
    if msgs:
        dt.save_journal(journal)
        for m in msgs:
            st.toast(m)

    t_scan, t_plan, t_tm, t_bt, t_log = st.tabs(
        ["Tarama", "Plan ve Risk Kapısı", "Zaman Makinesi", "ORB Geçmiş Testi", "İşlem Defteri"])

    # ── 1. Tarama ───────────────────────────────────────────────────────────
    with t_scan:
        if market == "bist":
            uni, src = _bist_universe()
        else:
            uni, src = dt.US_LIQUID, "Likit ABD hisseleri ve ETF'ler"
        st.caption(f"Varsayılan liste: {src}. Kendi listeni virgülle yazabilirsin.")
        raw = st.text_area("Semboller", ", ".join(uni), key=f"dt_uni_{market}", height=80)
        tickers = tuple(dict.fromkeys(dt.normalize_ticker(s, market)
                                      for s in raw.replace("\n", ",").split(",") if s.strip()))
        if st.button("Taramayı çalıştır", type="primary", key="dt_scan_btn"):
            with st.spinner(f"{len(tickers)} sembol taranıyor..."):
                st.session_state[f"dt_scan_{market}"] = _scan(tickers, market, or_minutes, stop_mode,
                                                              r_mult, limit_ticks)
        res = st.session_state.get(f"dt_scan_{market}")
        if res is not None and not res.empty:
            counts = res["Durum"].value_counts()
            st.markdown(f"Emir bırakılabilecek: **{int(counts.get('Bekleyen emir kur', 0))}** bekleyen, "
                        f"**{int(counts.get('Tetiklendi, limit içinde', 0))}** tetiklenmiş ama limit içinde. "
                        f"Kaçan: **{int(counts.get('Kaçtı (kovalama)', 0))}**.")
            num = {c: st.column_config.NumberColumn(format="%.2f") for c in
                   ["Son fiyat", "Tetik", "Limit", "Stop", "Hedef", "Tetiğe mesafe %", "Göreli hacim"] if c in res}
            st.dataframe(res, hide_index=True, width="stretch", column_config=num)
            st.caption("Veri saati, son tamamlanmış 5 dakikalık barın bitişidir; gerçek saatin yaklaşık 15 dk "
                       "gerisindedir. Göreli hacim: bugünkü açılış aralığı hacminin önceki günlere oranı "
                       "(1'in üstü = daha yoğun). Günlük kurulumlar: 20 gün kırılımı, boğa bayrağı, SMA20 "
                       "geri alımı, RSI(14)<30, aşırı satımdan dönüş.")
            ok_rows = res[res["Durum"].isin(dt.PLACEABLE) & res["Tetik"].notna()] if "Tetik" in res else res.iloc[0:0]
            if not ok_rows.empty:
                pick = st.selectbox("Plana aktarılacak sembol", ok_rows["Sembol"].tolist(), key="dt_pick")
                r = ok_rows[ok_rows["Sembol"] == pick].iloc[0]
                st.button("Bu planı 'Plan ve Risk Kapısı' sekmesine aktar", key="dt_send", on_click=_set_plan,
                          args=(dt.normalize_ticker(pick, market), r["Tetik"], r["Limit"], r["Stop"], r["Hedef"]))

    # ── 2. Plan ve risk kapısı ──────────────────────────────────────────────
    with t_plan:
        st.session_state.setdefault("dt_ticker", "THYAO.IS" if market == "bist" else "AAPL")
        for k in _PLAN_KEYS:
            st.session_state.setdefault(k, 0.0)
        p1, p2 = st.columns([2, 3])
        ticker = dt.normalize_ticker(p1.text_input("Sembol", key="dt_ticker"), market)
        p2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        p2.button("Son seansın açılış aralığından plan çıkar", key="dt_autoplan",
                  on_click=_plan_from_last_session,
                  args=(ticker, market, or_minutes, stop_mode, r_mult, limit_ticks))
        if st.session_state.get("dt_msg"):
            st.info(st.session_state.pop("dt_msg"))
        e1, e2, e3, e4 = st.columns(4)
        trigger = e1.number_input(f"Stop (tetik) fiyatı ({cur})", 0.0, 1e7, step=0.05, format="%.2f", key="dt_trigger")
        limit = e2.number_input(f"Limit fiyatı ({cur})", 0.0, 1e7, step=0.05, format="%.2f", key="dt_limit")
        stop = e3.number_input(f"Zarar durdur ({cur})", 0.0, 1e7, step=0.05, format="%.2f", key="dt_stop")
        target = e4.number_input(f"Kâr al ({cur})", 0.0, 1e7, step=0.05, format="%.2f", key="dt_target")

        todays = [t for t in dt.today_trades(journal, market) if t["status"] != "iptal"]
        realized = sum(t["pnl"] for t in todays if t["status"] == "kapalı")
        live_cost = sum(t["cost"] for t in todays if t["status"] in ("açık", "bekliyor"))
        cash = capital + realized - live_cost

        if trigger > 0 and limit >= trigger and stop > 0 and target > 0:
            if market == "bist":
                bad = [n for n, v in (("tetik", trigger), ("limit", limit), ("zarar durdur", stop), ("kâr al", target))
                       if abs(dt.round_tick(v, market) - v) > 1e-6]
                if bad:
                    st.warning("Fiyat adımına uymayan seviye var (" + ", ".join(bad) + "). Midas bu fiyatları kabul "
                               f"etmeyebilir; örnek: {trigger:.2f} için adım {dt.tick_size(trigger, market):.2f}.")
            # Risk ve adet en kötü dolum (limit fiyatı) üzerinden
            size = dt.position_size(max_loss, limit, stop, cash, max_pos, capital)
            shares = size["shares"]
            risk_ps = limit - stop
            rr = (target - limit) / risk_ps if risk_ps > 0 else 0.0
            comm_r = commission / 100 * (limit + target) / risk_ps if risk_ps > 0 else 0.0
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                _card("Adet", f"{shares:,}", f"Sınırlayan: {size.get('limited_by', '-')}")
            with k2:
                _card("En fazla tutar", f"{size.get('cost', 0):,.2f} {cur}", f"Nakit {cash:,.2f} {cur}")
            with k3:
                _card("En fazla zarar", f"{size.get('max_loss', 0):,.2f} {cur}",
                      f"Limitten dolup stop olursa; hisse başı {risk_ps:,.2f}", "neg")
            with k4:
                _card("Getiri / risk", f"{rr:.2f}", f"Limitten dolum varsayımıyla; komisyon payı {comm_r:.2f}R",
                      "pos" if rr >= min_rr else "neg")
            if comm_r > 0.25:
                st.warning(f"Aralık dar: alış-satış komisyonu riskin {comm_r:.2f} katı. Hedefe ulaşsan bile "
                           "kazancın belirgin kısmı komisyona gider.")

            ok, checks = dt.check_order({"entry": limit, "stop": stop, "target": target, "shares": shares},
                                        rules, todays, market)
            st.markdown("##### Risk kapısı")
            st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
            if ok:
                bt_trades, _ = dt.orb_backtest(_intraday(ticker, market), market, or_minutes, stop_mode, r_mult,
                                               commission, limit_ticks=limit_ticks)
                real_ok, real_checks = dt.real_money_gate(bt_trades, journal, market)
                st.markdown("##### Gerçek para kapısı")
                st.dataframe(pd.DataFrame(real_checks), hide_index=True, width="stretch")
                if real_ok:
                    st.warning("Ölçütler geçildi. Bu, kazanç garantisi değildir; çok sayıda hisse denendiyse "
                               "şansla geçmiş olabilir. Küçük tutarla başlayın.")
                    _midas_card(ticker, market, trigger, limit, stop, target, shares, cfg)
                else:
                    st.error("Bu plan gerçek parayla girilmemeli; Midas emir kartı bu yüzden gösterilmiyor. "
                             "Planı paper deftere yazıp sonucunu izleyebilirsiniz.")
                confirm = st.checkbox(f"{ticker.replace('.IS', '')} için {shares} adet stop limit alış "
                                      f"(tetik {trigger:.2f}, limit {limit:.2f}), zarar durdur {stop:.2f}, "
                                      f"kâr al {target:.2f} planını okudum ve onaylıyorum.", key="dt_confirm")
                st.button("Paper emri deftere yaz", type="primary", disabled=not confirm, key="dt_open",
                          on_click=_open_paper, args=(market, ticker, trigger, limit, stop, target, shares))
            else:
                failed = [c["Kural"] for c in checks if c["Sonuç"] == "Kaldı"]
                st.error("Emir engellendi, Midas'a girme. Kalan kurallar: " + ", ".join(failed))
        else:
            st.caption("Stop (tetik), limit (tetiğe eşit ya da üstünde), zarar durdur ve kâr al seviyelerini gir "
                       "ya da taramadan / son seanstan plan çıkar.")
        if st.session_state.get("dt_opened"):
            st.success(st.session_state.pop("dt_opened"))

    # ── 3. Zaman Makinesi ───────────────────────────────────────────────────
    with t_tm:
        st.caption("Hissenin son 60 günlük 5 dakikalık barlarından, her saat dilimi için ayrı örnekleme "
                   "yaparak binlerce sanal seans üretir. Pozisyon seçilen saatte limit fiyatından (en kötü dolum) "
                   "açılır; zarar durdur, kâr al veya seans sonu ile kapanır. Aynı barda ikisi birden görülürse "
                   "zarar durdur sayılır. Simülasyondur, tahmin değildir.")
        entry_t, stop_t, target_t = (st.session_state.get(k, 0.0) for k in ("dt_limit", "dt_stop", "dt_target"))
        tk_t = dt.normalize_ticker(st.session_state.get("dt_ticker", ""), market)
        now_m = pd.Timestamp.now(tz=cfg["tz"])
        nxt = (now_m + timedelta(minutes=dt.BAR_MINUTES - now_m.minute % dt.BAR_MINUTES)).time().replace(
            second=0, microsecond=0)
        slots = []
        t = or_end
        while t < cfg["flat"]:
            slots.append(t)
            t = dt._add_minutes(t, dt.BAR_MINUTES)
        default_start = nxt if nxt in slots else slots[0]
        z1, z2 = st.columns(2)
        start = z1.select_slider("Dolum saati", slots, value=default_start,
                                 format_func=lambda x: x.strftime("%H:%M"), key="dt_tm_start")
        n_sims = z2.select_slider("Simülasyon sayısı", [1000, 5000, 10000, 20000], value=10000, key="dt_tm_n")
        st.markdown(f"Plan: **{tk_t}**, dolum (limit) {entry_t:.2f}, zarar durdur {stop_t:.2f}, "
                    f"kâr al {target_t:.2f} (Plan sekmesinden değiştirilir).")
        if st.button("Simülasyonu çalıştır", type="primary", key="dt_tm_btn"):
            if not (entry_t > stop_t > 0 and target_t > entry_t):
                st.error("Geçerli bir plan yok: zarar durdur < limit < kâr al olmalı.")
            else:
                with st.spinner("Sanal seanslar üretiliyor..."):
                    df = _intraday(tk_t, market)
                    res = dt.time_machine(df, market, entry_t, stop_t, target_t, start, n_sims, commission)
                if res is None:
                    st.error("Simülasyon için yeterli gün içi veri yok.")
                else:
                    st.session_state["dt_tm_res"] = (tk_t, entry_t, stop_t, target_t, start, res)
        saved = st.session_state.get("dt_tm_res")
        if saved:
            tk_s, en, sp, tg, st_t, res = saved
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                _card("Kâr al gerçekleşme", f"%{res['p_target']:.1f}",
                      f"{res['n_sims']:,} seans, {res['n_days']} günlük örnek", "pos")
            with m2:
                _card("Zarar durdur", f"%{res['p_stop']:.1f}", "Önce stop görülen seanslar", "neg")
            with m3:
                _card("Seans sonuna kalma", f"%{res['p_flat']:.1f}", f"Bunların kârlı olanı %{res['flat_win']:.1f}")
            with m4:
                _card("Beklenen sonuç", f"{res['exp_r']:+.2f}R",
                      f"%5-%95 aralığı {res['p5_r']:+.2f}R / {res['p95_r']:+.2f}R", _tone(res["exp_r"]))
            if res["exp_r"] < 0:
                st.warning("Geçmiş davranışa göre bu planın beklenen değeri negatif (komisyon dahil).")
            else:
                st.success("Geçmiş davranışa göre bu planın beklenen değeri pozitif (komisyon dahil).")
            g1, g2 = st.columns(2)
            with g1:
                fig = go.Figure()
                x = [dt._add_minutes(st_t, dt.BAR_MINUTES * (i + 1)).strftime("%H:%M") for i in range(len(res["slots"]))]
                for path, oc in zip(res["sample_paths"], res["outcomes"]):
                    col = _DOWN if oc == 0 else (_UP if oc == 1 else _MUTED)
                    fig.add_trace(go.Scatter(x=x, y=path, mode="lines", line=dict(color=col, width=1), opacity=0.35,
                                             hoverinfo="skip"))
                fig.add_hline(y=tg, line=dict(color=_UP, dash="dash"))
                fig.add_hline(y=sp, line=dict(color=_DOWN, dash="dash"))
                fig.add_hline(y=en, line=dict(color=_ACCENT, dash="dot"))
                show_fig(_layout(fig, f"{tk_s}: örnek sanal seanslar (yeşil kâr al, kırmızı zarar durdur)"))
            with g2:
                fig = go.Figure(go.Histogram(x=res["r_values"], nbinsx=40, marker_color=_ACCENT))
                fig.add_vline(x=0, line=dict(color=_MUTED, dash="dot"))
                fig.update_xaxes(title="Sonuç (R)")
                show_fig(_layout(fig, "Sonuç dağılımı"))

    # ── 4. ORB geçmiş testi ─────────────────────────────────────────────────
    with t_bt:
        st.caption("Aynı kuralları (aralık, zarar durdur, kâr al, limit payı, son giriş ve kapanış saati, "
                   "komisyon) son 60 seansın her birine uygular. Yahoo 5 dakikalık veriyi en fazla 60 gün verir.")
        b1, b2, b3 = st.columns([2, 2, 1])
        bt_raw = b1.text_input("Sembol", st.session_state.get("dt_ticker", ""), key="dt_bt_ticker")
        entry_mode = b2.radio("Giriş türü", ["dokunus", "kapanis"], horizontal=True, key="dt_bt_mode",
                              format_func=lambda x: "Stop limit (Midas)" if x == "dokunus" else "Bar kapanışı")
        b3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if b3.button("Testi çalıştır", type="primary", key="dt_bt_btn"):
            tk_b = dt.normalize_ticker(bt_raw, market)
            with st.spinner("Geçmiş seanslar işleniyor..."):
                df = _intraday(tk_b, market)
                trades, summ = dt.orb_backtest(df, market, or_minutes, stop_mode, r_mult, commission,
                                               entry_mode=entry_mode, limit_ticks=limit_ticks)
            st.session_state["dt_bt_res"] = (tk_b, entry_mode, trades, summ)
        saved = st.session_state.get("dt_bt_res")
        if saved:
            tk_b, mode_b, trades, summ = saved
            mode_txt = "stop limit (Midas)" if mode_b == "dokunus" else "bar kapanışı"
            if summ["days"] == 0:
                st.warning(f"{tk_b}: Yahoo'dan 5 dakikalık veri alınamadı. Sembolü kontrol edip biraz sonra tekrar deneyin.")
            elif summ["trades"] == 0:
                st.warning(f"{tk_b}: {summ['days']} seansta hiç işlem çıkmadı ({mode_txt}).")
            else:
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    extra = f", {summ['missed']} kez fiyat limiti aştı" if summ.get("missed") else ""
                    _card("İşlem", f"{summ['trades']}", f"{summ['days']} seansın{extra}", "neu")
                with m2:
                    _card("Kazanma oranı", f"%{summ['win_rate']:.1f}",
                          f"Ort. kazanç {summ['avg_win_r']:+.2f}R, ort. kayıp {summ['avg_loss_r']:+.2f}R")
                with m3:
                    _card("İşlem başı ortalama", f"{summ['avg_r']:+.2f}R", "Komisyon dahil", _tone(summ["avg_r"]))
                with m4:
                    _card("Toplam", f"{summ['total_r']:+.1f}R", f"En büyük düşüş {summ['max_dd_r']:.1f}R",
                          _tone(summ["total_r"]))
                ec = summ["exit_counts"]
                st.caption(f"Giriş türü: {mode_txt}. Çıkışlar: " + ", ".join(f"{k} {v}" for k, v in ec.items()) +
                           f". 1R = işlem başı en fazla zarar ({max_loss:,.0f} {cur}); toplam "
                           f"{summ['total_r'] * max_loss:+,.0f} {cur} demektir.")
                if summ["avg_r"] <= 0:
                    st.error("Bu ayarlarla kurallar son 60 seansta komisyon dahil para kaybettirdi. "
                             "Gerçek parayla denemeden önce bu sonucu ciddiye alın.")
                elif summ["trades"] < 30:
                    st.warning(f"Yalnızca {summ['trades']} işlem var; bu kadar küçük bir örnekte sonuç "
                               "büyük ölçüde şans olabilir.")
                eq = trades["R"].cumsum()
                fig = go.Figure(go.Scatter(x=pd.to_datetime(trades["Tarih"]), y=eq, mode="lines+markers",
                                           line=dict(color=_UP if eq.iloc[-1] >= 0 else _DOWN)))
                fig.add_hline(y=0, line=dict(color=_MUTED, dash="dot"))
                show_fig(_layout(fig, f"{tk_b}: birikimli sonuç (R)", 280))
                num = {c: st.column_config.NumberColumn(format="%.2f") for c in
                       ["Giriş", "Stop", "Hedef", "Çıkış", "R", "Hisse başı K/Z"]}
                st.dataframe(trades.iloc[::-1], hide_index=True, width="stretch", column_config=num)

    # ── 5. İşlem defteri ────────────────────────────────────────────────────
    with t_log:
        st.caption("Defter, bekleyen emirleri ve açık pozisyonları gelen (gecikmeli) fiyatlarla kendisi ilerletir: "
                   "tetik + limit içinde dolum, kâr al, zarar durdur, son giriş saatinde iptal, kapanış saatinde "
                   "satış. Midas'taki gerçek sonucu farklıysa elle kapatabilirsin.")
        todays = dt.today_trades(journal, market)
        counted = [t for t in todays if t["status"] != "iptal"]
        realized = sum(t["pnl"] for t in counted if t["status"] == "kapalı")
        live = [t for t in todays if t["status"] in ("bekliyor", "açık")]
        l1, l2, l3 = st.columns(3)
        with l1:
            _card("Bugünkü gerçekleşen K/Z", f"{realized:+,.2f} {cur}", f"{len(counted)} işlem", _tone(realized))
        with l2:
            used = -min(realized, 0) + sum(t["risk"] for t in live)
            _card("Günlük limitten kullanılan", f"{used:,.2f} {cur}", f"Sınır {daily_lim:,.2f} {cur}",
                  "neg" if used >= daily_lim else "neu")
        with l3:
            n_wait = sum(t["status"] == "bekliyor" for t in live)
            _card("Bekleyen / açık", f"{n_wait} / {len(live) - n_wait}",
                  f"{cfg['flat'].strftime('%H:%M')}'de açık kalmamalı")

        for t in live:
            sym = t["ticker"].replace(".IS", "")
            with st.container(border=True):
                a, b, c, d = st.columns([3, 2, 2, 2])
                last = None
                try:
                    df = _intraday(t["ticker"], market)
                    last = float(df["Close"].iloc[-1]) if not df.empty else None
                except Exception:
                    pass
                if t["status"] == "bekliyor":
                    a.markdown(f"**{sym}**: stop limit alış bekliyor ({t['opened']})  \n"
                               f"Tetik {t['trigger']:.2f}, limit {t['limit']:.2f}, {t['shares']} adet  \n"
                               f"Dolunca Midas'ta kâr al {t['target']:.2f} / zarar durdur {t['stop']:.2f} gir.")
                    if last is not None:
                        b.metric("Son fiyat", f"{last:.2f}", f"{(t['trigger'] / last - 1) * 100:+.2f}% tetiğe",
                                 delta_color="off")
                    if d.button("İptal et", key=f"dt_cancel_{t['id']}"):
                        dt.cancel_trade(journal, t["id"])
                        dt.save_journal(journal)
                        st.rerun()
                else:
                    a.markdown(f"**{sym}**: {t['shares']} adet, {t['entry']:.2f} fiyatından doldu ({t['filled']})  \n"
                               f"Kâr al {t['target']:.2f}, zarar durdur {t['stop']:.2f}")
                    if last is not None:
                        unr = (last - t["entry"]) * t["shares"]
                        b.metric("Son fiyat", f"{last:.2f}", f"{unr:+,.2f} {cur}")
                    px = c.number_input("Çıkış fiyatı", 0.0, 1e7, float(last or t["entry"]), 0.05,
                                        format="%.2f", key=f"dt_px_{t['id']}")
                    if d.button("Elle kapat", key=f"dt_close_{t['id']}"):
                        dt.close_trade(journal, t["id"], px, "Elle", commission)
                        dt.save_journal(journal)
                        st.rerun()

        mine = [t for t in journal if t.get("market") == market]
        if mine:
            hist = pd.DataFrame(mine)
            for col in ("trigger", "limit", "filled", "closed"):
                if col not in hist:
                    hist[col] = None
            hist = hist[["date", "opened", "ticker", "shares", "trigger", "limit", "entry", "stop", "target",
                         "status", "filled", "exit", "closed", "reason", "pnl"]]
            hist.columns = ["Tarih", "Saat", "Sembol", "Adet", "Tetik", "Limit", "Dolum", "Zarar durdur",
                            "Kâr al", "Durum", "Dolum saati", "Çıkış", "Çıkış saati", "Neden", "K/Z"]
            closed = hist[hist["Durum"] == "kapalı"]
            if len(closed):
                wins = (closed["K/Z"] > 0).mean() * 100
                st.caption(f"Tüm zamanlar: {len(closed)} kapalı işlem, kazanma oranı %{wins:.0f}, "
                           f"toplam {closed['K/Z'].sum():+,.2f} {cur}.")
            num = {c: st.column_config.NumberColumn(format="%.2f") for c in
                   ["Tetik", "Limit", "Dolum", "Zarar durdur", "Kâr al", "Çıkış", "K/Z"]}
            st.dataframe(hist.iloc[::-1], hide_index=True, width="stretch", column_config=num)
            with st.popover("Defteri temizle"):
                st.caption(f"{market_label} için bütün kayıtlar silinir.")
                if st.button("Evet, sil", key="dt_clear"):
                    dt.save_journal([t for t in journal if t.get("market") != market])
                    st.rerun()
        else:
            st.caption("Henüz paper emir yok. 'Plan ve Risk Kapısı' sekmesinden bırakabilirsin.")
