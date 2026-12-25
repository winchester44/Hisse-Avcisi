import numpy as np, pandas as pd

dates = pd.date_range('2025-01-01', periods=250, freq='B')
np.random.seed(42)
close_prices = 100 + np.cumsum(np.random.randn(250) * 1.2)
close_prices = np.maximum(close_prices, 10)

mock_df = pd.DataFrame({
    'Open': close_prices - 0.3,
    'High': close_prices + np.random.uniform(0.5, 2.0, 250),
    'Low': close_prices - np.random.uniform(0.5, 2.0, 250),
    'Close': close_prices,
    'Volume': np.random.randint(50000, 1000000, 250).astype(float),
}, index=dates)

from stock_analyzer import calculate_technical_indicators
mock_df = calculate_technical_indicators(mock_df)
print('[OK] calculate_technical_indicators basarili, sutun sayisi:', len(mock_df.columns))

info_strong = {'trailingPE': 11, 'priceToBook': 1.5, 'returnOnEquity': 0.25, 'profitMargins': 0.18, 'debtToEquity': 50, 'currentRatio': 2.0, 'freeCashflow': 1e9, 'pegRatio': 0.7, 'revenueGrowth': 0.30, 'dividendYield': 0.04, 'returnOnAssets': 0.12, 'quickRatio': 1.5, 'forwardPE': 10}
info_weak = {'trailingPE': 45, 'priceToBook': 8, 'returnOnEquity': -0.05, 'profitMargins': -0.02, 'debtToEquity': 350, 'currentRatio': 0.7, 'freeCashflow': -5e8, 'pegRatio': 5.0, 'revenueGrowth': -0.15, 'dividendYield': 0.0, 'returnOnAssets': -0.03, 'quickRatio': 0.5}
info_mid = {'trailingPE': 18, 'priceToBook': 3, 'returnOnEquity': 0.08, 'profitMargins': 0.07, 'debtToEquity': 120, 'currentRatio': 1.1, 'freeCashflow': 1e7, 'pegRatio': 1.5, 'revenueGrowth': 0.05, 'dividendYield': 0.01, 'returnOnAssets': 0.04, 'quickRatio': 0.9}

print()
print('=== TEST 1: EFSANEVI YATIRIMCILAR ===')
from advanced_finai_engine import LegendaryInvestorsEngine
scenarios = [('Guclu', info_strong, {'rsi':55,'trend':'Yukselis Trendi'}), ('Zayif', info_weak, {'rsi':78,'trend':'Dusus Trendi'}), ('Orta', info_mid, {'rsi':50,'trend':'Yatay'})]
for label, info, tech in scenarios:
    r = LegendaryInvestorsEngine.analyze_stock('X', info, tech)
    c = r['consensus']
    signals = [v['signal'] for v in r['investors'].values()]
    print("  %s: %s Bull:%d Bear:%d Guven:%%%d -> %s" % (label, c['signal'], c['bull_votes'], c['bear_votes'], c['average_confidence'], signals))

print()
print('=== TEST 2: BOGA vs AYI MUNAZARA ===')
from advanced_finai_engine import BullBearDebateEngine
d = BullBearDebateEngine.generate_debate('X', mock_df, info_strong)
print("  Boga arg: %d | Ayi arg: %d" % (len(d['bull_side']['arguments']), len(d['bear_side']['arguments'])))
print("  Boga guc: %%%d | Ayi guc: %%%d" % (d['bull_side']['power_score'], d['bear_side']['power_score']))
print("  Hakem:", d['referee_verdict']['decision'][:80])

print()
print('=== TEST 3: FINROBOT DUPONT ===')
from advanced_finai_engine import FinRobotCorporateEngine
for label, info in [('Guclu', info_strong), ('Zayif', info_weak), ('Orta', info_mid)]:
    f = FinRobotCorporateEngine.calculate_dupont_and_health(info)
    dp = f['dupont']
    fh = f['financial_health']
    print("  %s: ROE=%%%s Marj=%%%s Devir=%s Kaldrac=%s | Saglik: %d/100 %s" % (label, dp['roe'], dp['net_profit_margin_pct'], dp['asset_turnover'], dp['financial_leverage'], fh['score'], fh['status']))

print()
print('=== TEST 4: FREQTRADE STOP & DCA ===')
from advanced_finai_engine import FreqtradeRiskEngine
for price, atr in [(150.0, 3.5), (25.0, 0.8), (1200.0, 45.0)]:
    fr = FreqtradeRiskEngine.calculate_smart_stops(price, atr)
    print("  Fiyat %s: Stop=%s (-%s%%), Trail=%s, ROI=%d DCA=%d" % (price, fr['hard_stop']['price'], fr['hard_stop']['pct_distance'], fr['trailing_stop']['activation_price'], len(fr['minimal_roi']), len(fr['dca_plan'])))
empty = FreqtradeRiskEngine.calculate_smart_stops(0, 0)
print("  Sifir fiyat: bos dict =", empty == {})

print()
print('=== TEST 5: BERKSHIRE MOAT ===')
from advanced_finai_engine import BerkshireMoatEngine
for label, info in [('Guclu', info_strong), ('Zayif', info_weak), ('Orta', info_mid), ('Bos', {})]:
    m = BerkshireMoatEngine.evaluate_checklist(info)
    print("  %s: %%%d (%d/%d) -> %s" % (label, m['score'], m['passed_rules'], m['total_rules'], m['rating']))

print()
print('=== TEST 6: FINRL PIYASA REJIMI ===')
from advanced_finai_engine import FinRLPortfolioEngine
reg = FinRLPortfolioEngine.detect_market_regime(mock_df)
print("  Rejim:", reg['regime'])
print("  Volatilite: %%%s" % reg['volatility_pct'])
print("  Tahsis:", reg['recommended_allocation'])
short_df = mock_df.head(10)
reg_s = FinRLPortfolioEngine.detect_market_regime(short_df)
print("  Kisa veri (10 bar):", reg_s)

print()
print('=== TEST 7: ai_integrations KOPRU FONKSIYONLARI ===')
from ai_integrations import run_legendary_investors_analysis, run_bull_bear_debate_analysis, run_finrobot_corporate_analysis, run_freqtrade_smart_stops, run_berkshire_moat_analysis, run_finrl_regime_detection
r1 = run_legendary_investors_analysis('TEST', info_strong, {'rsi':50,'trend':'Yatay'})
print("  run_legendary_investors_analysis OK:", 'error' not in r1)
r2 = run_bull_bear_debate_analysis('TEST', mock_df, info_strong)
print("  run_bull_bear_debate_analysis OK:", 'error' not in r2)
r3 = run_finrobot_corporate_analysis(info_strong)
print("  run_finrobot_corporate_analysis OK:", 'error' not in r3)
r4 = run_freqtrade_smart_stops(150.0, 3.5)
print("  run_freqtrade_smart_stops OK:", 'error' not in r4)
r5 = run_berkshire_moat_analysis(info_strong)
print("  run_berkshire_moat_analysis OK:", 'error' not in r5)
r6 = run_finrl_regime_detection(mock_df)
print("  run_finrl_regime_detection OK:", 'error' not in r6)

print()

print()
print('=== TEST 8: GUN ICI MOTOR KALDIRAC MUHASEBESI ===')
from intraday_strategy_engine import IntradayMomentumEngine
def _run_bars(prices, commission=0.0, upper=95.0, lower=80.0):
    """Sabit 4x kaldiracla; gostergeler elle verilir."""
    idx = pd.date_range('2026-12-01 10:00', periods=len(prices), freq='30min')
    bars = pd.DataFrame({'Close': np.array(prices, dtype=float), 'upper_band': upper, 'lower_band': lower,
                         'VWAP': 90.0, 'sigma': 0.01, 'daily_vol': 0.005}, index=idx)
    eng = IntradayMomentumEngine()
    eng.calculate_indicators = lambda d: d
    return eng.run_backtest(bars, 10000.0, commission)[0]
_flat  = _run_bars([90, 100, 100, 100])['final_balance']
_up    = _run_bars([90, 100, 105, 110])['final_balance']
_short = _run_bars([90, 70, 68, 63])['final_balance']
_wiped = _run_bars([90, 100, 70, 100, 110])['final_balance']
assert abs(_flat - 10000) < 1e-6, _flat    # fiyat degismedi: bakiye de degismez
assert abs(_up - 14000) < 1e-6, _up        # +%10 x 4
assert abs(_short - 14000) < 1e-6, _short  # -%10 dususte short x 4
assert _wiped == 0.0, _wiped               # -%30 x 4: sermaye biter, islem durur
assert _run_bars([90, 100, 100, 100], commission=0.001)['final_balance'] < 10000
print("  Degismeyen fiyat: %.0f | +%%10 long: %.0f | -%%10 short: %.0f | -%%30 long: %.0f" % (_flat, _up, _short, _wiped))

print()

print()
print('=== TEST 9: BACKTEST CANLI SINYALLE AYNI MI, ZAMANDA GERI GIDIYOR MU? ===')
from backtest_engine import BacktestEngine
from quant_ai_engine import run_quant_ai_analysis
from stock_analyzer import calculate_technical_indicators
_rng = np.random.default_rng(3)
_idx = pd.bdate_range('2023-01-02', periods=900)
_c = 100 * np.exp(np.cumsum(_rng.normal(0.0004, 0.02, 900)))
_o = np.r_[100, _c[:-1]] * np.exp(_rng.normal(0, 0.004, 900))
_w = np.abs(_rng.normal(0, 0.008, (2, 900)))
_px = pd.DataFrame({'Open': _o, 'High': np.maximum(_o, _c) * (1 + _w[0]), 'Low': np.minimum(_o, _c) * (1 - _w[1]),
                    'Close': _c, 'Volume': _rng.lognormal(16, 0.3, 900)}, index=_idx)
_res = BacktestEngine(calculate_technical_indicators(_px.copy()), start=_idx[500]).run()
_sig, _log = _res['signals_df'], _res['trade_log']
assert _sig.index[0] == _idx[500] and len(_sig) == 400
for _k in range(500, 900, 20):  # o gun canli ekrana bakan kullanici: yalnizca son 2 yil, gelecek yok
    _live = run_quant_ai_analysis(calculate_technical_indicators(_px.iloc[max(0, _k - 504):_k + 1].copy()))
    assert _live['consensus_signal'] == _sig['Sinyal'].iloc[_k - 500], _idx[_k]
    _plan = _live['risk_management']
    assert abs(_plan['suggested_stop_loss'] - _sig['Stop-Loss'].iloc[_k - 500]) < 1e-3
    assert abs(_plan['suggested_take_profit'] - _sig['Take-Profit'].iloc[_k - 500]) < 1e-3
_al, _sat = _sig[_sig['Sinyal'] == 'BUY'], _sig[_sig['Sinyal'] == 'SELL']
assert ((_al['Stop-Loss'] < _al['Kapanış']) & (_al['Take-Profit'] > _al['Kapanış'])).all()      # AL: stop < fiyat < hedef
assert ((_sat['Stop-Loss'] > _sat['Kapanış']) & (_sat['Take-Profit'] < _sat['Kapanış'])).all()  # SAT: tersi
_buys = [t for t in _log if t['tip'] == 'ALIŞ']
assert len(_buys) >= 5, len(_buys)
assert all(t['sl'] < t['ham_fiyat'] < t['tp'] for t in _buys)  # acilis hedefi asmis ya da stopun altindaysa alinmaz
for _a, _b in zip(_log, _log[1:]):  # cikis yapilan gun yeniden alim olmamali
    assert not (_b['tip'] == 'ALIŞ' and _a['tarih'] == _b['tarih']), (_a, _b)
_cash = 10000.0
for _t in _log:  # bakiye, islem defterinden bagimsiz hesaplanir
    if _t['tip'] == 'ALIŞ':
        _qty, _cash = _cash * 0.999 / _t['fiyat'], 0.0
    else:
        _cash = _qty * _t['fiyat'] * 0.999
assert abs(_cash - _res['final_capital']) < 1.0, (_cash, _res['final_capital'])
print(f"  20 gunde canli sinyalle ayni | {len(_buys)} alis | bakiye defterle tutuyor ({_res['final_capital']:.0f})")

print()
print('=== TEST 10: BOZUK FIYAT KORUMASI ===')
from price_guard import clean_prices
assert clean_prices(_px).equals(_px) and clean_prices(_px).attrs['bozuk_mum'] == 0  # saglam veri degismez
_bad = _px.copy()
_bad.iloc[100, _bad.columns.get_loc('Close')] = -2518.0   # eksi fiyat
_bad.iloc[200, :4] *= 10                                   # tek mumluk sicrama
_bad.iloc[300, _bad.columns.get_loc('Low')] = 0.5          # asiri fitil
_ok = clean_prices(_bad)
assert _ok.attrs['bozuk_mum'] == 3 and len(_ok) == 898
assert (_ok[['Open', 'High', 'Low', 'Close']] > 0).all().all() and _ok['Low'].min() > 1
_crash = _px.copy()
_crash.iloc[400:, :4] *= 0.2                               # geri donmeyen cokus gercektir
assert clean_prices(_crash).equals(_crash)
print('  3 bozuk mum duzeltildi, gercek hareketlere dokunulmadi')

print()

print()
print('=== TEST 11: FAIZ KARSILASTIRMASI ===')
import stratejiler as sj
_y = pd.bdate_range('2025-12-15', '2026-01-20')              # bu aralikta politika faizi hep %38
_f = sj.tl_faiz(_y)
_gun = (_y[-1] - _y[0]).days + 1
assert abs(np.prod(1 + _f) - (1 + 0.38 * 0.8) ** (_gun / 365)) < 1e-9
assert abs(np.prod(1 + sj.tl_faiz(_y[::3][:-1])) / np.prod(1 + sj.tl_faiz(pd.date_range(_y[0], _y[::3][-2]))) - 1) < 1e-9
_idle, _eqr = _res['idle_days'], _res['equity_curve'].pct_change().iloc[1:]
_islem = _idle.index.isin(pd.to_datetime([t['tarih'] for t in _log]))   # ayni gun alinip satilan gunler haric
assert (_eqr[_idle.values & ~_islem] == 0).all() and 0 < _idle.mean() < 1   # nakitte gecen gunde bakiye degismez
_held = 0
for _a, _b in zip(_log, _log[1:]):                                # hissede gecen gun sayisi defterle tutmali
    if _a['tip'] == 'ALIŞ' and _b['tarih'] != _a['tarih']:
        _held += _sig.index.get_loc(_b['tarih']) - _sig.index.get_loc(_a['tarih']) + 1
assert _held == (~_idle).sum(), (_held, (~_idle).sum())
print(f"  faiz takvim gunune gore isliyor | nakitte gecen gun %{_idle.mean() * 100:.0f}, islem defteriyle ayni")

print()
print('=== TEST 12: STRATEJI VE MOMENTUM TEST ARACLARI ===')
import momentum_testi as mt
from price_guard import fix_jumps
_kopya = _px.copy(); _kopya.iloc[:300, :4] *= 4                    # duzeltilmemis %300 bedelsiz
_dz = fix_jumps(_kopya)
assert _dz.attrs['sicrama'] == 1 and (_dz['Close'] / _px['Close'] - 1).abs().max() < 0.05
assert fix_jumps(_px).equals(_px)
for _ad, _p in sj.tek_hisse_stratejileri(_px).items():             # gelecek silinince karar degismemeli
    for _k in (400, 555, 700, 850):
        assert sj.tek_hisse_stratejileri(_px.iloc[:_k + 1])[_ad][_k - 1] == _p[_k - 1], _ad
mt.yaz, mt.DENEME = (lambda s='': None), 300


def _pazar(guc, tohum):
    r = np.random.default_rng(tohum)
    ix = pd.bdate_range('2012-01-02', '2024-12-31'); T, n = len(ix), 60
    egilim = np.repeat(r.normal(0, guc, (T // 250 + 2, n)), 250, axis=0)[:T] if guc else 0
    c = 10 * np.exp(np.cumsum(r.normal(0.0005, 0.012, T)[:, None] + egilim + r.normal(0, 0.02, (T, n)), axis=0))
    out = {}
    for j in range(n):
        o = np.r_[10, c[:-1, j]]
        out[f'H{j}'] = pd.DataFrame({'Open': o, 'High': np.maximum(o, c[:, j]) * 1.005, 'Low': np.minimum(o, c[:, j]) * 0.995,
                                     'Close': c[:, j], 'Volume': 1e6}, index=ix)
    return out


assert not mt.calistir(_pazar(0, 4)), 'momentum olmayan piyasa gecmemeliydi'
assert mt.calistir(_pazar(0.0015, 4)), 'icine momentum gomulen piyasa gecmeliydi'
print('  bolunme duzeltmesi dogru | momentumsuz piyasa KALDI, momentumlu piyasa GECTI')

print()

print()
print('=== TEST 13: ABD KURAL TESTI ===')
import abd_testi as abd
_ff = lambda idx: np.full(len(idx), 0.0001)
_w = abd.endeks_kurallari(_px)
for _ad, _p in _w.items():
    _tam, _hiz = abd.oynat(_px.Open, _px.Close, _p, _ff(_px.index)), abd._hizli(_px, _p, _ff(_px.index))
    assert abs(np.prod(1 + _tam) / np.prod(1 + _hiz) - 1) < 0.05, _ad
    for _k in (400, 555, 700, 850):                                # gelecek silinince karar degismemeli
        assert abs(abd.endeks_kurallari(_px.iloc[:_k + 1])[_ad][_k - 1] - _p[_k - 1]) < 1e-9, _ad
_hep = abd.oynat(_px.Open, _px.Close, np.ones(len(_px)), _ff(_px.index), masraf=0)
assert abs(np.prod(1 + _hep) - (1 + 0.0001) * _px.Close.iloc[-1] / _px.Open.iloc[1]) < 1e-9
print(f"  {len(_w)} kuralin iki ayri hesabi tutuyor, gelecege bakan yok")

print()
print('=========================================')
print('TUM 13 TEST GRUBU BASARIYLA TAMAMLANDI!')
print('=========================================')