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
print('=========================================')
print('TUM 7 TEST GRUBU BASARIYLA TAMAMLANDI!')
print('=========================================')