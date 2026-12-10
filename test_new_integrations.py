import sys
import os
import pandas as pd
import numpy as np

print("=== 1. MODÜL VE SYNTAX TESTLERİ ===")
try:
    import advanced_finai_engine
    print("[OK] advanced_finai_engine başarıyla yüklendi.")
except Exception as e:
    print(f"[HATA] advanced_finai_engine yüklenemedi: {e}")
    sys.exit(1)

# Mock Data
mock_info = {
    'trailingPE': 12.5,
    'priceToBook': 1.8,
    'returnOnEquity': 0.22, # %22
    'profitMargins': 0.16,  # %16
    'debtToEquity': 65.0,
    'currentRatio': 1.6,
    'quickRatio': 1.2,
    'freeCashflow': 500000000,
    'pegRatio': 0.85,
    'revenueGrowth': 0.25,
    'dividendYield': 0.035
}

dates = pd.date_range("2025-01-01", periods=100, freq='B')
close_prices = 100 + np.cumsum(np.random.randn(100) * 1.5)
mock_df = pd.DataFrame({
    'Open': close_prices - 0.5,
    'High': close_prices + 1.0,
    'Low': close_prices - 1.0,
    'Close': close_prices,
    'Volume': np.random.randint(100000, 500000, size=100),
    'RSI': np.random.uniform(30, 70, size=100),
    'MACD': np.random.uniform(-1, 1, size=100),
    'MACD_Signal': np.random.uniform(-1, 1, size=100),
    'ATR': np.full(100, 2.5),
    'SMA_50': close_prices * 0.98,
    'SMA_200': close_prices * 0.95
}, index=dates)

print("\n=== 2. EFSANEVİ YATIRIMCILAR TESTİ (ai-hedge-fund) ===")
from advanced_finai_engine import LegendaryInvestorsEngine
leg_res = LegendaryInvestorsEngine.analyze_stock("THYAO.IS", mock_info, {'rsi': 45.0, 'trend': 'Yükseliş Trendi'})
print(f"Konsensüs: {leg_res['consensus']['signal']} (Güven: %{leg_res['consensus']['average_confidence']})")
for name, data in leg_res['investors'].items():
    print(f"  - {name}: {data['signal']} (Güven: %{data['confidence']}) -> {data['summary'][:60]}...")

print("\n=== 3. BOĞA VS AYI MÜNAZARA TESTİ (TradingAgents) ===")
from advanced_finai_engine import BullBearDebateEngine
debate_res = BullBearDebateEngine.generate_debate("THYAO.IS", mock_df, mock_info)
print(f"Boğa Gücü: %{debate_res['bull_side']['power_score']} | Ayı Gücü: %{debate_res['bear_side']['power_score']}")
print(f"Hakem Kararı: {debate_res['referee_verdict']['decision']}")
print(f"Risk/Ödül Oranı: {debate_res['referee_verdict']['risk_reward_ratio']}")

print("\n=== 4. FINROBOT DUPONT & KURUMSAL SAĞLIK TESTİ ===")
from advanced_finai_engine import FinRobotCorporateEngine
fin_res = FinRobotCorporateEngine.calculate_dupont_and_health(mock_info)
dp = fin_res['dupont']
print(f"DuPont ROE: %{dp['roe']} (Net Marj: %{dp['net_profit_margin_pct']} x Devir: {dp['asset_turnover']} x Kaldıraç: {dp['financial_leverage']})")
print(f"Finansal Sağlık: {fin_res['financial_health']['status']} (Puan: {fin_res['financial_health']['score']}/100)")

print("\n=== 5. FREQTRADE AKILLI STOP & DCA TESTİ ===")
from advanced_finai_engine import FreqtradeRiskEngine
freq_res = FreqtradeRiskEngine.calculate_smart_stops(150.0, 3.5)
print(f"Sert Stop: {freq_res['hard_stop']['price']} TL (-%{freq_res['hard_stop']['pct_distance']})")
print(f"Trailing Stop Tetiklenme: {freq_res['trailing_stop']['activation_price']} TL")
print(f"Minimal ROI Kademeleri: {len(freq_res['minimal_roi'])} adet")
print(f"DCA Plan Kademeleri: {len(freq_res['dca_plan'])} adet")

print("\n=== 6. BERKSHIRE MOAT CHECKLIST TESTİ ===")
from advanced_finai_engine import BerkshireMoatEngine
moat_res = BerkshireMoatEngine.evaluate_checklist(mock_info)
print(f"Berkshire Puanı: %{moat_res['score']} - {moat_res['rating']} ({moat_res['passed_rules']}/{moat_res['total_rules']} kural)")

print("\n=== 7. FINRL PİYASA REJİMİ TESTİ ===")
from advanced_finai_engine import FinRLPortfolioEngine
reg_res = FinRLPortfolioEngine.detect_market_regime(mock_df)
print(f"Rejim: {reg_res['regime']}")
print(f"Tahsis: {reg_res['recommended_allocation']}")

print("\n=== 8. AI_INTEGRATIONS IMPORT VE ENTEGRASYON TESTİ ===")
from ai_integrations import (
    run_legendary_investors_analysis,
    run_bull_bear_debate_analysis,
    run_finrobot_corporate_analysis,
    run_freqtrade_smart_stops,
    run_berkshire_moat_analysis,
    run_finrl_regime_detection
)
print("[OK] ai_integrations fonksiyonları sorunsuz import edildi.")

print("\n=== 9. APP.PY VE STOCK_ANALYZER SYNTAX KONTROLÜ ===")
import py_compile
py_compile.compile("app.py", doraise=True)
py_compile.compile("stock_analyzer.py", doraise=True)
py_compile.compile("ai_integrations.py", doraise=True)
print("[BAŞARILI] Tüm dosyaların syntax derlemesi hatasız geçti!")