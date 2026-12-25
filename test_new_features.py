"""
Kronos + haber duygusu köprüsünün testi. ai-hedge-fund'un RAG, münazara, CoT ve portföy testleri,
o depodaki src/ klasörü kaldırıldığı için 2026-12-22'de silindi.

Çalıştırma:
    python test_new_features.py
"""
import sys
import os
import io

# Ensure stdout and stderr support UTF-8 encoding even in Windows terminal
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Test sonuçlarını takip et
results = []

def test_result(name, passed, detail=""):
    status = "✅ PASS" if passed else "❌ FAIL"
    results.append((name, passed, detail))
    print(f"  {status} - {name}")
    if detail:
        print(f"         {detail}")

print("=" * 60)
print("Kronos + Haber Duygusu Testi")
print("=" * 60)

# ──────────────────────────────────────────────────────────────
# TEST 3: Kronos + Sentiment Sinerjisi
# ──────────────────────────────────────────────────────────────
print("\n🧠 Test 3: Kronos + Sentiment Sinerjisi")
try:
    # ai_integrations.py'den fonksiyonları import et
    sys.path.insert(0, BASE_DIR)
    from ai_integrations import run_kronos_prediction, get_sentiment_enhanced_df
    
    test_result("Kronos + Sentiment import", True)
    
    # Sentiment enhanced DataFrame testi
    import pandas as pd
    import numpy as np
    
    dates = pd.date_range("2024-01-01", periods=50, freq="B")
    test_df = pd.DataFrame({
        "Open": np.random.uniform(100, 110, 50),
        "High": np.random.uniform(110, 120, 50),
        "Low": np.random.uniform(90, 100, 50),
        "Close": np.random.uniform(100, 115, 50),
        "Volume": np.random.randint(1000000, 5000000, 50),
    }, index=dates)
    
    # Sentiment feature enjeksiyonu
    enhanced_df = get_sentiment_enhanced_df(test_df, sentiment_score=0.7)
    
    has_sentiment = "sentiment_score" in enhanced_df.columns
    has_interaction = "price_sentiment_interaction" in enhanced_df.columns
    
    test_result("Sentiment sütunu eklendi", has_sentiment, 
                f"sentiment_score = {enhanced_df['sentiment_score'].iloc[0]}")
    test_result("Price-Sentiment interaction", has_interaction)
    
    # Geçmiş sınaması: yetersiz veride model yüklenmeden uyarı dönmeli
    from ai_integrations import run_kronos_backtest
    short_res = run_kronos_backtest(test_df, horizon=5)
    test_result("Kronos geçmiş sınaması (kısa veri uyarısı)", "no_data" in short_res, str(short_res))

    print("\n  Not: Gerçek Kronos tahmini için model indirilmesi gerekir.")

except Exception as e:
    test_result("Kronos + Sentiment", False, str(e))

# ──────────────────────────────────────────────────────────────
# SONUÇ ÖZETİ
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("📊 TEST SONUÇ ÖZETİ")
print("=" * 60)

passed = sum(1 for _, p, _ in results if p)
failed = sum(1 for _, p, _ in results if not p)
total = len(results)

print(f"\n  Toplam: {total} test")
print(f"  ✅ Geçen: {passed}")
print(f"  ❌ Başarısız: {failed}")
print(f"  Başarı oranı: {passed/total*100:.1f}%")

if failed > 0:
    print("\n  Başarısız testler:")
    for name, passed_flag, detail in results:
        if not passed_flag:
            print(f"    ❌ {name}: {detail}")

sys.exit(1 if failed else 0)
