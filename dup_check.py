import ast, os, sys, json

print("=" * 60)
print("CAKISMA VE TEKRAR ANALİZİ")
print("=" * 60)

# 1. ai_integrations.py icindeki fonksiyon listesi
with open('ai_integrations.py', 'r', encoding='utf-8') as f:
    tree_ai = ast.parse(f.read())
funcs_ai = [node.name for node in ast.walk(tree_ai) if isinstance(node, ast.FunctionDef)]
print("\n--- ai_integrations.py: %d fonksiyon ---" % len(funcs_ai))
for fn in funcs_ai:
    print("  ", fn)

# 2. advanced_finai_engine.py icindeki class ve method listesi
with open('advanced_finai_engine.py', 'r', encoding='utf-8') as f:
    tree_adv = ast.parse(f.read())
classes_adv = []
for node in ast.walk(tree_adv):
    if isinstance(node, ast.ClassDef):
        methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
        classes_adv.append((node.name, methods))
print("\n--- advanced_finai_engine.py: %d class ---" % len(classes_adv))
for cname, methods in classes_adv:
    print("  %s: %s" % (cname, methods))

# 3. stock_analyzer.py icindeki fonksiyonlar
with open('stock_analyzer.py', 'r', encoding='utf-8') as f:
    tree_sa = ast.parse(f.read())
funcs_sa = [node.name for node in ast.walk(tree_sa) if isinstance(node, ast.FunctionDef)]
print("\n--- stock_analyzer.py: %d fonksiyon ---" % len(funcs_sa))
for fn in funcs_sa:
    print("  ", fn)

# 4. quant_ai_engine.py icindeki fonksiyonlar
with open('quant_ai_engine.py', 'r', encoding='utf-8') as f:
    tree_qa = ast.parse(f.read())
funcs_qa = [node.name for node in ast.walk(tree_qa) if isinstance(node, ast.FunctionDef)]
classes_qa = [(node.name, [n.name for n in node.body if isinstance(n, ast.FunctionDef)]) for node in ast.walk(tree_qa) if isinstance(node, ast.ClassDef)]
print("\n--- quant_ai_engine.py: %d fonksiyon, %d class ---" % (len(funcs_qa), len(classes_qa)))
for cname, methods in classes_qa:
    print("  CLASS %s: %s" % (cname, methods))

# 5. CAKISMA TESPİTİ
print("\n" + "=" * 60)
print("CAKISMA / TEKRAR TESPİTİ")
print("=" * 60)

# ai_integrations eski fonksiyonlar vs yeni fonksiyonlar
eski_ai = ['run_ai_hedge_fund', 'run_debate_analysis', 'run_trading_agents']
yeni_ai = ['run_legendary_investors_analysis', 'run_bull_bear_debate_analysis', 'run_finrobot_corporate_analysis', 'run_freqtrade_smart_stops', 'run_berkshire_moat_analysis', 'run_finrl_regime_detection']

print("\n1. ESKİ vs YENİ FONKSIYON CAKISMASI (ai_integrations.py):")
for eski in eski_ai:
    if eski in funcs_ai:
        print("  [ESKİ MEVCUT] %s -> Eski subprocess tabanli implementasyon" % eski)
for yeni in yeni_ai:
    if yeni in funcs_ai:
        print("  [YENİ MEVCUT] %s -> Yeni modüler implementasyon" % yeni)

# quant_ai_engine.py icinde benzerleri var mi?
print("\n2. quant_ai_engine.py'de BENZER ANALIZ VAR MI?")
overlap_keywords = ['dupont', 'stop_loss', 'trailing', 'dca', 'buffett', 'graham', 'lynch', 'druckenmiller', 'moat', 'regime']
with open('quant_ai_engine.py', 'r', encoding='utf-8') as f:
    qa_content = f.read().lower()
for kw in overlap_keywords:
    if kw in qa_content:
        # Find line number
        for i, line in enumerate(qa_content.split('\n'), 1):
            if kw in line and not line.strip().startswith('#'):
                print("  [BULUNDU] '%s' -> quant_ai_engine.py satir %d: %s" % (kw, i, line.strip()[:80]))
                break

# backtest_engine.py icinde stop/trailing var mi?
print("\n3. backtest_engine.py'de STOP/DCA CAKISMASI VAR MI?")
with open('backtest_engine.py', 'r', encoding='utf-8') as f:
    be_content = f.read().lower()
for kw in ['stop_loss', 'trailing_stop', 'dca', 'dollar_cost']:
    if kw in be_content:
        for i, line in enumerate(be_content.split('\n'), 1):
            if kw in line and not line.strip().startswith('#'):
                print("  [BULUNDU] '%s' -> backtest_engine.py satir %d: %s" % (kw, i, line.strip()[:80]))
                break

# app.py icinde eski run_ai_hedge_fund ve run_debate_analysis hala kullaniliyor mu?
print("\n4. app.py'de ESKİ FONKSIYONLARIN KULLANIMLARI:")
with open('app.py', 'r', encoding='utf-8') as f:
    app_content = f.read()
for fn in ['run_ai_hedge_fund', 'run_debate_analysis', 'run_trading_agents']:
    count = app_content.count(fn)
    if count > 0:
        for i, line in enumerate(app_content.split('\n'), 1):
            if fn in line:
                print("  [HALA KULLANILIYOR] '%s' -> app.py satir %d: %s" % (fn, i, line.strip()[:80]))

print("\n5. KLASOR CAKISMASI (kok dizin vs borsa icin yeni araclar):")
import pathlib
kok_dirs = set(d.name for d in pathlib.Path('.').iterdir() if d.is_dir() and not d.name.startswith('.') and not d.name.startswith('_'))
yeni_dirs = set(d.name for d in pathlib.Path('borsa icin yeni araclar').iterdir() if d.is_dir()) if pathlib.Path('borsa icin yeni araclar').exists() else set()
# Try Turkish chars
yeni_path = None
for d in pathlib.Path('.').iterdir():
    if d.is_dir() and 'yeni' in d.name.lower():
        yeni_path = d
        break
if yeni_path:
    yeni_dirs = set(d.name for d in yeni_path.iterdir() if d.is_dir())
    overlap = kok_dirs & yeni_dirs
    if overlap:
        for o in overlap:
            print("  [CAKISMA] '%s' hem kok dizinde hem yeni araclarda var" % o)
    else:
        print("  Klasor cakismasi yok (yedekleme basarili)")

print("\nAnaliz tamamlandi.")