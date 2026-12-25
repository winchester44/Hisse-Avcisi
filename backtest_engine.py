"""
backtest_engine.py
==================
Gerçekçi Backtest Motoru — ATR Dinamik Slippage Destekli

Canlı Quant-AI motorunun (quant_ai_engine.py) sinyallerini geçmiş OHLCV verisi
üzerinde simüle eder. Sinyaller ayrı bir kopyadan değil, doğrudan canlı motordan
gelir (quant_ai_history); ekranda görülen AL/SAT ile sınanan AL/SAT aynıdır.

Look-ahead bias önlemi:
  - Sinyal t günü kapanışıyla, yalnızca t gününe kadarki veriyle hesaplanır.
  - İşlem (giriş/çıkış) t+1 gününün AÇILIŞ fiyatından yapılır.
  - Gün içinde (stop/hedef) çıkılan gün yeniden alım yapılmaz: o günün açılışı geçmişte kalmıştır.

Gerçekçilik önlemleri:
  - Her işlemde (alım VE satım ayrı ayrı) komisyon/friction cost uygulanır.
  - ATR tabanlı dinamik slippage: Slippage = ATR_Pct × k × Fiyat
  - Günlük sermaye eğrisi (equity curve) tutulur.
"""

import math

import numpy as np
import pandas as pd

from quant_ai_engine import quant_ai_history


def probabilistic_sharpe(returns) -> float:
    """Gerçek Sharpe oranının 0'dan büyük olma olasılığı (%), Bailey & López de Prado (2012).

    Günlük getirilerin sayısını, çarpıklığını ve basıklığını hesaba katar: kısa ya da
    kalın kuyruklu bir seride yüksek görünen Sharpe düşük olasılık verir. Tek bir
    strateji için geçerlidir; birçok strateji deneyip en iyisini seçmenin şansını düzeltmez.
    """
    r = pd.Series(returns, dtype=float).dropna()
    n = len(r)
    if n < 30 or r.std() <= 1e-12:
        return float('nan')
    sr = r.mean() / r.std()
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0  # pandas fazlalık basıklık döndürür
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return float('nan')
    z = sr * math.sqrt(n - 1) / math.sqrt(denom)
    return 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))


class BacktestEngine:
    """
    Vektörel Backtest Motoru — ATR Dinamik Slippage Destekli.

    Parametreler
    ------------
    df : pd.DataFrame
        'calculate_technical_indicators()' ile zenginleştirilmiş OHLCV verisi.
        Zorunlu sütunlar: Open, High, Low, Close, Volume, SMA_20, SMA_50, ATR
    initial_capital : float
        Başlangıç sermayesi (USD veya TL). Varsayılan: 10.000
    commission_pct : float
        İşlem başı komisyon oranı (0.001 = %0.1). Her alım VE satım için ayrı uygulanır.
    slippage_factor : float
        ATR_Pct çarpanı. Slippage = ATR_Pct * slippage_factor * Fiyat.
        Varsayılan 0.10 (ATR yüzdesinin %10'u kadar kayma). 0 ile devre dışı.
    start : tarih, isteğe bağlı
        Testin ilk günü. Öncesindeki satırlar yalnızca sinyallerin ısınması için kullanılır.
        Momentum için start'tan önce en az 13 ay veri verilmelidir.
    signals : pd.DataFrame, isteğe bağlı
        Önceden hesaplanmış quant_ai_history() çıktısı (yeniden hesaplamamak için).
    progress : fonksiyon, isteğe bağlı
        Sinyal hesabı sürerken 0-1 arası oranla çağrılır.
    """

    def __init__(self, df: pd.DataFrame, initial_capital: float = 10_000.0,
                 commission_pct: float = 0.001, slippage_factor: float = 0.10,
                 start=None, signals: pd.DataFrame = None, progress=None):
        self.df = df.copy()
        self.start = start
        self.signals = signals
        self.progress = progress
        self.initial_capital = initial_capital
        self.commission = commission_pct
        self.slippage_factor = slippage_factor
        self.trailing_atr_mult = 2.5   # Daha genis stop = erken stop-out azaltir
        self.max_holding_days = 60      # Maksimum tutma suresi (gun)

    # ──────────────────────────────────────────────────────────────────────────
    # ATR DİNAMİK SLIPPAGE FONKSİYONU
    # ──────────────────────────────────────────────────────────────────────────
    def _apply_slippage(self, price: float, atr_pct: float, side: str) -> float:
        """
        Fiyata yöne bağlı dinamik kayma (slippage) uygular.

        Matematik:
            slippage_amount = ATR_Pct × slippage_factor × Fiyat

        Yön kuralları (look-ahead bias yok — ATR t gününe ait):
            BUY  → fiyat yukarı kayar (daha pahalıya alırsın)
            SELL / STOP → fiyat aşağı kayar (daha ucuza satarsın)

        Parameters
        ----------
        price : float     — Ham emir fiyatı
        atr_pct : float   — ATR / Close oranı (0-1 arası, ör. 0.025 = %2.5)
        side : str        — 'BUY' veya 'SELL'

        Returns
        -------
        float — Slippage uygulanmış gerçekçi dolum fiyatı
        """
        if self.slippage_factor <= 0 or not np.isfinite(atr_pct) or atr_pct <= 0:
            return price
        slip_amount = atr_pct * self.slippage_factor * price
        if side == 'BUY':
            return price + slip_amount  # Alışta yukarı kayma
        else:
            return price - slip_amount  # Satışta aşağı kayma


    # ──────────────────────────────────────────────────────────────────────────
    # SİNYALLER (canlı motordan)
    # ──────────────────────────────────────────────────────────────────────────
    def _compute_signals(self) -> pd.DataFrame:
        """Test penceresindeki her güne canlı motorun sinyalini, stop ve hedefini ekler."""
        sig = self.signals
        if sig is None:
            sig = quant_ai_history(self.df, start=self.start, progress=self.progress)
        df = self.df.loc[sig.index].copy()
        close = df['Close']
        atr = df['ATR'] if 'ATR' in df.columns else (df['High'] - df['Low']).rolling(14).mean()
        df['ATR'] = atr
        df['atr_pct'] = (atr / close).fillna(0)  # 0-1 arası oran (slippage modeli için)
        df['consensus_signal'] = sig['signal']
        df['confidence'] = sig['confidence']
        df['suggested_sl'] = sig['stop_loss']
        df['suggested_tp'] = sig['take_profit']
        vote_cols = [c for c in sig.columns if c.startswith('vote_')]
        df[vote_cols] = sig[vote_cols]
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # ANA FONKSİYON: Backtest'i Çalıştır
    # ──────────────────────────────────────────────────────────────────────────
    def run(self) -> dict:
        """
        Backtest'i çalıştırır ve sonuçları döndürür.

        Dönüş değeri (dict)
        -------------------
        equity_curve      : pd.Series   – Günlük sermaye değerleri
        total_return_pct  : float        – Toplam net getiri %
        hit_rate_pct      : float        – Kazanma oranı %
        max_drawdown_pct  : float        – Maksimum düşüş %
        sharpe_ratio      : float        – Yıllıklandırılmış Sharpe oranı
        total_trades      : int          – Gerçekleşen alım işlemi sayısı
        final_capital     : float        – Son sermaye değeri
        buy_and_hold_pct  : float        – Al-tut getirisi (karşılaştırma için)
        trade_log         : list[dict]   – Detaylı işlem kayıtları
        signals_df        : pd.DataFrame – Günlük sinyal tablosu
        """
        # Sinyalleri hesapla
        df = self._compute_signals()

        if len(df) < 10:
            raise ValueError("Backtest için yeterli veri yok. Daha uzun bir periyot seçin.")

        # ── Simülasyon Döngüsü ────────────────────────────────────────────────
        capital      = float(self.initial_capital)
        position     = 0.0        # Tutulan hisse adedi
        in_position  = False
        entry_price  = 0.0        # Giriş maliyeti (komisyon dahil)

        trade_log    = []

        # FIX #11: Equity curve başlangıcı = initial_capital (ilk alıştan önce).
        # Önceki kodda loop içindeki ilk append günün SONU fiyatıyla yapılıyordu,
        # bu 1 bar kaymaya yol açıyordu. Şimdi ilk eleman açıkça initial_capital.
        equity_list  = [float(self.initial_capital)]
        flat_list    = []  # gün kapanışında hissede değil mi

        signals  = df['consensus_signal'].values
        opens    = df['Open'].values.astype(float)
        highs    = df['High'].values.astype(float)
        lows     = df['Low'].values.astype(float)
        closes   = df['Close'].values.astype(float)
        sl_vals  = df['suggested_sl'].values.astype(float)
        tp_vals  = df['suggested_tp'].values.astype(float)
        atr_vals = df['ATR'].values.astype(float) if 'ATR' in df.columns else np.zeros(len(df))
        atr_pct_vals = df['atr_pct'].values.astype(float)  # Slippage modeli için
        dates    = df.index
        active_sl = np.nan
        active_tp = np.nan
        bars_held = 0
        total_slippage_cost = 0.0  # Toplam kayma maliyeti takibi

        def close_position(i, reason, raw_price):
            """Pozisyonu i+1 gününde raw_price'tan (kayma ve komisyonla) kapatır."""
            nonlocal capital, position, in_position, bars_held, active_sl, active_tp, total_slippage_cost
            exit_price = self._apply_slippage(raw_price, atr_pct_vals[i], 'SELL')
            capital = position * exit_price * (1.0 - self.commission)
            entry_net_cost = entry_price * (1.0 + self.commission)
            exit_net_recv  = exit_price  * (1.0 - self.commission)
            trade_ret = (exit_net_recv - entry_net_cost) / entry_net_cost * 100
            slip_amt  = abs(exit_price - raw_price)
            total_slippage_cost += slip_amt * position
            position, in_position, bars_held = 0.0, False, 0
            active_sl = active_tp = np.nan
            trade_log.append({
                'işlem_no': len([t for t in trade_log if t['tip'] in ('SATIŞ', 'STOP-LOSS', 'TAKE-PROFIT', 'TIME-EXIT')]) + 1,
                'tip': reason,
                'tarih': str(dates[i + 1].date()),
                'fiyat': round(exit_price, 4),
                'getiri_pct': round(trade_ret, 2),
                'komisyon_pct': self.commission * 100,
                'slippage': round(slip_amt, 4),
            })

        def intraday_exit(i):
            """i+1 gününde stop ya da hedef görüldüyse (neden, fiyat). İkisi de görüldüyse ihtiyatla stop."""
            if np.isfinite(active_sl) and lows[i + 1] <= active_sl:
                return 'STOP-LOSS', min(opens[i + 1], active_sl)    # boşluklu açılışta açılıştan dolar
            if np.isfinite(active_tp) and highs[i + 1] >= active_tp:
                return 'TAKE-PROFIT', max(opens[i + 1], active_tp)
            return None

        for i in range(len(df) - 1):
            current_equity = capital + position * closes[i]
            equity_list.append(current_equity)
            flat_list.append(not in_position)

            sig       = signals[i]
            next_open = opens[i + 1]
            curr_sl   = sl_vals[i]
            curr_tp   = tp_vals[i]
            # Look-ahead yok: iz süren stop t gününün (bilinen) ATR'si ile hesaplanır.
            # (Önceden t+1 ATR'si kullanılıyordu; o değer t+1'in yüksek/düşüğünü içerir.)
            curr_atr  = atr_vals[i]
            curr_atr_pct = atr_pct_vals[i]  # t günü ATR_Pct (look-ahead yok)

            if in_position:
                bars_held += 1

                if np.isfinite(curr_atr) and curr_atr > 0:
                    trailing_sl = closes[i] - (curr_atr * self.trailing_atr_mult)
                    active_sl = trailing_sl if not np.isfinite(active_sl) else max(active_sl, trailing_sl)

                # Açılışta verilen satış emri, gün içindeki stop/hedeften önce gerçekleşir
                if sig == 'SELL':
                    hit = ('SATIŞ', next_open)
                elif bars_held >= self.max_holding_days:
                    hit = ('TIME-EXIT', next_open)
                else:
                    hit = intraday_exit(i)
                if hit is not None:
                    close_position(i, *hit)
                    continue  # aynı günün açılışından yeniden alınamaz

            # Açılış hedefi aşmışsa ya da stopun altındaysa plan geçersizdir: alınmaz
            gecersiz = next_open >= curr_tp or next_open <= curr_sl
            if sig == 'BUY' and not in_position and capital > 0 and not gecersiz:
                # ATR Dinamik Slippage: Alış fiyatı yukarı kayar
                fill_price = self._apply_slippage(next_open, curr_atr_pct, 'BUY')
                slip_amt = fill_price - next_open
                total_slippage_cost += slip_amt * (capital / fill_price)
                gross_spend = capital
                net_spend = gross_spend * (1.0 - self.commission)
                position = net_spend / fill_price
                # Fix #2: Giriş fiyatı olarak slippage uygulanmış fiyat
                entry_price = fill_price
                capital = 0.0
                in_position = True
                bars_held = 0
                active_sl = curr_sl if np.isfinite(curr_sl) else np.nan
                active_tp = curr_tp if np.isfinite(curr_tp) else np.nan

                trade_log.append({
                    'işlem_no': len([t for t in trade_log if t['tip'] == 'ALIŞ']) + 1,
                    'tip': 'ALIŞ',
                    'tarih': str(dates[i + 1].date()),
                    'fiyat': round(fill_price, 4),
                    'ham_fiyat': round(next_open, 4),
                    'slippage': round(slip_amt, 4),
                    'komisyon_pct': self.commission * 100,
                    # Fix #8: NaN sl/tp değerlerini güvenli format
                    'sl': round(float(curr_sl), 4) if np.isfinite(curr_sl) else None,
                    'tp': round(float(curr_tp), 4) if np.isfinite(curr_tp) else None,
                })

                # Stop ve hedef, alımın yapıldığı gün de geçerlidir
                hit = intraday_exit(i)
                if hit is not None:
                    close_position(i, *hit)

        flat_list.append(not in_position)
        flat = np.array(flat_list)
        idle = pd.Series(np.r_[True, flat[:-1]] & flat, index=dates)  # önceki kapanıştan bu yana hep nakitte

        # ── Dönem sonu: açık pozisyon varsa piyasa fiyatından kapat ──────────
        if in_position:
            final_close  = closes[-1]
            capital      = position * final_close * (1.0 - self.commission)
            # Fix #2: Correct two-sided commission — end-of-period close
            entry_cost_fc = entry_price * (1.0 + self.commission)
            exit_recv_fc  = final_close  * (1.0 - self.commission)
            trade_ret     = (exit_recv_fc - entry_cost_fc) / entry_cost_fc * 100
            position     = 0.0

            trade_log.append({
                'tip'         : 'OTOMATİK KAPANIŞ',
                'tarih'       : str(dates[-1].date()),
                'fiyat'       : round(final_close, 4),
                'getiri_pct'  : round(trade_ret, 2),
                'not'         : 'Test süresi doldu, pozisyon kapatıldı',
            })

        equity_list.append(capital)
        final_equity = capital

        # ── Equity Curve ─────────────────────────────────────────────────────
        # FIX #11: equity_list[0] = initial_capital (alıştan önce),
        # loop N-1 eleman, final append 1 eleman → toplam N+1 eleman.
        # Index: dates[0] öncesine "başlangıç" noktası ekliyoruz.
        equity_index = pd.DatetimeIndex(
            [dates[0] - pd.Timedelta(days=1)] + list(dates)
        )
        equity_series = pd.Series(equity_list, index=equity_index, name='equity')


        # ── Metrik Hesaplamaları ──────────────────────────────────────────────

        # 1. Toplam Getiri
        total_return_pct = (final_equity - self.initial_capital) / self.initial_capital * 100

        # 2. Hit Rate (Kazanma Oranı)
        sale_returns = [t['getiri_pct'] for t in trade_log
                        if t['tip'] in ('SATIŞ', 'STOP-LOSS', 'TAKE-PROFIT', 'TIME-EXIT', 'OTOMATİK KAPANIŞ')
                        and 'getiri_pct' in t]
        hit_rate_pct = (
            sum(1 for r in sale_returns if r > 0) / len(sale_returns) * 100
            if sale_returns else 0.0
        )

        # 3. Max Drawdown
        roll_max      = equity_series.cummax()
        drawdown      = (equity_series - roll_max) / roll_max * 100
        max_drawdown  = float(drawdown.min())

        # 4. Sharpe Ratio (yıllıklandırılmış, risk-free = 0 varsayımı)
        daily_returns  = equity_series.pct_change().dropna()
        if daily_returns.std() > 1e-9:
            sharpe = float(daily_returns.mean() / daily_returns.std() * np.sqrt(252))
        else:
            sharpe = 0.0

        # 5. Sortino Ratio (yalnızca negatif getiriler üzerinden)
        neg_returns = daily_returns[daily_returns < 0]
        if len(neg_returns) > 0 and neg_returns.std() > 1e-9:
            sortino = float(daily_returns.mean() / neg_returns.std() * np.sqrt(252))
        else:
            sortino = 0.0

        # 6. Al-Tut (Buy & Hold) karşılaştırması
        bnh_return_pct = (closes[-1] - closes[0]) / closes[0] * 100

        # 6b. Şans testi: Sharpe > 0 ve stratejinin al-tutu günlük bazda geçme olasılığı
        psr_pct = probabilistic_sharpe(daily_returns)
        bnh_daily = pd.Series(closes, index=dates).pct_change()
        excess = (daily_returns - bnh_daily.reindex(daily_returns.index)).dropna()
        psr_vs_bnh_pct = probabilistic_sharpe(excess)

        # 7. İşlem sayıları
        n_buys  = len([t for t in trade_log if str(t['tip']).startswith('ALIŞ')])
        n_sells = len([t for t in trade_log if str(t['tip']) in ('SATIŞ', 'STOP-LOSS', 'TAKE-PROFIT', 'TIME-EXIT', 'OTOMATİK KAPANIŞ')])

        # ── Sinyal Tablosu (UI'da gösterilecek günlük tablo) ──────────────────
        _labels = {
            'momentum': 'Momentum', 'moving_avg': 'Ortalamalar', 'pivot': 'Pivot', 'donchian': 'Donchian',
            'sentiment': 'Haber', 'aso': 'ASO', 'bb_rsi': 'BB+RSI', 'macd_ema': 'MACD+EMA',
            'macd_v24': 'MACD v2.4', 'stochrsi_v24': 'StochRSI', 'wavetrend': 'WaveTrend', 'bbhunter': 'BB Hunter',
        }
        _cols = {'Open': 'Açılış', 'High': 'Yüksek', 'Low': 'Düşük', 'Close': 'Kapanış', 'Volume': 'Hacim',
                 'consensus_signal': 'Sinyal', 'confidence': 'Uzlaşı',
                 **{f'vote_{k}': v for k, v in _labels.items()},
                 'suggested_sl': 'Stop-Loss', 'suggested_tp': 'Take-Profit'}
        _cols = {k: v for k, v in _cols.items() if k in df.columns}
        signals_df = df[list(_cols)].rename(columns=_cols)

        return {
            # ── Ana Metrikler ──────────────────────────────────────────────────
            'equity_curve'     : equity_series,
            'bnh_curve'        : pd.Series(closes / closes[0] * self.initial_capital, index=dates, name='bnh'),
            'idle_days'        : idle,
            'total_return_pct' : round(total_return_pct, 2),
            'hit_rate_pct'     : round(hit_rate_pct, 1),
            'max_drawdown_pct' : round(max_drawdown, 2),
            'sharpe_ratio'     : round(sharpe, 2),
            'sortino_ratio'    : round(sortino, 2),
            'total_trades'     : n_buys,
            'total_sells'      : n_sells,
            'final_capital'    : round(final_equity, 2),
            'buy_and_hold_pct' : round(bnh_return_pct, 2),
            'psr_pct'          : round(psr_pct, 1),
            'psr_vs_bnh_pct'   : round(psr_vs_bnh_pct, 1),
            # ── Detay ─────────────────────────────────────────────────────────
            'trade_log'        : trade_log,
            'signals_df'       : signals_df,
            'initial_capital'  : self.initial_capital,
            'commission_pct'   : self.commission * 100,
            # ── Slippage Bilgisi ──────────────────────────────────────────────
            'slippage_factor'  : self.slippage_factor,
            'total_slippage_cost' : round(total_slippage_cost, 2),
        }
        
def run_vectorized_backtest(df, initial_capital=10000, commission_pct=0.001, slippage_factor=0.10):
    """BacktestEngine için kolaylaştırıcı fonksiyon."""
    engine = BacktestEngine(df, initial_capital=initial_capital, commission_pct=commission_pct, slippage_factor=slippage_factor)
    return engine.run()
