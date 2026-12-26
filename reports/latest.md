# Crypto Scanner · 2026-12-27 02:49 (Asia/Dhaka)

**Source:** okx (live exchange data) · **Data as of:** 2026-12-27 02:00 (Asia/Dhaka) (newest closed 1h candle) · **Timeframes:** 1h, 4h · **Coins scanned:** 45/45 · **Run time:** 16s

## Market overview

| Metric | Value |
|---|---|
| Mood | **risk-on**: 62% of coins above EMA50 (1h) |
| BTC | 49,501.50 · +0.1% 24h · uptrend · RSI 53 |
| Setups found | 1 bullish · 2 bearish |
| Top gainers (24h) | MOVE +30.1%, STRN +11.1%, ME +10.6%, TAO +10.5%, CC +5.2% |
| Top losers (24h) | CORE -15.9%, PONS -8.9%, ONDO -2.4%, DOT -2.3%, STRK -1.8% |

## Top setups

| # | Coin | Direction | Score | Rating | Price | 24h | Volume | TFs | Signals |
|--:|---|---|--:|---|--:|--:|--:|:-:|---|
| 1 | **TAO/USDT** | 🟢 BULL | 7.5 | STRONG | 186.9900 | +10.5% | 6.5M | 2/2 | breakout (1h/4h), volume_spike (1h/4h), trend (1h/4h), rel_strength (1h/4h) +1 |
| 2 | **PONS/USDT** | 🔴 BEAR | 3.6 | WATCH | 0.12413 | -8.9% | 1.7M | 2/2 | breakout (4h), rel_strength (1h/4h), trend (1h), adx (1h) |
| 3 | **ARB/USDT** | 🔴 BEAR | 3.2 | WATCH | 0.10544 | -0.6% | 2.0M | 2/2 | ema_cross (4h), trend (4h), rel_strength (4h), macd_cross (1h) |

## Setup details

### 1. TAO/USDT · 🟢 BULL · score 7.5 (STRONG)

- **Price:** 186.9900 (+10.5% 24h) · **24h volume:** 6.5M USDT
- **1h:** RSI 80 · ADX 40 · uptrend · volume x4.7 · ATR 1.59%
- **4h:** RSI 75 · ADX 22 · uptrend · volume x3.1 · ATR 2.65%
- **Signals:**
  - `4h` **breakout**: closed beyond 20-bar high (180.4200), volume x3.1
  - `1h` **breakout**: closed beyond 20-bar high (182.4700), volume x4.7
  - `4h` **volume_spike**: volume x3.1 of average, candle +5.8%
  - `1h` **volume_spike**: volume x4.7 of average, candle +3.7%
  - `4h` **trend**: price > EMA50 > EMA200 (uptrend)
  - `4h` **rel_strength**: +6.0% vs BTC over 24 bars (coin +14.9%, BTC +8.9%)
  - `1h` **trend**: price > EMA50 > EMA200 (uptrend)
  - `1h` **rel_strength**: +11.5% vs BTC over 24 bars (coin +11.6%, BTC +0.1%)
  - `1h` **adx**: ADX 40, +DI dominant
- **Against:** 4h rsi_extreme; 1h rsi_extreme
- **Score:** bull 7.0 vs bear 0.5 · timeframes agreeing 2/2 · confluence +1.0
- **Reference levels** (ATR x1.5): stop 182.4793 (2.4% away) · targets 193.7560, 200.5221

### 2. PONS/USDT · 🔴 BEAR · score 3.6 (WATCH)

- **Price:** 0.12413 (-8.9% 24h) · **24h volume:** 1.7M USDT
- **1h:** RSI 24 · ADX 35 · downtrend · volume x1.0 · ATR 1.59%
- **4h:** RSI 36 · ADX 16 · mixed · volume x1.1 · ATR 4.40%
- **Signals:**
  - `4h` **breakout**: closed beyond 20-bar low (0.12658), 2 bars ago
  - `4h` **rel_strength**: -9.9% vs BTC over 24 bars (coin -0.9%, BTC +8.9%)
  - `1h` **trend**: price < EMA50 < EMA200 (downtrend)
  - `1h` **rel_strength**: -8.0% vs BTC over 24 bars (coin -8.0%, BTC +0.1%)
  - `1h` **adx**: ADX 35, -DI dominant
- **Against:** 1h rsi_extreme
- **Score:** bull 0.2 vs bear 2.8 · timeframes agreeing 2/2 · confluence +1.0
- **Reference levels** (ATR x1.5): stop 0.12712 (2.4% away) · targets 0.11965, 0.11517

### 3. ARB/USDT · 🔴 BEAR · score 3.2 (WATCH)

- **Price:** 0.10544 (-0.6% 24h) · **24h volume:** 2.0M USDT
- **1h:** RSI 41 · ADX 13 · mixed · volume x0.8 · ATR 0.98%
- **4h:** RSI 46 · ADX 18 · downtrend · volume x0.6 · ATR 2.71%
- **Signals:**
  - `4h` **ema_cross**: EMA9 crossed below EMA21, 2 bars ago
  - `4h` **trend**: price < EMA50 < EMA200 (downtrend)
  - `4h` **rel_strength**: -4.5% vs BTC over 24 bars (coin +4.4%, BTC +8.9%)
  - `1h` **macd_cross**: MACD crossed below signal line, 2 bars ago
- **Score:** bull 0.0 vs bear 2.2 · timeframes agreeing 2/2 · confluence +1.0
- **Reference levels** (ATR x1.5): stop 0.10700 (1.5% away) · targets 0.10310, 0.10077

## How to read this

- **Score** = signal weights averaged over the timeframes (1h, 4h), plus a confluence bonus when timeframes agree, reduced when the setup fights the higher-timeframe trend.
- **Rating:** WATCH >= 3, MODERATE >= 4.5, STRONG >= 6.5. A coin needs at least one fresh trigger (breakout, volume spike, squeeze release, RSI reversal, MACD or EMA cross); trend and ADX only add confirmation.
- **TFs** = how many scanned timeframes agree with the direction. All signals use closed candles only.

> Educational tool, not financial advice. Signals are built from past price and volume patterns and can be wrong. Reference stops and targets are ATR-based illustrations, not recommendations. Do your own research and never risk money you cannot afford to lose.
