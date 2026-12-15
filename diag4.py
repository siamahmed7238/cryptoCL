"""TEMPORARY diagnostic (round 4): what do the real USDT spot listings look like?

Read-only: public market data only, no keys. Prints to stdout; the workflow saves it.
"""
import collections
import statistics

import ccxt

from scanner.data import USER_AGENT


def load(ex_id):
    ex = getattr(ccxt, ex_id)({"enableRateLimit": True, "timeout": 30000, "userAgent": USER_AGENT})
    ex.load_markets()
    return ex


def usdt_spot(ex, tickers, min_vol):
    rows = []
    for sym, t in tickers.items():
        m = ex.markets.get(sym) or {}
        if not (m.get("spot") and m.get("quote") == "USDT" and m.get("active") is not False):
            continue
        vol = float(t.get("quoteVolume") or 0)
        if vol >= min_vol:
            rows.append((vol, sym, m, t))
    rows.sort(key=lambda r: -r[0])
    return rows


def small_histograms(markets):
    """Info fields with few distinct values across all USDT spot markets."""
    values = collections.defaultdict(collections.Counter)
    for m in markets:
        for key, val in (m.get("info") or {}).items():
            if isinstance(val, (str, int, float, bool)) or val is None:
                values[key][str(val)] += 1
    for key in sorted(values):
        if len(values[key]) <= 12:
            print("   field", key, dict(values[key]))


# --------------------------------------------------------------------------- OKX
print("=" * 70, "\nOKX")
ex = load("okx")
spot_all = [m for m in ex.markets.values() if m.get("spot") and m.get("quote") == "USDT"]
cats = collections.Counter(str((m.get("info") or {}).get("instCategory")) for m in spot_all)
print("spot USDT markets:", len(spot_all), "| instCategory:", dict(cats))
non1 = sorted(m["base"] for m in spot_all if str((m.get("info") or {}).get("instCategory")) != "1")
print("ALL non-crypto (category != 1) bases:", len(non1))
print(" ".join(non1))

tickers = ex.fetch_tickers()
rows = usdt_spot(ex, tickers, 300_000)
print("category-1 pairs >= 300k volume:", sum(1 for r in rows if str((r[2].get('info') or {}).get('instCategory')) == "1"))
print("category-1 bases (volume order, millions USDT):")
print(" ".join(f"{s.split('/')[0]}:{v / 1e6:.1f}" for v, s, m, _ in rows
               if str((m.get("info") or {}).get("instCategory")) == "1"))

print("-- price range over the last 250 closed-or-open 1h closes (smallest first), category 1, volume >= 1M --")
ranges = []
for vol, sym, m, _ in rows:
    if vol < 1_000_000 or str((m.get("info") or {}).get("instCategory")) != "1":
        continue
    try:
        candles = ex.fetch_ohlcv(sym, "1h", limit=250)
    except Exception as exc:  # noqa: BLE001
        print("  ", sym, "candles failed:", type(exc).__name__)
        continue
    closes = [c[4] for c in candles if c[4]]
    if len(closes) < 100:
        continue
    med = statistics.median(closes)
    rng = (max(closes) - min(closes)) / med * 100.0
    ranges.append((rng, sym.split("/")[0], med, len(closes), vol))
ranges.sort()
for rng, base, med, n, vol in ranges[:30]:
    print(f"   {base:<10} range={rng:6.2f}%  median={med:<12.6g} n={n}  vol={vol / 1e6:.1f}M")
print("   ... largest 5:", [(b, round(r, 1)) for r, b, *_ in ranges[-5:]], "| count:", len(ranges))

# --------------------------------------------------------------------------- KuCoin / Gate
for ex_id in ("kucoin", "gate"):
    print("=" * 70, "\n" + ex_id.upper())
    try:
        ex = load(ex_id)
        spot_all = [m for m in ex.markets.values() if m.get("spot") and m.get("quote") == "USDT"]
        print("spot USDT markets:", len(spot_all))
        small_histograms(spot_all)
        tickers = ex.fetch_tickers()
        rows = usdt_spot(ex, tickers, 300_000)
        print("pairs >= 300k:", len(rows), "(base:volume in millions, volume order)")
        print(" ".join(f"{s.split('/')[0]}:{v / 1e6:.1f}" for v, s, _, _ in rows))
        probe = ["BTC/USDT", "NVDAX/USDT", "AAPLX/USDT", "MUX/USDT", "GOOGLON/USDT",
                 "NVDAG/USDT", "SPYG/USDT", "AAPLG/USDT", "USDY/USDT", "ZEC5L/USDT"]
        for sym in probe:
            m = ex.markets.get(sym)
            if m:
                info = m.get("info") or {}
                print("  ", sym, {k: v for k, v in info.items() if not isinstance(v, (dict, list))})
    except Exception as exc:  # noqa: BLE001
        print(ex_id, "FAILED", type(exc).__name__, str(exc)[:160])
