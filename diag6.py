"""TEMPORARY diagnostic (round 6): the peg check on real OKX candles, with the production code path.

Read-only: public market data only, no keys.
"""
import logging
import re
import io

from scanner.config import load_config
from scanner.data import drop_unclosed, make_source
from scanner.engine import run_scan
from datetime import datetime, timezone

# 1) Include stablecoins and wrapped coins on purpose (no exclude list) to see what the peg check catches.
buf = io.StringIO()
handler = logging.StreamHandler(buf)
handler.setLevel(logging.DEBUG)
log = logging.getLogger("scanner.engine")
log.setLevel(logging.DEBUG)
log.addHandler(handler)

cfg = load_config(None, {"exclude_bases": [], "min_quote_volume": 300000, "top_n": 300})
out = run_scan(cfg)
print(f"source={out.source} universe={out.universe_size} scanned={out.scanned} failed={out.failed} pegged={out.pegged}")
print("pegged coins:", sorted(re.findall(r"skipping (\S+): price stayed flat", buf.getvalue())))
print("timeframes:", cfg["timeframes"], "peg_range_pct:", cfg["peg_range_pct"])

# 2) The same candles, measured: the 4h and 1h close range of every coin, smallest first.
now = datetime.now(timezone.utc)
source = make_source(cfg, now=now)
source.connect()
rows = []
for t in source.fetch_universe():
    entry = [t.base]
    for tf in ("1h", "4h"):
        df = drop_unclosed(source.fetch_ohlcv(t.symbol, tf, 250), tf, now)
        if df is None or len(df) < 100:
            entry.append(None)
            continue
        close = df["close"]
        entry.append((float(close.max()) - float(close.min())) / float(close.median()) * 100.0)
    rows.append(entry)
for idx, tf in ((1, "1h"), (2, "4h")):
    ordered = sorted((r[idx], r[0]) for r in rows if r[idx] is not None)
    print(f"--- {tf}: 12 smallest close ranges (%), of {len(ordered)} coins")
    print("   ", [(b, round(v, 2)) for v, b in ordered[:12]])
