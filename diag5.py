"""TEMPORARY diagnostic (round 5): dump every USDT spot listing with its label, to test name rules offline.

Read-only: public market data only, no keys. One tab-separated file per exchange.
"""
import ccxt

from scanner.data import USER_AGENT

OUT = "verify-out"


def load(ex_id):
    ex = getattr(ccxt, ex_id)({"enableRateLimit": True, "timeout": 30000, "userAgent": USER_AGENT})
    ex.load_markets()
    return ex


def clean(value):
    return str(value).replace("\t", " ").replace("\n", " ")


LABEL = {
    "okx": lambda info: info.get("instCategory"),
    "kucoin": lambda info: info.get("market"),
    "gate": lambda info: info.get("base_name"),
}

for ex_id, label in LABEL.items():
    try:
        ex = load(ex_id)
        tickers = ex.fetch_tickers()
        rows = []
        for sym, m in ex.markets.items():
            if not (m.get("spot") and m.get("quote") == "USDT" and m.get("active") is not False):
                continue
            t = tickers.get(sym) or {}
            rows.append((m["base"], clean(label(m.get("info") or {})), float(t.get("quoteVolume") or 0)))
        rows.sort(key=lambda r: -r[2])
        with open(f"{OUT}/listing-{ex_id}.tsv", "w", encoding="utf-8") as fh:
            fh.write("base\tlabel\tquote_volume\n")
            for base, lab, vol in rows:
                fh.write(f"{base}\t{lab}\t{vol:.0f}\n")
        print(ex_id, "rows:", len(rows))
    except Exception as exc:  # noqa: BLE001
        print(ex_id, "FAILED", type(exc).__name__, str(exc)[:160])
