"""Auto mode: real historical prices from Yahoo Finance (via yfinance). Prices are adjusted for splits and dividends."""
import re
import pandas as pd

INDEX_MAP = {
    "Nifty 50": "^NSEI", "Sensex": "^BSESN", "Nifty Bank": "^NSEBANK", "Nifty IT": "^CNXIT",
    "Nifty Next 50": "^NSMIDCP", "Nifty 500": "^CRSLDX",
}


def normalise_ticker(t):
    t = t.strip().upper()
    if not t:
        return None
    if t.startswith("^") or "." in t:
        return t
    return t + ".NS"          # bare NSE symbol -> Yahoo's NSE suffix


def parse_tickers(text):
    return [x for x in (normalise_ticker(p) for p in re.split(r"[,\n;]+", text or "")) if x]


def fetch_prices(symbols, start, end=None):
    """Returns (dict label->price Series, dict label->error message). One request per symbol so one failure
    does not hide the others."""
    import yfinance as yf
    ok, bad = {}, {}
    for label, sym in symbols.items():
        try:
            d = yf.download(sym, start=str(start), end=None if end is None else str(end), progress=False,
                            auto_adjust=True, actions=False)
            if d is None or d.empty:
                bad[label] = f"no data returned for {sym}"
                continue
            c = d["Close"]
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c = c.dropna()
            c = c[c > 0]
            c.index = pd.DatetimeIndex(c.index).tz_localize(None).normalize()
            c.name = label
            if len(c) < 3:
                bad[label] = f"fewer than 3 prices for {sym}"
            else:
                ok[label] = c
        except Exception as e:  # network / symbol errors
            bad[label] = f"{type(e).__name__}: {str(e)[:120]}"
    return ok, bad
