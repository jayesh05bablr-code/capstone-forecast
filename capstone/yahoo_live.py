"""Yahoo Finance stand-in for NSE's live feed, used only when NSE's own feed has no data.

NSE's public live server (mcp.nseindia.in/cmmkt) answers even when its price crawler has stopped:
every quote then comes back as "No allstocks data available". When that happens the app keeps
working with these Yahoo Finance numbers instead (no key needed; may lag NSE by a few minutes).

The shapes match what the NSE code returns, so the pages need no other change:
* universe_quotes() -> the DataFrame market_flow.fetch_quotes() builds
* quotes()          -> the dict nse_mcp.quotes() builds
* indices()         -> the dict of cm_get_live_indices rows, keyed by index name
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
# NSE index name -> Yahoo ticker
INDEX_TICKERS = {
    "NIFTY 50": "^NSEI",
    "NIFTY NEXT 50": "^NSMIDCP",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY IT": "^CNXIT",
    "NIFTY FIN SERVICE": "NIFTY_FIN_SERVICE.NS",
    "NIFTY MIDCAP 100": "NIFTY_MIDCAP_100.NS",
    "INDIA VIX": "^INDIAVIX",
    "NIFTY AUTO": "^CNXAUTO",
    "NIFTY FMCG": "^CNXFMCG",
    "NIFTY PHARMA": "^CNXPHARMA",
    "NIFTY METAL": "^CNXMETAL",
    "NIFTY REALTY": "^CNXREALTY",
    "NIFTY ENERGY": "^CNXENERGY",
    "NIFTY MEDIA": "^CNXMEDIA",
    "NIFTY PSU BANK": "^CNXPSUBANK",
}
COLUMNS = ["symbol", "ltp", "open", "high", "low", "prev_close", "pct_change", "volume", "turnover_cr", "as_of"]
BATCH = 100  # tickers per yfinance request


def _daily(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """The last few daily bars per ticker (today's bar is the running session while the market is open)."""
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), BATCH):
        part = tickers[i:i + BATCH]
        try:
            raw = yf.download(part, period="5d", interval="1d", group_by="ticker", auto_adjust=False,
                              progress=False, threads=True)
        except Exception:
            continue
        if raw is None or raw.empty:
            continue
        for tk in part:
            try:
                df = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            df = df.rename(columns=str.lower).dropna(subset=["close"])
            if len(df):
                out[tk] = df
    return out


def _as_of(bar_day) -> datetime:
    """Now (IST) for today's running bar, 15:30 for an earlier session's close."""
    now = pd.Timestamp.now(tz=IST).tz_localize(None)
    day = pd.Timestamp(bar_day).tz_localize(None) if pd.Timestamp(bar_day).tzinfo else pd.Timestamp(bar_day)
    if day.date() == now.date():
        return now.floor("min").to_pydatetime()
    return day.normalize().replace(hour=15, minute=30).to_pydatetime()


def _row(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    prev = float(df["close"].iloc[-2]) if len(df) > 1 else np.nan
    ltp = float(last["close"])
    vol = float(last.get("volume", np.nan) or 0)
    return {"ltp": ltp, "open": float(last.get("open", np.nan)), "high": float(last.get("high", np.nan)),
            "low": float(last.get("low", np.nan)), "prev_close": prev,
            "pct_change": round((ltp / prev - 1) * 100, 2) if prev and not np.isnan(prev) else np.nan,
            "volume": vol, "turnover_cr": ltp * vol / 1e7,  # Yahoo gives no traded value: close x volume
            "as_of": _as_of(df.index[-1])}


def universe_quotes(symbols: list[str]) -> pd.DataFrame:
    """One row per NSE symbol, in market_flow.fetch_quotes' columns (stocks Yahoo lacks are left out)."""
    got = _daily([f"{s}.NS" for s in symbols])
    rows = [{"symbol": s, **_row(got[f"{s}.NS"])} for s in symbols if f"{s}.NS" in got]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["as_of"] = pd.to_datetime(df["as_of"], errors="coerce")
    return df


def quotes(symbols: list[str]) -> dict[str, dict]:
    """{symbol: quote} in nse_mcp.quote's shape, from Yahoo. Never raises."""
    try:
        df = universe_quotes(symbols)
    except Exception:
        return {}
    out = {}
    for r in df.to_dict("records"):
        out[r["symbol"]] = {**r, "change": r["ltp"] - r["prev_close"] if r["prev_close"] == r["prev_close"] else None,
                            "as_of": pd.Timestamp(r["as_of"]).to_pydatetime() if pd.notna(r["as_of"]) else None,
                            "source": "Yahoo"}
    return out


def indices(names: list[str]) -> dict[str, dict]:
    """{index name: row} shaped like NSE's cm_get_live_indices rows (last, percChange, high, low...)."""
    wanted = {n: INDEX_TICKERS[n] for n in names if n in INDEX_TICKERS}
    try:
        got = _daily(list(wanted.values()))
    except Exception:
        return {}
    out = {}
    for name, tk in wanted.items():
        if tk not in got:
            continue
        r = _row(got[tk])
        out[name] = {"indexName": name, "last": r["ltp"], "percChange": r["pct_change"], "high": r["high"],
                     "low": r["low"], "open": r["open"], "previousClose": r["prev_close"],
                     "timeVal": f"{r['as_of']:%d-%b-%Y %H:%M} (Yahoo)", "source": "Yahoo"}
    return out
