"""Yahoo Finance stand-in for NSE's live feed (no network: yfinance is faked)."""
import json
import sys
import types

import pandas as pd

from capstone import market_flow, nse_mcp, yahoo_live


def _fake_download(tickers, **kw):
    idx = pd.to_datetime(["2026-12-03", "2026-12-04"])
    frames = {}
    for i, tk in enumerate(tickers):
        base = 100.0 * (i + 1)
        frames[tk] = pd.DataFrame({"Open": [base, base + 1], "High": [base + 2, base + 3], "Low": [base - 1, base],
                                   "Close": [base, base * 1.01], "Adj Close": [base, base * 1.01],
                                   "Volume": [1000, 2000]}, index=idx)
    return pd.concat(frames, axis=1)


def _patch_yf(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=_fake_download))


def test_universe_quotes_shape(monkeypatch):
    _patch_yf(monkeypatch)
    df = yahoo_live.universe_quotes(["TCS", "INFY"])
    assert list(df["symbol"]) == ["TCS", "INFY"]
    assert set(yahoo_live.COLUMNS) <= set(df.columns)
    tcs = df.iloc[0]
    assert tcs["prev_close"] == 100 and abs(tcs["pct_change"] - 1.0) < 1e-9
    assert abs(tcs["turnover_cr"] - 101 * 2000 / 1e7) < 1e-9


def test_quotes_and_indices(monkeypatch):
    _patch_yf(monkeypatch)
    q = yahoo_live.quotes(["RELIANCE"])
    assert q["RELIANCE"]["ltp"] == 101 and q["RELIANCE"]["source"] == "Yahoo"
    ix = yahoo_live.indices(["NIFTY 50", "INDIA VIX", "NOT AN INDEX"])
    assert set(ix) == {"NIFTY 50", "INDIA VIX"} and ix["NIFTY 50"]["last"] == 101


def test_fetch_quotes_falls_back_when_nse_feed_empty(monkeypatch):
    _patch_yf(monkeypatch)
    monkeypatch.setattr(market_flow, "_by_prefix", lambda *a, **k: [])
    df = market_flow.fetch_quotes(["TCS", "INFY"])
    assert len(df) == 2 and market_flow._latest["source"] == "Yahoo"
    snap = market_flow.snapshot(df, pd.DataFrame({"symbol": ["TCS", "INFY"], "name": ["a", "b"],
                                                  "sector": ["IT", "IT"], "index": ["NIFTY 50"] * 2}))
    assert len(snap) == 2


def test_feed_status_reads_crawler_state(monkeypatch):
    class S:
        def request(self, method, params=None, retries=3):
            return {"content": [{"type": "text", "text": json.dumps({"available": False, "lastCrawled": "never"})}]}
    monkeypatch.setattr(nse_mcp, "_session", lambda server: S())
    nse_mcp._feed_status.update(at=0.0, val=None)
    assert nse_mcp.live_feed_status() == {"ok": False, "last": "never", "reachable": True}
    assert "down on NSE's side" in nse_mcp.feed_down_note()
    nse_mcp._feed_status.update(at=0.0, val=None)
