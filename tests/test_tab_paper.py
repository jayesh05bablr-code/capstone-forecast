"""The paper trading page renders end to end on fake prices (no network), places a playbook order and shows it."""
from streamlit.testing.v1 import AppTest

SCRIPT = '''
from datetime import datetime
import pandas as pd
from capstone.ui import tab_paper
NOW = datetime(2026, 11, 20, 9, 22)
Q = pd.DataFrame([
    {"symbol": "INFY", "ltp": 1500.0, "open": 1490.0, "prev_close": 1530.0, "pct_change": -1.96, "as_of": NOW},
    {"symbol": "TCS", "ltp": 3000.0, "open": 2990.0, "prev_close": 3010.0, "pct_change": -0.33, "as_of": NOW},
    {"symbol": "SBIN", "ltp": 800.0, "open": 796.0, "prev_close": 812.0, "pct_change": -1.5, "as_of": NOW},
])
tab_paper._now = lambda: NOW
tab_paper._quotes = lambda: Q
tab_paper._nifty = lambda: {"open": 99.3, "prev_close": 100.0, "last": 99.3}
tab_paper._candles = lambda syms: {}
tab_paper._atr = lambda symbols, day: {"INFY": 1.2, "TCS": 1.0, "SBIN": 1.5}
tab_paper.render()
'''


def test_page_renders_and_places_a_playbook_order():
    at = AppTest.from_string(SCRIPT, default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("signal day" in m.value for m in at.markdown)
    load = [b for b in at.button if b.label == "Load into order ticket" and not b.disabled]
    assert load
    load[0].click().run()
    assert at.session_state["tk_plan"] is True
    go = [b for b in at.button if b.key == "tk_go"][0]
    go.click().run()
    assert not at.exception, at.exception
    acct = at.session_state["paper_acct"]
    assert acct["orders"][0]["status"] == "COMPLETE" and acct["orders"][0]["plan"] is True
    assert {o["tag"] for o in acct["orders"]} == {"entry", "stop-loss"}
