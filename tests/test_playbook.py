from datetime import datetime

import numpy as np
import pandas as pd

from capstone import playbook as pb, safety


def _daily(days=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-01", periods=days)
    rows, nifty = [], []
    for k, d in enumerate(dates):
        ngap = -1.0 if k % 5 == 4 else 0.1  # a panic open every fifth day
        nifty.append({"date": d, "open": 100 * (1 + ngap / 100), "high": 101, "low": 98, "close": 100})
        for i, s in enumerate(["AAA", "BBB", "CCC"]):
            gap = ngap - (i * 0.5 if ngap < 0 else 0)
            o = 100 * (1 + gap / 100)
            rows.append({"symbol": s, "date": d, "open": o, "high": o * 1.02, "low": o * 0.995, "close": o * 1.01})
    return pd.DataFrame(rows), pd.DataFrame(nifty)


def test_features_use_only_past_atr():
    d, _ = _daily()
    f = pb.daily_features(d)
    a = f[f["symbol"] == "AAA"]
    assert a["atr_pct"].iloc[:14].isna().all() and a["atr_pct"].iloc[15:].notna().all()


def test_rank_day_only_on_panic_opens_and_most_oversold_first():
    day = pd.DataFrame({"symbol": ["A", "B", "C"], "gap_pct": [-0.6, -2.0, -1.2]})
    assert pb.rank_day(day, -0.2).empty
    picked = pb.rank_day(day, -0.7)
    assert list(picked["symbol"]) == ["B", "C"]


def test_daily_candidates_and_select_respect_the_rule():
    d, n = _daily()
    f = pb.daily_features(d)
    c = pb.daily_candidates(f, pb.nifty_gaps(n))
    t = pb.select(c)
    assert len(t) and (t["nifty_gap"] <= -0.5).all()
    assert t.groupby("date").size().max() <= 2
    s = pb.summary(t)
    assert s["trades"] == len(t) and s["avg_cost_pct"] > 0.15


def test_intraday_candidates_stop_first_and_time_exit():
    d, n = _daily()
    f = pb.daily_features(d)
    ng = pb.nifty_gaps(n)
    day = f[(f["date"].map(ng) <= -0.5) & f["atr_pct"].notna()]["date"].iloc[0]
    bars = {}
    for s in ["AAA", "BBB", "CCC"]:
        o = float(f[(f["symbol"] == s) & (f["date"] == day)]["open"].iloc[0])
        times = pd.date_range(day + pd.Timedelta("9h15min"), day + pd.Timedelta("15h15min"), freq="60min")
        bars[s] = pd.DataFrame({"datetime": times, "open": o, "high": o * 1.01, "low": o * 0.999, "close": o})
    c = pb.candidate_trades(bars, f, ng, stops=(1.0,))
    assert len(c) and (c["exit_by"] == "time exit 15:15").all()
    # now make the first bar crash through any stop
    for s in bars:
        bars[s].loc[0, "low"] = bars[s].loc[0, "open"] * 0.5
    c = pb.candidate_trades(bars, f, ng, stops=(1.0,))
    assert (c["exit_by"] == "stop-loss").all() and (c["net_pct"] < 0).all()


def test_walk_forward_uses_only_earlier_days():
    d, n = _daily(days=120)
    f = pb.daily_features(d)
    c = pb.daily_candidates(f, pb.nifty_gaps(n))
    wf = pb.walk_forward(c, train_days=40, step_days=10, min_train_trades=5)
    assert len(wf.chosen)
    if len(wf.trades):
        first_test = pd.Timestamp(wf.chosen["from"].iloc[0])
        assert wf.trades["date"].min() >= first_test


def test_plan_today_sits_out_on_normal_days_and_sizes_on_signal_days():
    rules = safety.Rules(capital=10_000, risk_per_trade_pct=1.0)
    q = {"AAA": {"open": 99.0, "prev_close": 100.0, "ltp": 99.2}, "BBB": {"open": 97.0, "prev_close": 100.0, "ltp": 97.5}}
    atr = {"AAA": 1.5, "BBB": 2.0}
    calm = pb.plan_today(datetime(2026, 12, 4, 9, 20), q, {"open": 100.1, "prev_close": 100.0}, atr, rules)
    assert calm.tone == "sit" and not calm.picks
    early = pb.plan_today(datetime(2026, 12, 4, 9, 0), q, None, atr, rules)
    assert early.tone == "wait"
    sig = pb.plan_today(datetime(2026, 12, 4, 9, 20), q, {"open": 99.2, "prev_close": 100.0}, atr, rules)
    assert sig.tone == "trade" and sig.picks[0].symbol == "BBB"
    p = sig.picks[0]
    assert p.stop < p.entry and p.loss_at_stop <= rules.risk_per_trade + 1e-6 and p.qty > 0
    late = pb.plan_today(datetime(2026, 12, 4, 10, 30), q, {"open": 99.2, "prev_close": 100.0}, atr, rules)
    assert late.tone == "late"
    stopped = pb.plan_today(datetime(2026, 12, 4, 9, 20), q, {"open": 99.2, "prev_close": 100.0}, atr, rules,
                            loss_today=500)
    assert stopped.tone == "stop"


def test_target_check_is_honest_about_scale():
    s = {"trades": 100, "avg_net_pct": 0.5, "trades_per_month": 4.0, "worst_pct": -4.0, "best_pct": 6.0}
    text = pb.target_check(200, s, 1000, 5)
    assert "₹100 a month" in text and "times bigger" in text
