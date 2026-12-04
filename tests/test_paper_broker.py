from datetime import datetime

import pandas as pd
import pytest

from capstone import paper_broker as pb, safety

RULES = safety.Rules(capital=10_000, risk_per_trade_pct=1.0, daily_loss_limit_pct=2.0, max_trades_per_day=2)
T0 = datetime(2026, 12, 3, 9, 20)


def candles(rows, day="2026-12-03"):
    return pd.DataFrame([{"datetime": pd.Timestamp(f"{day} {t}"), "open": o, "high": h, "low": l, "close": c}
                         for t, o, h, l, c in rows])


def test_leg_charges_match_a_broker_order_screen():
    # INFY intraday buy of 1 share at ~1,171: about ₹0.5 on the buy, ₹0.75 on the sell
    buy = pb.leg_charges("BUY", 1171.0, "MIS")
    sell = pb.leg_charges("SELL", 1171.0, "MIS")
    assert 0.4 < buy["total"] < 0.6
    assert 0.65 < sell["total"] < 0.85
    assert buy["stt"] == 0 and sell["stamp"] == 0 and sell["stt"] > 0


def test_margin_is_one_fifth_for_mis_and_full_for_cnc():
    t = pb.Ticket("INFY", qty=4, product="MIS")
    assert pb.preview(t, 1171.0, 5)["margin"] == pytest.approx(4 * 1171 / 5)
    assert pb.preview(pb.Ticket("INFY", qty=4, product="CNC"), 1171.0, 5)["margin"] == pytest.approx(4 * 1171)


def test_mis_without_stop_loss_is_refused():
    a = pb.new_account(10_000)
    ok, msg = pb.place(a, pb.Ticket("INFY", qty=1), 1171.0, T0, RULES)
    assert not ok and "stop-loss" in msg


def test_loss_at_stop_over_limit_is_refused():
    a = pb.new_account(10_000)
    ok, msg = pb.place(a, pb.Ticket("INFY", qty=20, stoploss=1100.0), 1171.0, T0, RULES)  # ~₹1,400 at risk > ₹100
    assert not ok and "limit" in msg


def test_market_buy_fills_with_slippage_and_bracket_target_exits():
    a = pb.new_account(10_000)
    ok, _ = pb.place(a, pb.Ticket("INFY", qty=4, stoploss=1160.0, target=1190.0), 1171.0, T0, RULES)
    assert ok
    entry = a["orders"][0]
    assert entry["status"] == "COMPLETE" and entry["avg_price"] > 1171.0  # worse than last price
    assert {o["tag"] for o in a["orders"][1:]} == {"stop-loss", "target"}
    c = candles([("09:21", 1172, 1175, 1170, 1174), ("09:40", 1185, 1192, 1184, 1190)])
    msgs = pb.process(a, {"INFY": c}, datetime(2026, 12, 3, 10, 0))
    assert any("Target" in m for m in msgs)
    tags = {o["tag"]: o["status"] for o in a["orders"]}
    assert tags["target"] == "COMPLETE" and tags["stop-loss"] == "CANCELLED"
    rt = pb.round_trips(a)
    assert len(rt) == 1 and rt["exit"].iloc[0] == 1190.0 and rt["net"].iloc[0] < rt["gross"].iloc[0]


def test_stop_fills_first_when_one_candle_touches_both():
    a = pb.new_account(10_000)
    pb.place(a, pb.Ticket("INFY", qty=4, stoploss=1160.0, target=1190.0), 1171.0, T0, RULES)
    c = candles([("09:25", 1170, 1195, 1155, 1180)])
    pb.process(a, {"INFY": c}, datetime(2026, 12, 3, 9, 30))
    assert pb.round_trips(a)["exit_by"].iloc[0] == "stop-loss"


def test_gap_through_stop_fills_at_the_worse_open():
    a = pb.new_account(10_000)
    pb.place(a, pb.Ticket("INFY", qty=4, stoploss=1160.0), 1171.0, T0, RULES)
    pb.process(a, {"INFY": candles([("09:30", 1150, 1152, 1148, 1151)])}, datetime(2026, 12, 3, 9, 31))
    assert pb.round_trips(a)["exit"].iloc[0] < 1150  # open below the stop, minus slippage


def test_limit_buy_waits_for_the_price():
    a = pb.new_account(10_000)
    ok, msg = pb.place(a, pb.Ticket("INFY", qty=2, order_type="LIMIT", price=1165.0, stoploss=1150.0), 1171.0, T0, RULES)
    assert ok and "open" in msg
    pb.process(a, {"INFY": candles([("09:21", 1170, 1172, 1166, 1168)])}, datetime(2026, 12, 3, 9, 22))
    assert a["orders"][0]["status"] == "OPEN"
    pb.process(a, {"INFY": candles([("09:21", 1170, 1172, 1166, 1168), ("09:22", 1167, 1168, 1164, 1165)])},
               datetime(2026, 12, 3, 9, 23))
    assert a["orders"][0]["status"] == "COMPLETE" and a["orders"][0]["avg_price"] == 1165.0


def test_mis_is_squared_off_at_1520():
    a = pb.new_account(10_000)
    pb.place(a, pb.Ticket("INFY", qty=4, stoploss=1150.0), 1171.0, T0, RULES)
    c = candles([("10:00", 1172, 1175, 1170, 1174), ("15:20", 1180, 1181, 1179, 1180)])
    msgs = pb.process(a, {"INFY": c}, datetime(2026, 12, 3, 15, 25))
    assert any("square-off" in m for m in msgs)
    assert pb.positions(a)["qty"].iloc[0] == 0
    assert pb.round_trips(a)["exit_by"].iloc[0] == "square-off 15:20"


def test_daily_trade_count_and_cnc_short_rules():
    a = pb.new_account(100_000)
    rules = safety.Rules(capital=100_000, max_trades_per_day=2)
    for sym in ("INFY", "TCS"):
        assert pb.place(a, pb.Ticket(sym, qty=1, stoploss=1150.0), 1171.0, T0, rules)[0]
    ok, msg = pb.place(a, pb.Ticket("SBIN", qty=1, stoploss=1150.0), 1171.0, T0, rules)
    assert not ok and "Trades today" in msg
    ok, msg = pb.place(pb.new_account(100_000), pb.Ticket("INFY", side="SELL", qty=1, product="CNC"), 1171.0, T0, rules)
    assert not ok and "Short selling" in msg


def test_after_hours_order_fills_at_next_session_open():
    a = pb.new_account(10_000)
    evening = datetime(2026, 12, 3, 19, 0)
    ok, msg = pb.place(a, pb.Ticket("INFY", qty=2, stoploss=1150.0), 1171.0, evening, RULES)
    assert ok and "next session" in msg and a["orders"][0]["status"] == "AMO"
    nxt = candles([("09:15", 1175, 1176, 1173, 1174)], day="2026-12-04")
    pb.process(a, {"INFY": nxt}, datetime(2026, 12, 4, 9, 17))
    assert a["orders"][0]["status"] == "COMPLETE" and a["orders"][0]["avg_price"] >= 1175


def test_account_round_trips_through_json():
    a = pb.new_account(10_000)
    pb.place(a, pb.Ticket("INFY", qty=4, stoploss=1160.0, plan=True), 1171.0, T0, RULES)
    b = pb.from_json(pb.to_json(a))
    assert b["orders"][0]["plan"] is True and len(b["fills"]) == 1
    f = pb.funds(b, {"INFY": 1171.0})
    assert f["used_margin"] > 0 and f["available"] < 10_000
