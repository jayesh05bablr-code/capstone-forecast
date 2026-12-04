"""Paper broker: a practice account that takes the same orders as a real NSE equity order screen and fills
them at real market prices, with charges, margin, stop-loss/target exits and the 15:20 intraday square-off.

Nothing here ever sends an order anywhere. Pure Python/pandas (no Streamlit), tested in tests/test_paper_broker.py.
The page is capstone/ui/tab_paper.py.

Order fields (what an order screen asks for):
* side BUY / SELL, quantity, product MIS (intraday, margin, closed the same day) or CNC (delivery, full
  payment, no short selling), order type MARKET / LIMIT / SL (stop-limit) / SL-M (stop-market), price,
  trigger price, and optional stop-loss and target that become two linked exit orders once the entry fills
  (when one fills, the other is cancelled).

How fills are simulated (never better than the market allowed):
* MARKET: the latest real price, made worse by half the bid-ask spread plus slippage (costs.py rates).
* LIMIT: fills only once a real 1-minute candle trades at or through the limit (a buy at the lower of the
  limit and that candle's open).
* SL / SL-M: triggers once a candle trades at the trigger; SL-M then fills at the trigger (or the candle's
  open if it opened beyond it) with slippage; SL becomes a limit order at its price.
* If a candle touches both the stop and the target of a position, the stop is assumed to fill first.
* MIS positions still open at 15:20 are squared off at that minute's price, like a broker's auto square-off.
* Orders placed when the market is shut are kept as after-market orders (AMO) and fill on the next session.

Charges per leg follow costs.py (equity intraday or delivery profile): brokerage, STT, exchange
transaction charges, SEBI fee, GST and stamp duty (and DP charge on a delivery sell). They are estimates.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from . import costs, safety

TICK = 0.05
MIS_LEVERAGE_MAX = 5.0          # NSE intraday margin for large caps is about 20% of the value (5x)
SQUARE_OFF = time(15, 20)
OPEN, CLOSE = time(9, 15), time(15, 30)
PRODUCTS = ("MIS", "CNC")
ORDER_TYPES = ("MARKET", "LIMIT", "SL", "SL-M")
LIVE = ("OPEN", "TRIGGER PENDING", "AMO")
PROFILE = {"MIS": costs.CostAssumptions(instrument="equity_intraday"),
           "CNC": costs.CostAssumptions(instrument="equity_delivery")}


def to_tick(x: float, up: bool | None = None) -> float:
    f = math.ceil if up else math.floor if up is False else round
    return round(f(x / TICK - (1e-9 if up else -1e-9 if up is False else 0)) * TICK, 2)


# --- Charges and margin ------------------------------------------------------------------------------

def leg_charges(side: str, value: float, product: str = "MIS") -> dict[str, float]:
    """Charges for ONE leg (a buy or a sell) of `value` rupees, itemised like a broker's order screen."""
    a = PROFILE[product].resolved()
    if value <= 0:
        return {k: 0.0 for k in ("brokerage", "stt", "exchange", "sebi", "gst", "stamp", "dp", "total")}
    brokerage = min(a.brokerage_pct * value, a.brokerage_cap) if a.brokerage_cap > 0 else a.brokerage_pct * value
    brokerage += a.brokerage_flat
    exchange, sebi = a.exchange_txn * value, a.sebi_fee * value
    gst = a.gst * (brokerage + exchange + sebi)
    stt = (a.stt_buy if side == "BUY" else a.stt_sell) * value
    stamp = a.stamp_buy * value if side == "BUY" else 0.0
    dp = a.dp_charge_per_sell * (1 + a.gst) if side == "SELL" and product == "CNC" and a.dp_charge_per_sell else 0.0
    out = {"brokerage": brokerage, "stt": stt, "exchange": exchange, "sebi": sebi, "gst": gst, "stamp": stamp, "dp": dp}
    out["total"] = sum(out.values())
    return out


def slip(product: str = "MIS") -> float:
    """Fraction a market fill is worse than the last price: half the spread plus slippage."""
    a = PROFILE[product]
    return a.half_spread + a.slippage


def margin_rate(product: str, leverage: float) -> float:
    if product == "CNC":
        return 1.0
    return 1.0 / min(max(leverage, 1.0), MIS_LEVERAGE_MAX)


# --- Account state ------------------------------------------------------------------------------------

def new_account(funds: float = 10_000.0, leverage: float = MIS_LEVERAGE_MAX) -> dict:
    return {"version": 1, "funds": float(funds), "leverage": float(leverage), "orders": [], "fills": [],
            "processed_to": None}


def to_json(acct: dict) -> str:
    return json.dumps(acct, default=str, indent=1)


def from_json(text: str) -> dict:
    a = json.loads(text)
    if not isinstance(a, dict) or "orders" not in a or "fills" not in a:
        raise ValueError("Not a Pulse8 paper account file")
    a.setdefault("leverage", MIS_LEVERAGE_MAX)
    a.setdefault("processed_to", None)
    return a


def _ts(x) -> pd.Timestamp:
    return pd.Timestamp(x)


def _next_id(acct: dict) -> int:
    return max([o["id"] for o in acct["orders"]], default=0) + 1


def market_hours(now: datetime, trading_day: bool = True) -> bool:
    return trading_day and OPEN <= now.time() < SQUARE_OFF


# --- Positions and funds -----------------------------------------------------------------------------

def positions(acct: dict, ltp: dict[str, float] | None = None) -> pd.DataFrame:
    """One row per symbol and product: net quantity, average price, realised and unrealised P&L, charges."""
    cols = ["symbol", "product", "qty", "avg", "ltp", "buy_qty", "sell_qty", "realised", "unrealised", "charges",
            "net_pnl", "opened"]
    if not acct["fills"]:
        return pd.DataFrame(columns=cols)
    ltp = ltp or {}
    rows = []
    f = pd.DataFrame(acct["fills"]).sort_values(["time", "id"])
    for (sym, prod), g in f.groupby(["symbol", "product"], sort=False):
        qty, avg, realised = 0, 0.0, 0.0
        for r in g.itertuples():
            signed = r.qty if r.side == "BUY" else -r.qty
            if qty == 0 or np.sign(qty) == np.sign(signed):          # opening or adding
                avg = (avg * abs(qty) + r.price * abs(signed)) / (abs(qty) + abs(signed))
                qty += signed
            else:                                                    # reducing / closing / flipping
                closed = min(abs(qty), abs(signed))
                realised += closed * (r.price - avg) * np.sign(qty)
                qty += signed
                if qty == 0:
                    avg = 0.0
                elif np.sign(qty) == np.sign(signed):                # flipped through zero
                    avg = r.price
        last = ltp.get(sym, float(g["price"].iloc[-1]))
        unreal = qty * (last - avg) if qty else 0.0
        ch = float(g["charges"].sum())
        rows.append({"symbol": sym, "product": prod, "qty": int(qty), "avg": round(avg, 2), "ltp": last,
                     "buy_qty": int(g.loc[g["side"] == "BUY", "qty"].sum()), "sell_qty": int(g.loc[g["side"] == "SELL", "qty"].sum()),
                     "realised": realised, "unrealised": unreal, "charges": ch, "net_pnl": realised + unreal - ch,
                     "opened": str(g["time"].iloc[0])})
    return pd.DataFrame(rows, columns=cols)


def funds(acct: dict, ltp: dict[str, float] | None = None) -> dict:
    """Opening funds, P&L so far, margin in use and what is left to trade with."""
    pos = positions(acct, ltp)
    lev = acct.get("leverage", MIS_LEVERAGE_MAX)
    realised = float(pos["realised"].sum() - pos["charges"].sum()) if len(pos) else 0.0
    unreal = float(pos["unrealised"].sum()) if len(pos) else 0.0
    used = float(sum(abs(r.qty) * r.avg * margin_rate(r.product, lev) for r in pos.itertuples())) if len(pos) else 0.0
    pending = sum(o["qty"] * (o.get("price") or o.get("trigger") or o.get("ref_price") or 0) * margin_rate(o["product"], lev)
                  for o in acct["orders"] if o["status"] in LIVE and o.get("tag") == "entry")
    equity = acct["funds"] + realised + unreal
    return {"opening": acct["funds"], "realised": realised, "unrealised": unreal, "equity": equity,
            "used_margin": used, "pending_margin": pending, "available": equity - used - pending}


def day_stats(acct: dict, day: date, ltp: dict[str, float] | None = None) -> dict:
    """Entries made, net result of closed trades and open risk for one day (for the daily limits)."""
    entries = [o for o in acct["orders"] if o.get("tag") == "entry" and _ts(o["time"]).date() == day
               and o["status"] not in ("CANCELLED", "REJECTED")]
    rt = round_trips(acct)
    closed = rt[pd.to_datetime(rt["exit_time"]).dt.date == day] if len(rt) else rt
    realised = float(closed["net"].sum()) if len(closed) else 0.0
    return {"entries": len(entries), "realised_net": realised + 0.0, "loss": max(-realised, 0.0) + 0.0}


def round_trips(acct: dict) -> pd.DataFrame:
    """Completed trades (entry and its exit) with gross, charges and net in rupees. One row per entry order."""
    cols = ["entry_id", "symbol", "product", "side", "qty", "entry_time", "entry", "exit_time", "exit", "exit_by",
            "gross", "charges", "net", "plan"]
    if not acct["fills"]:
        return pd.DataFrame(columns=cols)
    fills = pd.DataFrame(acct["fills"])
    orders = {o["id"]: o for o in acct["orders"]}
    rows = []
    for o in acct["orders"]:
        if o.get("tag") != "entry" or o["status"] != "COMPLETE":
            continue
        ef = fills[fills["order_id"] == o["id"]]
        exits = [x for x in acct["orders"] if x.get("parent") == o["id"] and x["status"] == "COMPLETE"]
        if ef.empty or not exits:
            continue
        xf = fills[fills["order_id"].isin([x["id"] for x in exits])]
        q = int(xf["qty"].sum())
        if q < int(ef["qty"].sum()):
            continue  # still partly open
        entry = float((ef["price"] * ef["qty"]).sum() / ef["qty"].sum())
        exit_ = float((xf["price"] * xf["qty"]).sum() / q)
        sign = 1 if o["side"] == "BUY" else -1
        gross = sign * (exit_ - entry) * q
        ch = float(ef["charges"].sum() + xf["charges"].sum())
        last = max(exits, key=lambda x: _ts(x.get("fill_time") or x["time"]))
        rows.append({"entry_id": o["id"], "symbol": o["symbol"], "product": o["product"], "side": o["side"], "qty": q,
                     "entry_time": str(ef["time"].iloc[0]), "entry": round(entry, 2), "exit_time": str(xf["time"].max()),
                     "exit": round(exit_, 2), "exit_by": orders[last["id"]].get("tag", ""), "gross": round(gross, 2),
                     "charges": round(ch, 2), "net": round(gross - ch, 2), "plan": bool(o.get("plan"))})
    return pd.DataFrame(rows, columns=cols)


def record(acct: dict) -> dict:
    """The practice record: trades, wins, net after charges, charges paid, worst run, and on-plan vs off-plan."""
    rt = round_trips(acct)
    if rt.empty:
        return {"trades": 0, "net": 0.0, "charges": 0.0, "wins": 0, "ready": False}
    net = rt["net"]
    eq = net.cumsum()
    on, off = rt[rt["plan"]], rt[~rt["plan"]]
    return {"trades": len(rt), "wins": int((net > 0).sum()), "win_rate_pct": float((net > 0).mean() * 100),
            "net": float(net.sum()), "charges": float(rt["charges"].sum()), "gross": float(rt["gross"].sum()),
            "avg_net": float(net.mean()), "worst": float(net.min()), "best": float(net.max()),
            "max_drawdown": float((eq - eq.cummax().clip(lower=0)).min()),
            "plan_trades": len(on), "plan_net": float(on["net"].sum()) if len(on) else 0.0,
            "off_plan_trades": len(off), "off_plan_net": float(off["net"].sum()) if len(off) else 0.0,
            "ready": len(rt) >= safety.PAPER_TRADES_TO_GRADUATE and float(net.sum()) > 0}


# --- Order entry -------------------------------------------------------------------------------------

@dataclass
class Ticket:
    symbol: str
    side: str = "BUY"
    qty: int = 1
    product: str = "MIS"
    order_type: str = "MARKET"
    price: float | None = None      # LIMIT and SL
    trigger: float | None = None    # SL and SL-M
    stoploss: float | None = None   # exit price for the attached stop-loss (absolute)
    target: float | None = None     # exit price for the attached target (absolute)
    plan: bool = False              # placed from today's playbook pick


def ticket_value(t: Ticket, ltp: float) -> float:
    ref = t.price if t.order_type in ("LIMIT", "SL") and t.price else t.trigger if t.order_type == "SL-M" and t.trigger else ltp
    return t.qty * float(ref)


def preview(t: Ticket, ltp: float, leverage: float = MIS_LEVERAGE_MAX) -> dict:
    """What the order screen shows before you press Buy/Sell: value, margin, charges for this leg and the
    round trip, and the move needed just to break even."""
    value = ticket_value(t, ltp)
    other = "SELL" if t.side == "BUY" else "BUY"
    this_leg = leg_charges(t.side, value, t.product)
    exit_leg = leg_charges(other, value, t.product)
    a = PROFILE[t.product]
    hidden = (a.half_spread + a.slippage) * 2 * value
    rt = this_leg["total"] + exit_leg["total"]
    out = {"value": value, "margin": value * margin_rate(t.product, leverage), "charges_leg": this_leg,
           "charges_exit": exit_leg, "charges_round_trip": rt, "spread_slippage": hidden,
           "breakeven_pct": (rt + hidden) / value * 100 if value else float("nan")}
    if t.stoploss:
        move = (ltp - t.stoploss) if t.side == "BUY" else (t.stoploss - ltp)
        out["loss_at_stop"] = t.qty * move + rt + hidden
    if t.target:
        move = (t.target - ltp) if t.side == "BUY" else (ltp - t.target)
        out["profit_at_target"] = t.qty * move - rt - hidden
    if t.stoploss and t.target:
        risk = (ltp - t.stoploss) if t.side == "BUY" else (t.stoploss - ltp)
        rew = (t.target - ltp) if t.side == "BUY" else (ltp - t.target)
        out["reward_risk"] = rew / risk if risk > 0 else float("nan")
    return out


@dataclass
class Check:
    ok: bool
    text: str
    blocking: bool = True


def checks(acct: dict, t: Ticket, ltp: float, rules: safety.Rules, now: datetime, trading_day: bool = True,
           ltps: dict[str, float] | None = None) -> list[Check]:
    """Everything checked before an entry order is accepted. Blocking failures stop the order; the rest warn.

    These keep the beginner-safety limits from the safety page: a stop-loss on every intraday trade, a loss at
    the stop within the risk per trade, the daily loss limit, the daily trade count, and no buying beyond funds.
    """
    out: list[Check] = []
    lev = acct.get("leverage", MIS_LEVERAGE_MAX)
    out.append(Check(t.qty > 0, "Quantity is at least 1 share"))
    if t.product == "CNC" and t.side == "SELL":
        held = positions(acct, ltps)
        h = held[(held["symbol"] == t.symbol) & (held["product"] == "CNC")]["qty"].sum() if len(held) else 0
        out.append(Check(h >= t.qty, f"Delivery (CNC) sell needs shares you hold ({int(h)} held). Short selling is "
                                     "only possible intraday (MIS)."))
    if t.order_type in ("LIMIT", "SL"):
        out.append(Check(bool(t.price and t.price > 0), "A limit price is set"))
    if t.order_type in ("SL", "SL-M"):
        ok = bool(t.trigger and t.trigger > 0)
        if ok:
            ok = t.trigger >= ltp if t.side == "BUY" else t.trigger <= ltp
        out.append(Check(ok, "The trigger is on the right side of the price (above it for a buy stop, below for a "
                             "sell stop)"))
    p = preview(t, ltp, lev)
    f = funds(acct, ltps)
    out.append(Check(p["margin"] <= f["available"] + 1e-6,
                     f"Margin ₹{p['margin']:,.2f} fits your available funds ₹{f['available']:,.2f}"))
    if t.product == "MIS":
        if not t.stoploss:
            out.append(Check(False, "An intraday trade has a stop-loss. Pulse8 does not let a beginner trade without one."))
        else:
            right = t.stoploss < ltp if t.side == "BUY" else t.stoploss > ltp
            out.append(Check(right, "The stop-loss is on the losing side of the price"))
            if right:
                out.append(Check(p["loss_at_stop"] <= rules.risk_per_trade + 1,
                                 f"Loss if the stop is hit, charges included: ₹{p['loss_at_stop']:,.0f} "
                                 f"(your limit ₹{rules.risk_per_trade:,.0f} per trade)"))
    ds = day_stats(acct, now.date(), ltps)
    out.append(Check(ds["entries"] < rules.max_trades_per_day,
                     f"Trades today: {ds['entries']} of {rules.max_trades_per_day}"))
    open_risk = sum(o.get("planned_risk", 0) for o in acct["orders"] if o.get("tag") == "entry"
                    and _ts(o["time"]).date() == now.date() and o["status"] in LIVE + ("COMPLETE",)
                    and not _closed(acct, o["id"]))
    new_risk = p.get("loss_at_stop", 0.0)
    out.append(Check(ds["loss"] + open_risk + new_risk <= rules.daily_loss_limit + 1,
                     f"Today's losses ₹{ds['loss']:,.0f} + open risk ₹{open_risk:,.0f} + this trade ₹{new_risk:,.0f} "
                     f"stay within your daily loss limit ₹{rules.daily_loss_limit:,.0f}"))
    if t.stoploss and t.target and p.get("profit_at_target", 1) <= 0:
        out.append(Check(False, "The target is too close: after charges it would still lose money", blocking=False))
    if t.product == "MIS" and lev > 1:
        out.append(Check(True, f"Uses {lev:g}x intraday margin: a 1% move is a {lev:g}% move on the margin you put up. "
                               "Your size above comes from the stop, not from the margin on offer.", blocking=False))
    if not market_hours(now, trading_day):
        out.append(Check(True, "Market is shut: this becomes an after-market order and fills at the next session's "
                               "real prices.", blocking=False))
    if not t.plan:
        out.append(Check(True, "Not part of today's playbook. Allowed on paper; your record shows on-plan and "
                               "off-plan trades separately.", blocking=False))
    return out


def _closed(acct: dict, entry_id: int) -> bool:
    rt = round_trips(acct)
    return bool(len(rt)) and entry_id in set(rt["entry_id"])


def place(acct: dict, t: Ticket, ltp: float, now: datetime, rules: safety.Rules, trading_day: bool = True,
          ltps: dict[str, float] | None = None) -> tuple[bool, str]:
    """Validate and accept an entry order. A MARKET order during market hours fills at once at `ltp`."""
    cs = checks(acct, t, ltp, rules, now, trading_day, ltps)
    bad = [c.text for c in cs if c.blocking and not c.ok]
    if bad:
        return False, "Order not placed: " + "; ".join(bad)
    p = preview(t, ltp, acct.get("leverage", MIS_LEVERAGE_MAX))
    live = market_hours(now, trading_day)
    o = {"id": _next_id(acct), "time": now.isoformat(timespec="seconds"), "symbol": t.symbol, "side": t.side,
         "qty": int(t.qty), "product": t.product, "order_type": t.order_type,
         "price": to_tick(t.price) if t.price else None, "trigger": to_tick(t.trigger) if t.trigger else None,
         "stoploss": to_tick(t.stoploss) if t.stoploss else None, "target": to_tick(t.target) if t.target else None,
         "status": "OPEN" if live else "AMO", "tag": "entry", "parent": None, "plan": bool(t.plan),
         "ref_price": float(ltp), "planned_risk": float(p.get("loss_at_stop", 0.0)), "fill_time": None,
         "avg_price": None, "message": ""}
    if live and t.order_type in ("SL", "SL-M"):
        o["status"] = "TRIGGER PENDING"
    acct["orders"].append(o)
    if live:
        _try_fill_now(acct, o, ltp, now)
    word = {"COMPLETE": "filled", "OPEN": "open", "TRIGGER PENDING": "waiting for its trigger",
            "AMO": "queued for the next session"}[o["status"]]
    msg = f"Order #{o['id']} {t.side} {t.qty} {t.symbol} {t.product} {t.order_type}: {word}"
    if o["status"] == "COMPLETE":
        msg += f" at ₹{o['avg_price']:,.2f}"
    return True, msg


def exit_position(acct: dict, symbol: str, product: str, ltp: float, now: datetime, reason: str = "manual exit",
                  trading_day: bool = True) -> tuple[bool, str]:
    """Close an open position at market (cancels its stop-loss and target orders)."""
    pos = positions(acct, {symbol: ltp})
    row = pos[(pos["symbol"] == symbol) & (pos["product"] == product)]
    if row.empty or int(row["qty"].iloc[0]) == 0:
        return False, f"No open {product} position in {symbol}."
    qty = int(row["qty"].iloc[0])
    parent = _open_entry(acct, symbol, product)
    for x in acct["orders"]:
        if x.get("parent") == parent and x["status"] in LIVE:
            x["status"], x["message"] = "CANCELLED", "cancelled: position exited"
    o = _exit_order(acct, symbol, product, "SELL" if qty > 0 else "BUY", abs(qty), "MARKET", None, None, parent, reason, now)
    if market_hours(now, trading_day):
        _fill(acct, o, _market_px(o["side"], ltp, product), now)
        return True, f"Exited {symbol} at ₹{o['avg_price']:,.2f}"
    o["status"] = "AMO"
    return True, f"Market is shut: exit for {symbol} queued for the next session"


def cancel(acct: dict, order_id: int) -> tuple[bool, str]:
    for o in acct["orders"]:
        if o["id"] == order_id and o["status"] in LIVE:
            o["status"], o["message"] = "CANCELLED", "cancelled by you"
            for x in acct["orders"]:
                if x.get("parent") == order_id and x["status"] in LIVE:
                    x["status"], x["message"] = "CANCELLED", "cancelled with its entry"
            return True, f"Order #{order_id} cancelled"
    return False, f"Order #{order_id} is not open"


def _open_entry(acct: dict, symbol: str, product: str) -> int | None:
    done = set(round_trips(acct)["entry_id"]) if acct["fills"] else set()
    ids = [o["id"] for o in acct["orders"] if o.get("tag") == "entry" and o["symbol"] == symbol
           and o["product"] == product and o["status"] == "COMPLETE" and o["id"] not in done]
    return ids[-1] if ids else None


def _exit_order(acct, symbol, product, side, qty, otype, price, trigger, parent, tag, now) -> dict:
    o = {"id": _next_id(acct), "time": pd.Timestamp(now).isoformat(timespec="seconds"), "symbol": symbol, "side": side,
         "qty": int(qty), "product": product, "order_type": otype, "price": price, "trigger": trigger,
         "stoploss": None, "target": None, "status": "TRIGGER PENDING" if otype in ("SL", "SL-M") else "OPEN",
         "tag": tag, "parent": parent, "plan": False, "ref_price": None, "planned_risk": 0.0, "fill_time": None,
         "avg_price": None, "message": ""}
    acct["orders"].append(o)
    return o


def _market_px(side: str, px: float, product: str) -> float:
    s = slip(product)
    return to_tick(px * (1 + s), up=True) if side == "BUY" else to_tick(px * (1 - s), up=False)


def _fill(acct: dict, o: dict, px: float, when) -> None:
    when = pd.Timestamp(when)
    ch = leg_charges(o["side"], px * o["qty"], o["product"])
    acct["fills"].append({"id": len(acct["fills"]) + 1, "order_id": o["id"], "time": when.isoformat(timespec="seconds"),
                          "symbol": o["symbol"], "side": o["side"], "qty": o["qty"], "price": round(px, 2),
                          "product": o["product"], "charges": round(ch["total"], 4), "tag": o.get("tag", "")})
    o["status"], o["avg_price"], o["fill_time"] = "COMPLETE", round(px, 2), when.isoformat(timespec="seconds")
    if o.get("tag") == "entry":
        exit_side = "SELL" if o["side"] == "BUY" else "BUY"
        if o.get("stoploss"):
            _exit_order(acct, o["symbol"], o["product"], exit_side, o["qty"], "SL-M", None, o["stoploss"], o["id"],
                        "stop-loss", when)
        if o.get("target"):
            _exit_order(acct, o["symbol"], o["product"], exit_side, o["qty"], "LIMIT", o["target"], None, o["id"],
                        "target", when)
    elif o.get("parent"):  # one exit filled: cancel its sibling (one-cancels-other)
        for x in acct["orders"]:
            if x.get("parent") == o["parent"] and x["id"] != o["id"] and x["status"] in LIVE:
                x["status"], x["message"] = "CANCELLED", f"cancelled: {o.get('tag', 'exit')} filled"


def _try_fill_now(acct: dict, o: dict, ltp: float, now) -> None:
    """At placement: a market order fills at the last price; a marketable limit fills at once."""
    if o["order_type"] == "MARKET":
        _fill(acct, o, _market_px(o["side"], ltp, o["product"]), now)
    elif o["order_type"] == "LIMIT":
        if o["side"] == "BUY" and ltp <= o["price"]:
            _fill(acct, o, min(o["price"], _market_px("BUY", ltp, o["product"])), now)
        elif o["side"] == "SELL" and ltp >= o["price"]:
            _fill(acct, o, max(o["price"], _market_px("SELL", ltp, o["product"])), now)


# --- Matching against real candles ------------------------------------------------------------------

def _bar_fill(o: dict, bar, first: bool) -> float | None:
    """Fill price for a live order on one 1-minute candle, or None. first: the first candle after placement."""
    side, op, hi, lo = o["side"], float(bar.open), float(bar.high), float(bar.low)
    t = o["order_type"]
    if t == "MARKET":
        return _market_px(side, op, o["product"])
    if t == "LIMIT":
        lim = o["price"]
        if side == "BUY" and lo <= lim:
            return min(lim, op)
        if side == "SELL" and hi >= lim:
            return max(lim, op)
        return None
    trig = o["trigger"]
    hit = (hi >= trig) if side == "BUY" else (lo <= trig)
    if not hit:
        return None
    if t == "SL-M":
        base = max(trig, op) if side == "BUY" else min(trig, op)
        return _market_px(side, base, o["product"])
    o["order_type"], o["status"] = "LIMIT", "OPEN"   # SL: becomes a limit order at its price once triggered
    return _bar_fill(o, bar, first)


def process(acct: dict, candles: dict[str, pd.DataFrame], now: datetime, last_px: dict[str, float] | None = None,
            trading_day: bool = True) -> list[str]:
    """Walk real 1-minute candles printed after each live order and fill what the market reached.

    Then squares off intraday positions at 15:20 (or, for a past day with no candles, at the last known price).
    Returns plain messages describing what happened. Safe to call on every page refresh.
    """
    msgs: list[str] = []
    now = pd.Timestamp(now)
    for sym in sorted({o["symbol"] for o in acct["orders"] if o["status"] in LIVE}):
        c = candles.get(sym)
        if c is None or c.empty:
            continue
        c = c.copy()
        c["datetime"] = pd.to_datetime(c["datetime"])
        c = c[(c["datetime"].dt.time >= OPEN) & (c["datetime"].dt.time < CLOSE) & (c["datetime"] <= now)].sort_values("datetime")
        for bar in c.itertuples():
            bt = pd.Timestamp(bar.datetime)
            # stop orders first: a candle that touches both stop and target fills the stop
            live = sorted([o for o in acct["orders"] if o["symbol"] == sym and o["status"] in LIVE],
                          key=lambda o: (o["order_type"] not in ("SL-M", "SL"), o["id"]))
            for o in live:
                if o["status"] not in LIVE:
                    continue  # cancelled by a sibling's fill on this candle
                placed = _ts(o["time"])
                if bt <= placed.floor("min"):
                    continue
                if o["status"] == "AMO" and bt.time() < OPEN:
                    continue
                if o["product"] == "MIS" and bt.time() >= SQUARE_OFF:
                    continue
                if o.get("parent") and not _parent_filled(acct, o["parent"]):
                    continue
                px = _bar_fill(o, bar, first=True)
                if px is not None:
                    _fill(acct, o, px, bt)
                    msgs.append(f"{o['tag'].capitalize()}: {o['side']} {o['qty']} {sym} filled at ₹{px:,.2f} ({bt:%H:%M})")
    msgs += square_off(acct, candles, now, last_px or {}, trading_day)
    # day orders that never filled expire after their session
    for o in acct["orders"]:
        if o["status"] in ("OPEN", "TRIGGER PENDING") and o.get("tag") == "entry" and _ts(o["time"]).date() < now.date():
            o["status"], o["message"] = "CANCELLED", "expired: day order not filled"
    acct["processed_to"] = now.isoformat(timespec="seconds")
    return msgs


def _parent_filled(acct: dict, pid: int) -> bool:
    return any(o["id"] == pid and o["status"] == "COMPLETE" for o in acct["orders"])


def square_off(acct: dict, candles: dict[str, pd.DataFrame], now, last_px: dict[str, float],
               trading_day: bool = True) -> list[str]:
    """Close MIS positions still open at 15:20 of their day, like a broker's auto square-off."""
    msgs = []
    now = pd.Timestamp(now)
    pos = positions(acct, last_px)
    for r in pos[(pos["product"] == "MIS") & (pos["qty"] != 0)].itertuples() if len(pos) else []:
        day = _ts(r.opened).date()
        due = pd.Timestamp.combine(day, SQUARE_OFF)
        if now < due:
            continue
        c = candles.get(r.symbol)
        px, when = None, due
        if c is not None and len(c):
            cc = c.assign(datetime=pd.to_datetime(c["datetime"]))
            at = cc[(cc["datetime"] >= due) & (cc["datetime"].dt.date == day)].sort_values("datetime")
            before = cc[(cc["datetime"] < due) & (cc["datetime"].dt.date == day)].sort_values("datetime")
            if len(at):
                px = float(at["open"].iloc[0])
            elif len(before):
                px, when = float(before["close"].iloc[-1]), pd.Timestamp(before["datetime"].iloc[-1])
        if px is None:
            px = last_px.get(r.symbol) if day == now.date() else None
        if px is None:
            px = float(r.avg)  # no price at all for that day: flat at cost, flagged
            note = " (no price data for that day: closed at its entry price)"
        else:
            note = ""
        parent = _open_entry(acct, r.symbol, "MIS")
        for x in acct["orders"]:
            if x.get("parent") == parent and x["status"] in LIVE:
                x["status"], x["message"] = "CANCELLED", "cancelled: auto square-off"
        side = "SELL" if r.qty > 0 else "BUY"
        o = _exit_order(acct, r.symbol, "MIS", side, abs(int(r.qty)), "MARKET", None, None, parent, "square-off 15:20", when)
        _fill(acct, o, _market_px(side, px, "MIS"), when)
        msgs.append(f"Auto square-off: {side} {abs(int(r.qty))} {r.symbol} at ₹{o['avg_price']:,.2f}{note}")
    return msgs


def orders_table(acct: dict) -> pd.DataFrame:
    cols = ["id", "time", "symbol", "side", "qty", "product", "order_type", "price", "trigger", "status", "avg_price",
            "tag", "parent", "message"]
    if not acct["orders"]:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(acct["orders"])[cols].sort_values("id", ascending=False)


def equity_curve(acct: dict) -> pd.DataFrame:
    rt = round_trips(acct)
    if rt.empty:
        return pd.DataFrame(columns=["exit_time", "balance"])
    rt = rt.sort_values("exit_time")
    return pd.DataFrame({"exit_time": pd.to_datetime(rt["exit_time"]), "balance": acct["funds"] + rt["net"].cumsum()})
