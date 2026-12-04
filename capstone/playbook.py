"""Morning playbook: the one opening rule Pulse8's tests found that still made money after full charges.

Pure pandas/numpy (no Streamlit), tested in tests/test_playbook.py. The page is capstone/ui/tab_paper.py and the
research write-up with every number is PLAYBOOK_RESULTS.md.

THE RULE ("panic-open rebound", buy only)
-----------------------------------------
* Trade only on days when the NIFTY 50 opens at least 0.5% below yesterday's close (a "panic open").
  On every other day: sit out. That is about 3 days a month; most days are no-trade days.
* On a panic open, buy the 2 NIFTY 50 stocks that opened furthest below their own previous close
  (and further down than the index itself), as soon as possible after 09:15 and no later than 09:30.
* Stop-loss: 1 x the stock's average daily range (ATR, last 14 sessions) below the entry.
* No target: exit at 15:15 (intraday MIS positions are squared off around 15:20 anyway).
* Size from the loss you accept at the stop (see safety.Rules), never from how much margin the broker offers.

WHY THIS RULE (published research it rests on)
----------------------------------------------
* Overnight vs intraday "tug of war": prices that move overnight tend to partly reverse during the day
  (Lou, Polk and Skouras, Journal of Financial Economics 2019; Berkman, Koch, Tuttle and Zhang, JFQA 2012,
  "Paying attention: overnight returns and the hidden cost of buying at the open").
* Short-term overreaction and reversal (Jegadeesh 1990; Lehmann 1990): the stocks hit hardest in a
  market-wide sell-off tend to bounce most when the selling pressure eases.
* Opening-range breakout on "stocks in play" (Zarattini, Barbon and Aziz 2024) and intraday momentum
  (Gao, Han, Li and Zhou, JFE 2018) were tested too. On NSE large caps they did NOT beat the ~0.2% cost of an
  intraday round trip (see PLAYBOOK_RESULTS.md and SCALPING_RESULTS.md), so they are not used.

HOW THE BACKTEST AVOIDS FOOLING ITSELF
--------------------------------------
* Every decision uses only what is known at 09:15: yesterday's close, the 14-day ATR up to yesterday,
  and the opening prices. Entry is the first traded price of the day (or a later bar's open).
* Exits walk forward through intraday bars. If one bar touches both the stop and the exit time, the stop
  is assumed first; a bar that opens beyond the stop exits at that open (worse than the stop).
* Costs: costs.round_trip with the equity-intraday profile (brokerage, STT, exchange, SEBI, GST, stamp duty)
  plus half the bid-ask spread and slippage on both legs.
* Walk-forward: the settings are picked each month using only the previous ~year of trades, then traded
  on the next month. The fixed default rule is reported too.
* Known weaknesses, stated on the page: the stock list is today's NIFTY 50 (survivorship bias: stocks
  that fell out of the index are missing, which flatters buying dips), signal days are few (about 60 in
  two years), and the rule needs volatile markets; it can stop working at any time.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np
import pandas as pd

from . import costs, safety

INTRADAY = costs.CostAssumptions(instrument="equity_intraday")
NIFTY = "NIFTY 50"
OPEN_MIN = 9 * 60 + 15
BAD_OPEN = 0.03        # intraday first price this far from the daily open = split/adjustment mismatch: skip
MIN_TRADES = 30        # trades needed before a record counts as evidence
NOTIONAL = 5_000.0     # ₹ per trade used for cost % in the tests (₹1,000 of margin at 5x)


@dataclass(frozen=True)
class Params:
    nifty_gap: float = 0.5           # NIFTY 50 must open at least this % down
    rel_gap: float = 0.0             # the stock must open at least this many % points below NIFTY's gap
    picks: int = 2                   # stocks bought on a signal day
    stop_atr: float | None = 1.0     # stop = entry - stop_atr x ATR; None = no stop (research only)
    entry_minute: int = OPEN_MIN     # minute of day of the entry bar (09:15 = the opening price)
    last_entry: int = 9 * 60 + 30    # on the page: no new entry after 09:30
    exit_minute: int = 15 * 60 + 15  # time exit
    max_gap: float = 10.0            # a stock opening more than this % down is skipped (news or bad data)

    def label(self) -> str:
        stop = f"stop {self.stop_atr:g}×ATR" if self.stop_atr else "no stop"
        return (f"NIFTY open ≤ −{self.nifty_gap:g}%, stock ≥ {self.rel_gap:g} pts below NIFTY, "
                f"top {self.picks}, {stop}")


DEFAULT = Params()
GRID = {"nifty_gap": [0.3, 0.5, 0.8], "rel_gap": [0.0, 0.5, 1.0], "picks": [1, 2, 3], "stop_atr": [0.5, 1.0, None]}


# --- Features known before the open ------------------------------------------------------------------

def daily_features(daily: pd.DataFrame, atr_n: int = 14) -> pd.DataFrame:
    """Daily rows (symbol, date, open, high, low, close) plus prev_close, gap_pct and atr_pct.

    atr_pct is the average true range of the previous `atr_n` sessions as % of the previous close, so it
    is known before today's open.
    """
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d = d.dropna(subset=["open", "high", "low", "close"]).sort_values(["symbol", "date"])
    d = d.drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    g = d.groupby("symbol", sort=False)
    d["prev_close"] = g["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["prev_close"]).abs(), (d["low"] - d["prev_close"]).abs()],
                   axis=1).max(axis=1) / d["prev_close"] * 100
    d["atr_pct"] = tr.groupby(d["symbol"]).transform(lambda s: s.rolling(atr_n, min_periods=atr_n).mean().shift())
    d["gap_pct"] = (d["open"] / d["prev_close"] - 1) * 100
    return d


def nifty_gaps(nifty_daily: pd.DataFrame) -> pd.Series:
    """NIFTY 50 opening gap in % per date."""
    n = nifty_daily.copy()
    n["date"] = pd.to_datetime(n["date"]).dt.normalize()
    n = n.sort_values("date").drop_duplicates("date", keep="last")
    return pd.Series(((n["open"] / n["close"].shift() - 1) * 100).to_numpy(), index=n["date"]).dropna()


def rank_day(day: pd.DataFrame, nifty_gap: float, p: Params = DEFAULT) -> pd.DataFrame:
    """The stocks the rule buys on one day. day: symbol, gap_pct (and anything else). Empty on a no-trade day."""
    if not (nifty_gap <= -p.nifty_gap) or day.empty:
        return day.iloc[0:0]
    x = day.assign(rel_gap=day["gap_pct"] - nifty_gap)
    x = x[(x["rel_gap"] <= -p.rel_gap) & (x["gap_pct"] < 0) & (x["gap_pct"] > -p.max_gap)]
    return x.sort_values("rel_gap").head(p.picks)


# --- Trade simulation on intraday bars -------------------------------------------------------------------

def _walk(o, h, l, c, tm, ei: int, stop: float | None, exit_minute: int) -> tuple[float, str, int]:
    """Exit price, reason and bar index for a long trade entered at o[ei]."""
    for j in range(ei, len(o)):
        if tm[j] >= exit_minute:
            return o[j], "time exit 15:15", j
        if stop is not None:
            if j > ei and o[j] <= stop:
                return o[j], "stop (opened below)", j
            if l[j] <= stop:
                return stop, "stop-loss", j
    return c[-1], "day's last price", len(o) - 1


def candidate_trades(bars: dict[str, pd.DataFrame], feats: pd.DataFrame, ngaps: pd.Series,
                     min_nifty_gap: float = 0.3, stops: tuple = (0.5, 1.0, None),
                     entry_minute: int = OPEN_MIN, exit_minute: int = 15 * 60 + 15,
                     notional: float = NOTIONAL, cost: costs.CostAssumptions = INTRADAY) -> pd.DataFrame:
    """Every stock-day that could ever be a signal (NIFTY down >= min_nifty_gap, stock below NIFTY), simulated
    once per stop setting. Selection by Params happens later in select(), so the grid search is cheap.

    bars: symbol -> intraday candles (datetime, open, high, low, close). feats: daily_features() output.
    """
    f = feats.dropna(subset=["prev_close", "atr_pct"]).copy()
    f["nifty_gap"] = f["date"].map(ngaps)
    f = f[f["nifty_gap"] <= -min_nifty_gap]
    rows = []
    rt_pct = costs.round_trip(notional, cost)["total_pct"] * 100
    for sym, fs in f.groupby("symbol"):
        b = bars.get(sym)
        if b is None or b.empty:
            continue
        b = b.copy()
        b["datetime"] = pd.to_datetime(b["datetime"])
        b["date"] = b["datetime"].dt.normalize()
        b["tm"] = b["datetime"].dt.hour * 60 + b["datetime"].dt.minute
        by_day = {d: g.sort_values("tm") for d, g in b[b["date"].isin(set(fs["date"]))].groupby("date")}
        for r in fs.itertuples():
            g = by_day.get(r.date)
            if g is None or g["tm"].iloc[0] != OPEN_MIN:
                continue
            o, h, l, c, tm = (g[k].to_numpy(float) for k in ("open", "high", "low", "close", "tm"))
            if abs(o[0] / r.open - 1) > BAD_OPEN:  # intraday and daily prices disagree (split, bad tick)
                continue
            gap = (o[0] / r.prev_close - 1) * 100  # gap on the first traded price
            if gap >= r.nifty_gap:
                continue
            ei = int(np.searchsorted(tm, entry_minute))
            if ei >= len(o) - 1:
                continue
            entry = o[ei]
            for sa in stops:
                stop = entry - sa * r.atr_pct / 100 * r.prev_close if sa else None
                x, how, _ = _walk(o, h, l, c, tm, ei, stop, exit_minute)
                gross = (x / entry - 1) * 100
                rows.append({"date": r.date, "symbol": sym, "nifty_gap": r.nifty_gap, "gap_pct": gap,
                             "rel_gap": gap - r.nifty_gap, "atr_pct": r.atr_pct, "stop_atr": sa if sa else 0.0,
                             "entry": entry, "stop": stop if stop else np.nan, "exit": x, "exit_by": how,
                             "gross_pct": gross, "cost_pct": rt_pct, "net_pct": gross - rt_pct})
    cols = ["date", "symbol", "nifty_gap", "gap_pct", "rel_gap", "atr_pct", "stop_atr", "entry", "stop", "exit",
            "exit_by", "gross_pct", "cost_pct", "net_pct"]
    return pd.DataFrame(rows, columns=cols)


def daily_candidates(feats: pd.DataFrame, ngaps: pd.Series, min_nifty_gap: float = 0.3,
                     stops: tuple = (0.5, 1.0, None), notional: float = NOTIONAL,
                     cost: costs.CostAssumptions = INTRADAY) -> pd.DataFrame:
    """The same candidates from daily bars only (for the 5-year view). Entry = official open; the stop is
    hit if the day's low reaches it (assumed before any recovery); otherwise exit at the day's close.

    Caveat: the official close is not reachable with an MIS order (squared off ~15:20), so this view is an
    approximation; the intraday-bar test is the main evidence.
    """
    f = feats.dropna(subset=["prev_close", "atr_pct"]).copy()
    f["nifty_gap"] = f["date"].map(ngaps)
    f = f[(f["nifty_gap"] <= -min_nifty_gap) & (f["gap_pct"] < f["nifty_gap"])]
    rt_pct = costs.round_trip(notional, cost)["total_pct"] * 100
    parts = []
    for sa in stops:
        stop = f["open"] * (1 - sa * f["atr_pct"] / 100) if sa else pd.Series(np.nan, index=f.index)
        hit = f["low"] <= stop if sa else pd.Series(False, index=f.index)
        x = np.where(hit, stop, f["close"])
        gross = (x / f["open"] - 1) * 100
        parts.append(pd.DataFrame({"date": f["date"], "symbol": f["symbol"], "nifty_gap": f["nifty_gap"],
                                   "gap_pct": f["gap_pct"], "rel_gap": f["gap_pct"] - f["nifty_gap"],
                                   "atr_pct": f["atr_pct"], "stop_atr": sa if sa else 0.0, "entry": f["open"],
                                   "stop": stop, "exit": x, "exit_by": np.where(hit, "stop-loss", "day's close"),
                                   "gross_pct": gross, "cost_pct": rt_pct, "net_pct": gross - rt_pct}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def select(cands: pd.DataFrame, p: Params = DEFAULT) -> pd.DataFrame:
    """The trades one set of settings takes from the candidate table."""
    if cands.empty:
        return cands
    sa = p.stop_atr if p.stop_atr else 0.0
    x = cands[(cands["stop_atr"] == sa) & (cands["nifty_gap"] <= -p.nifty_gap) & (cands["rel_gap"] <= -p.rel_gap)
              & (cands["gap_pct"] < 0) & (cands["gap_pct"] > -p.max_gap)]
    return x.sort_values(["date", "rel_gap"]).groupby("date").head(p.picks).reset_index(drop=True)


# --- Records ------------------------------------------------------------------------------------------

def summary(trades: pd.DataFrame, notional: float = NOTIONAL, seed: int = 3) -> dict:
    """Plain numbers plus a bootstrap 90% range for the average net % per trade."""
    n = len(trades)
    if n == 0:
        return {"trades": 0, "edge": False, "verdict": "No trades"}
    net = trades["net_pct"].to_numpy(float)
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(rng.choice(net, size=(2000, n)).mean(axis=1), [5, 95])
    rupees = net / 100 * notional
    eq = np.cumsum(rupees)
    days = trades["date"].nunique()
    span_months = max((pd.Timestamp(trades["date"].max()) - pd.Timestamp(trades["date"].min())).days / 30.44, 1.0)
    edge = n >= MIN_TRADES and lo > 0
    if n < MIN_TRADES:
        verdict = f"Too few trades to judge (need {MIN_TRADES})"
    elif edge:
        verdict = "Made money after all charges in this test (not a promise)"
    elif net.mean() > 0:
        verdict = "Slightly positive, but within luck"
    else:
        verdict = "Lost money after charges"
    return {"trades": n, "signal_days": int(days), "first": pd.Timestamp(trades["date"].min()).date(),
            "last": pd.Timestamp(trades["date"].max()).date(), "win_rate_pct": float((net > 0).mean() * 100),
            "avg_gross_pct": float(trades["gross_pct"].mean()), "avg_cost_pct": float(trades["cost_pct"].mean()),
            "avg_net_pct": float(net.mean()), "ci_low_pct": float(lo), "ci_high_pct": float(hi),
            "worst_pct": float(net.min()), "best_pct": float(net.max()),
            "stopped_pct": float(trades["exit_by"].astype(str).str.startswith("stop").mean() * 100),
            "total_rupees": float(rupees.sum()), "notional": notional,
            "max_drawdown_rupees": float((eq - np.maximum.accumulate(np.maximum(eq, 0))).min()),
            "signal_days_per_month": float(days / span_months), "trades_per_month": float(n / span_months),
            "edge": bool(edge), "verdict": verdict}


def by_year(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["Year", "Trades", "Win rate %", "Avg after costs %"])
    t = trades.assign(Year=pd.to_datetime(trades["date"]).dt.year)
    g = t.groupby("Year")["net_pct"]
    return pd.DataFrame({"Trades": g.size(), "Win rate %": g.apply(lambda s: (s > 0).mean() * 100),
                         "Avg after costs %": g.mean()}).reset_index()


def grid() -> list[Params]:
    return [Params(nifty_gap=a, rel_gap=b, picks=n, stop_atr=s)
            for a, b, n, s in itertools.product(GRID["nifty_gap"], GRID["rel_gap"], GRID["picks"], GRID["stop_atr"])]


@dataclass
class WalkForward:
    trades: pd.DataFrame               # out-of-sample trades only
    chosen: pd.DataFrame               # per test block: the settings picked and their training score
    train_days: int
    step_days: int


def walk_forward(cands: pd.DataFrame, train_days: int = 250, step_days: int = 21,
                 min_train_trades: int = MIN_TRADES) -> WalkForward:
    """Each month: pick the settings with the best average after costs over the previous `train_days`
    trading days (at least `min_train_trades` trades, and only if that average is above zero), then take
    that block's trades with them. If nothing qualifies, the block sits out."""
    days = np.array(sorted(pd.to_datetime(cands["date"]).unique())) if len(cands) else np.array([])
    if len(days) == 0:
        return WalkForward(cands.iloc[0:0], pd.DataFrame(), train_days, step_days)
    # all sessions are not in cands (only signal candidates are); use calendar blocks of the candidate dates
    all_days = pd.bdate_range(pd.Timestamp(days.min()), pd.Timestamp(days.max()))
    combos = grid()
    sel = {pp: select(cands, pp) for pp in combos}
    oos, chosen = [], []
    for k in range(train_days, len(all_days), step_days):
        tr0, tr1 = all_days[k - train_days], all_days[k]
        te1 = all_days[min(k + step_days, len(all_days) - 1)]
        best, score = None, 0.0
        for pp in combos:
            t = sel[pp]
            t = t[(t["date"] >= tr0) & (t["date"] < tr1)]
            if len(t) >= min_train_trades and t["net_pct"].mean() > score:
                best, score = pp, float(t["net_pct"].mean())
        chosen.append({"from": tr1.date(), "settings": best.label() if best else "sit out (nothing passed)",
                       "train_avg_net_pct": score if best else np.nan})
        if best:
            t = sel[best]
            last = k + step_days >= len(all_days)
            t = t[(t["date"] >= tr1) & ((t["date"] <= te1) if last else (t["date"] < te1))]
            if len(t):
                oos.append(t.assign(settings=best.label()))
    trades = pd.concat(oos, ignore_index=True) if oos else cands.iloc[0:0]
    return WalkForward(trades, pd.DataFrame(chosen), train_days, step_days)


def rupee_outlook(s: dict, money_per_trade: float, leverage: float, cost_pct_at_size: float | None = None) -> dict:
    """What the tested record would mean in rupees for a given margin per trade and leverage.

    Uses the average after-cost % per trade and the number of trades a month from the test. A typical
    month is NOT this average: some months have no signal days and the worst trades are shown too.
    """
    if not s.get("trades"):
        return {}
    pos = money_per_trade * leverage
    avg = s["avg_net_pct"] / 100 * pos
    return {"position": pos, "avg_per_trade": avg, "trades_per_month": s["trades_per_month"],
            "avg_per_month": avg * s["trades_per_month"], "worst_trade": s["worst_pct"] / 100 * pos,
            "best_trade": s["best_pct"] / 100 * pos,
            "per_day_equivalent": avg * s["trades_per_month"] / 21.0}


def target_check(target_per_day: float, s: dict, money_per_trade: float, leverage: float) -> str:
    """Plain sentence comparing a daily income target with what the record supports."""
    o = rupee_outlook(s, money_per_trade, leverage)
    if not o:
        return "No tested record yet, so no income estimate can be given."
    if o["avg_per_month"] <= 0:
        return (f"The tested record lost money after charges, so a ₹{target_per_day:,.0f}/day target is not supported "
                f"by any rule here.")
    month_need = target_per_day * 21
    scale = month_need / o["avg_per_month"]
    return (f"At ₹{money_per_trade:,.0f} margin × {leverage:g} (a ₹{o['position']:,.0f} position) the tested average is "
            f"about ₹{o['avg_per_trade']:,.0f} per trade and {o['trades_per_month']:.1f} trades a month, i.e. about "
            f"₹{o['avg_per_month']:,.0f} a month (≈ ₹{o['per_day_equivalent']:,.0f} per trading day), before tax. "
            f"₹{target_per_day:,.0f} a day would need positions about {scale:,.0f} times bigger, and the worst single "
            f"trade in the test would then have lost about ₹{abs(o['worst_trade']) * scale:,.0f}.")


# --- Today's plan -------------------------------------------------------------------------------------

@dataclass
class Pick:
    symbol: str
    prev_close: float
    open: float
    ltp: float
    gap_pct: float
    rel_gap: float
    atr_pct: float
    entry: float          # reference entry (latest price)
    stop: float
    qty: int
    value: float
    margin: float         # MIS margin at the chosen leverage
    loss_at_stop: float   # ₹ incl. charges
    charges: float        # round trip ₹


@dataclass
class Plan:
    tone: str             # "wait", "sit", "trade", "late", "closed", "stop"
    headline: str
    detail: str
    nifty_gap: float | None
    steps: list[tuple[bool, str]] = field(default_factory=list)   # the checklist shown to the user
    picks: list[Pick] = field(default_factory=list)


def size(entry: float, stop: float, rules: safety.Rules, leverage: float = 1.0,
         cost: costs.CostAssumptions = INTRADAY) -> int:
    """Shares so the loss at the stop, charges included, stays within rules.risk_per_trade, and the margin
    used (value / leverage) stays within rules.max_position_pct of capital."""
    risk = entry - stop
    if entry <= 0 or risk <= 0:
        return 0
    by_margin = math.floor(rules.capital * rules.max_position_pct / 100 * max(leverage, 1.0) / entry)
    q = min(by_margin, math.floor(rules.risk_per_trade / risk))
    while q > 0 and q * risk + costs.round_trip(q * entry, cost, exit_value=q * stop)["total"] > rules.risk_per_trade + 1e-9:
        q -= max(1, q // 50)
    return max(int(q), 0)


def plan_today(now: datetime, quotes: dict[str, dict], nifty: dict | None, atr_pct: dict[str, float],
               rules: safety.Rules, leverage: float = 5.0, trades_today: int = 0, loss_today: float = 0.0,
               trading_day: bool = True, p: Params = DEFAULT, cost: costs.CostAssumptions = INTRADAY) -> Plan:
    """Today's answer for the guided page.

    quotes: symbol -> {open, prev_close, ltp} (today's). nifty: {open, prev_close}. atr_pct: symbol -> ATR %
    known before today. loss_today: ₹ lost so far today (positive number), for the daily loss limit.
    """
    tm = now.hour * 60 + now.minute
    ng = None
    if nifty and nifty.get("open") and nifty.get("prev_close"):
        ng = (float(nifty["open"]) / float(nifty["prev_close"]) - 1) * 100
    steps = [(trading_day, "NSE is open today")]
    if not trading_day:
        return Plan("closed", "Market closed today", "No trading on weekends and NSE holidays. Come back on the next "
                    "trading day at 09:15.", ng, steps)
    if tm < OPEN_MIN:
        return Plan("wait", "Wait for the open", "The rule needs the 09:15 opening prices. Set your limits now, then "
                    "come back between 09:15 and 09:30.", ng,
                    steps + [(False, "Opening prices are in (after 09:15)")])
    steps.append((ng is not None, "Opening prices are in"))
    if ng is None:
        return Plan("wait", "Waiting for NIFTY's opening price", "The price feed has not given today's NIFTY 50 open "
                    "yet. Refresh in a minute.", ng, steps)
    limit_ok = loss_today < rules.daily_loss_limit and trades_today < rules.max_trades_per_day
    panic = ng <= -p.nifty_gap
    steps.append((panic, f"NIFTY 50 opened {ng:+.2f}% (needs −{p.nifty_gap:g}% or lower)"))
    steps.append((limit_ok, f"Within your limits ({trades_today} of {rules.max_trades_per_day} trades, "
                            f"₹{max(loss_today, 0.0) + 0.0:,.0f} of ₹{rules.daily_loss_limit:,.0f} daily loss used)"))
    if not limit_ok:
        return Plan("stop", "Stop for today", "Your daily trade count or loss limit is used up. Stopping is part of "
                    "the plan; no 'winning it back'.", ng, steps)
    if not panic:
        return Plan("sit", "Sit out today: no panic open", f"NIFTY 50 opened {ng:+.2f}%. The rule only buys after an "
                    f"opening drop of {p.nifty_gap:g}% or more. On normal days the tests found no opening trade that "
                    "beats the charges, so the best trade today is no trade.", ng, steps)
    in_window = tm <= p.last_entry
    steps.append((in_window, "Before 09:30 (the tested entry window)"))
    rows = []
    for sym, q in quotes.items():
        o, pc = q.get("open"), q.get("prev_close")
        if not o or not pc or sym not in atr_pct or not (atr_pct[sym] > 0):
            continue
        rows.append({"symbol": sym, "gap_pct": (float(o) / float(pc) - 1) * 100, "open": float(o),
                     "prev_close": float(pc), "ltp": float(q.get("ltp") or o), "atr_pct": float(atr_pct[sym])})
    chosen = rank_day(pd.DataFrame(rows), ng, p) if rows else pd.DataFrame()
    picks = []
    for r in chosen.itertuples():
        entry = r.ltp
        stop = round(entry - (p.stop_atr or 1.0) * r.atr_pct / 100 * r.prev_close, 2)
        q = size(entry, stop, rules, leverage, cost)
        value = q * entry
        rt = costs.round_trip(value, cost, exit_value=q * stop)["total"] if q else 0.0
        picks.append(Pick(r.symbol, r.prev_close, r.open, r.ltp, r.gap_pct, r.rel_gap, r.atr_pct, entry, stop, q,
                          value, value / max(leverage, 1.0), q * (entry - stop) + rt, rt))
    steps.append((bool(picks), "Stocks that opened further down than NIFTY found"))
    if not picks:
        return Plan("sit", "Panic open, but no stock qualifies", "No NIFTY 50 stock opened further down than the "
                    "index with usable data. Sit out.", ng, steps)
    if not in_window:
        return Plan("late", "Panic open, but the entry window has passed", "The test only entered between 09:15 and "
                    "09:30; later entries had a much smaller edge. Watch today's picks on paper only.", ng, steps, picks)
    return Plan("trade", "Panic open: today is a signal day", f"NIFTY 50 opened {ng:+.2f}%. Buy the stocks below at "
                "market, place the stop-loss at once, and exit at 15:15. Paper first.", ng, steps, picks)


# --- Data (Yahoo Finance via yfinance; used by the page and the refresh command) ---------------------

def _yf_frames(tickers: list[str], period: str, interval: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), 50):
        part = tickers[i:i + 50]
        raw = yf.download(part, period=period, interval=interval, group_by="ticker", auto_adjust=False,
                          progress=False, threads=True)
        if raw is None or raw.empty:
            continue
        for tk in part:
            try:
                df = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            df = df.rename(columns=str.lower).dropna(subset=["open", "high", "low", "close"])
            if df.empty:
                continue
            idx = pd.DatetimeIndex(df.index)
            idx = idx.tz_convert("Asia/Kolkata").tz_localize(None) if idx.tz is not None else idx
            out[tk] = pd.DataFrame({"datetime": idx, "open": df["open"].to_numpy(float), "high": df["high"].to_numpy(float),
                                    "low": df["low"].to_numpy(float), "close": df["close"].to_numpy(float),
                                    "volume": df.get("volume", pd.Series(0, index=df.index)).to_numpy(float)})
    return out


def fetch(symbols: list[str], period: str, interval: str) -> tuple[pd.DataFrame, pd.DataFrame | dict]:
    """(daily rows for symbols, NIFTY daily rows) when interval is 1d; else ({symbol: bars}, {})."""
    got = _yf_frames([f"{s}.NS" for s in symbols] + (["^NSEI"] if interval == "1d" else []), period, interval)
    if interval == "1d":
        rows = [df.assign(symbol=tk[:-3], date=df["datetime"].dt.normalize())
                for tk, df in got.items() if tk.endswith(".NS")]
        daily = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        n = got.get("^NSEI")
        return daily, (n.assign(date=n["datetime"].dt.normalize()) if n is not None else pd.DataFrame())
    return {tk[:-3]: df for tk, df in got.items()}, {}


def baselines(feats: pd.DataFrame, ngaps: pd.Series, notional: float = NOTIONAL,
              cost: costs.CostAssumptions = INTRADAY) -> dict[str, pd.DataFrame]:
    """Yardsticks from daily bars (open to close, no stop): buying every NIFTY 50 stock at the open every day,
    and buying ALL of them (not just the most-oversold two) on signal days. The rule should beat both."""
    rt_pct = costs.round_trip(notional, cost)["total_pct"] * 100
    f = feats.dropna(subset=["prev_close"]).copy()
    f["nifty_gap"] = f["date"].map(ngaps)
    f = f.dropna(subset=["nifty_gap"])
    gross = (f["close"] / f["open"] - 1) * 100
    t = pd.DataFrame({"date": f["date"], "symbol": f["symbol"], "gross_pct": gross, "cost_pct": rt_pct,
                      "net_pct": gross - rt_pct, "exit_by": "day's close", "nifty_gap": f["nifty_gap"]})
    return {"every_day": t, "signal_days_all_stocks": t[t["nifty_gap"] <= -DEFAULT.nifty_gap]}


def research(daily: pd.DataFrame, nifty_daily: pd.DataFrame, hourly: dict[str, pd.DataFrame] | None = None,
             five_min: dict[str, pd.DataFrame] | None = None, notional: float = NOTIONAL) -> dict:
    """Every table the page and PLAYBOOK_RESULTS.md show, from raw prices."""
    feats = daily_features(daily)
    ng = nifty_gaps(nifty_daily)
    out = {"daily": select(daily_candidates(feats, ng, notional=notional), DEFAULT)}
    out.update({f"baseline_{k}": v for k, v in baselines(feats, ng, notional).items()})
    if hourly:
        hc = candidate_trades(hourly, feats, ng, notional=notional)
        out["hourly"] = select(hc, DEFAULT)
        wf = walk_forward(hc)
        out["walk_forward"], out["walk_forward_choices"] = wf.trades, wf.chosen
    if five_min:
        for m in (OPEN_MIN, OPEN_MIN + 5, OPEN_MIN + 15):
            c5 = candidate_trades(five_min, feats, ng, stops=(1.0,), entry_minute=m, notional=notional)
            out[f"five_min_{m // 60:02d}{m % 60:02d}"] = select(c5, replace(DEFAULT, entry_minute=m))
    return out


# --- Saved research snapshot (what the page shows before any fresh download) ---------------------------

SAVED_TABLES = ("hourly", "daily", "walk_forward", "walk_forward_choices", "five_min_0915", "five_min_0920",
                "five_min_0930")


def save_research(res: dict, folder) -> None:
    """Write trade tables (small) and every summary (baselines too) to `folder`."""
    import json
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {}
    for k, v in res.items():
        if k in SAVED_TABLES:
            v.to_csv(folder / f"{k}.csv", index=False, float_format="%.4f")
        if k != "walk_forward_choices":
            meta[k] = {"summary": summary(v), "by_year": by_year(v).round(3).to_dict("records")}
    meta["made"] = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M IST")
    (folder / "summary.json").write_text(json.dumps(meta, default=str, indent=1))


def load_research(folder) -> tuple[dict[str, pd.DataFrame], dict]:
    import json
    from pathlib import Path

    folder = Path(folder)
    tables = {}
    for k in SAVED_TABLES:
        p = folder / f"{k}.csv"
        if p.exists():
            t = pd.read_csv(p)
            if "date" in t:
                t["date"] = pd.to_datetime(t["date"])
            tables[k] = t
    meta = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    return tables, meta


def refresh_research(symbols: list[str], folder) -> dict:
    """Download fresh Yahoo prices (5y daily, ~2y hourly, 60d 5-minute) and redo every test. Takes minutes."""
    daily, nifty = fetch(symbols, "5y", "1d")
    hourly, _ = fetch(symbols, "730d", "60m")
    five, _ = fetch(symbols, "60d", "5m")
    res = research(daily, nifty, hourly, five)
    save_research(res, folder)
    return res


if __name__ == "__main__":  # python -m capstone.playbook  -> refresh data/playbook from Yahoo Finance
    from .paths import DATA

    uni = pd.read_csv(DATA / "nifty500_sectors.csv")
    syms = uni.loc[uni["index"] == "NIFTY 50", "symbol"].tolist()
    out = refresh_research(syms, DATA / "playbook")
    for name, t in out.items():
        if name != "walk_forward_choices":
            s = summary(t)
            print(name, s.get("trades"), s.get("avg_net_pct"), s.get("verdict"))
