"""Paper trading: a full order ticket (buy/sell, quantity, MIS/CNC, market/limit/SL/SL-M, stop-loss, target,
margin and itemised charges), positions and orders with live P&L, and the guided "morning playbook" that tells
a beginner when to trade, when to sit out, what to buy, where the stop goes, how many shares, and when to stop
for the day.

Every order here is simulated (capstone/paper_broker.py) at real NSE prices. Nothing is ever sent to a broker.
The strategy and its tested record live in capstone/playbook.py and PLAYBOOK_RESULTS.md.
"""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from capstone import live, market_calendar, market_flow, paper_broker as pbk, playbook, safety
from capstone.paths import DATA, PROCESSED
from capstone.ui.common import DOWN, UP

ACCT = "paper_acct"
RESEARCH_SAVED = DATA / "playbook"
RESEARCH_FRESH = PROCESSED / "playbook"
TYPES = {"Market": "MARKET", "Limit": "LIMIT", "SL": "SL", "SL-M": "SL-M"}
PRODUCTS = {"Intraday (MIS)": "MIS", "Longterm (CNC)": "CNC"}

CSS = f"""
<style>
.p8t-head{{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;border-radius:10px 10px 0 0;
  color:#fff;margin:-4px -4px 10px -4px}}
.p8t-head b{{font-size:1.05rem;letter-spacing:.02em}} .p8t-head span{{opacity:.9;font-variant-numeric:tabular-nums}}
.p8t-buy{{background:{UP}}} .p8t-sell{{background:{DOWN}}}
.p8t-foot{{display:flex;gap:22px;flex-wrap:wrap;font-size:.9rem;padding:6px 2px;font-variant-numeric:tabular-nums}}
.p8t-foot b{{font-size:1rem}}
.p8-step{{border:1px solid var(--p8-line);border-radius:10px;padding:10px 14px;margin:6px 0;background:var(--p8-soft)}}
.p8-step .n{{display:inline-block;width:22px;height:22px;border-radius:50%;background:var(--p8-amber);color:#111;
  text-align:center;font-weight:700;margin-right:8px;font-size:.8rem;line-height:22px}}
.p8-ok{{color:#2a9d6f;font-weight:700}} .p8-no{{color:{DOWN};font-weight:700}}
.p8-verdict{{border-radius:12px;padding:14px 18px;margin:8px 0 12px;font-size:1.05rem}}
.p8-v-trade{{background:rgba(42,157,111,.16);border:1px solid rgba(42,157,111,.55)}}
.p8-v-sit,.p8-v-closed,.p8-v-wait{{background:rgba(128,128,128,.10);border:1px solid var(--p8-line)}}
.p8-v-stop,.p8-v-late{{background:rgba(227,73,72,.12);border:1px solid rgba(227,73,72,.5)}}
</style>"""


def _e(x) -> str:
    return html.escape(str(x))


def _rs(x: float, sign: bool = False, dp: int = 2) -> str:
    lead = ("+" if x >= 0 else "-") if sign else ("-" if x < 0 else "")
    return f"{lead}₹{abs(x):,.{dp}f}"


def _now() -> datetime:
    return live.now_ist().to_pydatetime()


# --- Data --------------------------------------------------------------------------------------------

def _universe() -> list[str]:
    return list(market_flow.universe("NIFTY 50")["symbol"])


def _quotes() -> pd.DataFrame:
    q, _ = market_flow.latest_quotes()
    return q if q is not None else pd.DataFrame(columns=["symbol", "ltp", "open", "prev_close", "pct_change", "as_of"])


def _ltp_map(q: pd.DataFrame) -> dict[str, float]:
    return {r.symbol: float(r.ltp) for r in q.itertuples() if pd.notna(r.ltp)} if len(q) else {}


def _nifty() -> dict | None:
    from capstone.ui import terminal
    ix = terminal.live_indices().get("NIFTY 50") or {}
    o, pc = ix.get("open"), ix.get("previousClose")
    try:
        return {"open": float(o), "prev_close": float(pc), "last": float(ix.get("last") or o)} if o and pc else None
    except (TypeError, ValueError):
        return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _atr(symbols: tuple, day: str) -> dict[str, float]:
    """ATR % per stock known before today's open: NSE bhavcopy history if saved, else Yahoo daily prices."""
    from capstone import flow_history
    hist = flow_history.load()
    d = hist[hist["symbol"].isin(symbols)][["symbol", "date", "open", "high", "low", "close"]] if len(hist) else pd.DataFrame()
    if len(d) == 0 or d.groupby("symbol").size().median() < 20:
        try:
            d, _ = playbook.fetch(list(symbols), "3mo", "1d")
        except Exception:
            return {}
    if d.empty:
        return {}
    d = d[pd.to_datetime(d["date"]).dt.date < pd.Timestamp(day).date()]  # only sessions before today
    f = playbook.daily_features(pd.concat([d, d.groupby("symbol").tail(1).assign(
        date=pd.Timestamp(day))], ignore_index=True))  # a placeholder row for today carries the shifted ATR
    today = f[f["date"] == pd.Timestamp(day)]
    return {r.symbol: float(r.atr_pct) for r in today.itertuples() if pd.notna(r.atr_pct)}


@st.cache_data(ttl=50, show_spinner=False)
def _candles(symbols: tuple) -> dict[str, pd.DataFrame]:
    if not symbols:
        return {}
    try:
        bars, _ = live.minute_bars(list(symbols))
        return bars
    except Exception:
        return {}


def _research() -> tuple[dict, dict, str]:
    if (RESEARCH_FRESH / "summary.json").exists():
        t, m = playbook.load_research(RESEARCH_FRESH)
        return t, m, f"re-run on this server, {m.get('made', '')}"
    t, m = playbook.load_research(RESEARCH_SAVED)
    return t, m, f"saved with the app, {m.get('made', '')}"


# --- Account ------------------------------------------------------------------------------------------

def _acct(rules: safety.Rules, leverage: float) -> dict:
    if ACCT not in st.session_state:
        st.session_state[ACCT] = pbk.new_account(rules.capital, leverage)
    a = st.session_state[ACCT]
    a["leverage"] = leverage
    return a


def _settle(acct: dict, ltps: dict[str, float]) -> list[str]:
    """Fill what the market reached since the last look, and square off at 15:20."""
    pos = pbk.positions(acct)
    held = set(pos.loc[pos["qty"] != 0, "symbol"]) if len(pos) else set()
    syms = tuple(sorted({o["symbol"] for o in acct["orders"] if o["status"] in pbk.LIVE} | held))
    if not syms:
        return []
    now = _now()
    return pbk.process(acct, _candles(syms), now, ltps, market_calendar.is_trading_day(now.date()))


# --- Sections -----------------------------------------------------------------------------------------

def _banner() -> None:
    st.warning("**Practice only.** Every order on this page is simulated at real NSE prices (delayed by a minute or "
               "two) and is never sent to any broker. SEBI found that about 7 in 10 individual intraday traders lose "
               "money. The playbook below is the one opening rule Pulse8's tests found that made money after "
               "charges in the past; that is not a promise it will in future. **Prove it on paper first.**")


def _limits() -> tuple[safety.Rules, float]:
    st.markdown("#### Step 1 · Your limits (set once, before 09:15)")
    c = st.columns(6)
    cap = c[0].number_input("Practice funds (₹)", 1_000, 10_000_000, 10_000, 1_000, key="pt_cap",
                            help="Use the amount you would really trade with, so the practice is realistic.")
    risk = c[1].number_input("Max loss per trade (%)", 0.2, 3.0, 1.0, 0.1, key="pt_risk",
                             help="1% of ₹10,000 is ₹100. Size comes from this, not from the margin on offer.")
    daily = c[2].number_input("Daily loss limit (%)", 0.5, 6.0, 2.0, 0.5, key="pt_daily",
                              help="Once losses reach this, trading stops for the day.")
    max_tr = c[3].number_input("Max trades a day", 1, 3, 2, 1, key="pt_max",
                               help="The playbook buys at most 2 stocks on a signal day.")
    lev = c[4].select_slider("Intraday leverage", [1.0, 2.0, 3.0, 4.0, 5.0], value=5.0, key="pt_lev",
                             help="Brokers allow about 5x on large caps (20% margin). It changes how much margin "
                                  "is blocked, not how much you can lose: the stop and size decide that.")
    tgt = c[5].number_input("Your daily income goal (₹)", 0, 100_000, 200, 50, key="pt_goal",
                            help="Used only for the reality check below.")
    rules = safety.Rules(capital=float(cap), risk_per_trade_pct=float(risk), daily_loss_limit_pct=float(daily),
                         max_trades_per_day=int(max_tr), max_position_pct=100.0)
    for p in rules.problems():
        if "stop-loss under" not in p:
            st.warning(p)
    st.caption(f"So: at most **₹{rules.risk_per_trade:,.0f}** lost on a trade, **₹{rules.daily_loss_limit:,.0f}** in a "
               f"day, **{rules.max_trades_per_day}** trades a day, margin up to **{lev:g}x** for intraday.")
    st.session_state["pt_goal_val"] = float(tgt)
    return rules, float(lev)


def _load_ticket(sym: str, qty: int, stop: float, plan: bool, ltp: float) -> None:
    st.session_state.update({"tk_sym": sym, "tk_side": "Buy", "tk_prod": "Intraday (MIS)", "tk_type": "Market",
                             "tk_qty": int(max(qty, 1)), "tk_use_sl": True, "tk_sl": float(stop), "tk_use_tg": False,
                             "tk_plan": plan, "tk_last": (sym, "Buy"),
                             "tk_tg": float(pbk.to_tick(ltp * 1.02))})


def _playbook(rules: safety.Rules, lev: float, acct: dict, q: pd.DataFrame, ltps: dict) -> None:
    st.markdown("#### Step 2 · Today's playbook: trade or sit out?")
    now = _now()
    trading_day = market_calendar.is_trading_day(now.date())
    syms = _universe()
    quotes = {r.symbol: {"open": r.open, "prev_close": r.prev_close, "ltp": r.ltp}
              for r in q.itertuples() if r.symbol in set(syms)} if len(q) else {}
    atr = _atr(tuple(syms), now.date().isoformat()) if trading_day else {}
    ds = pbk.day_stats(acct, now.date(), ltps)
    plan = playbook.plan_today(now, quotes, _nifty(), atr, rules, lev, ds["entries"], ds["loss"], trading_day)
    st.markdown(f'<div class="p8-verdict p8-v-{plan.tone}"><b>{_e(plan.headline)}</b><br>{_e(plan.detail)}</div>',
                unsafe_allow_html=True)
    if plan.steps:
        st.markdown(" ".join(f'<span class="{"p8-ok" if ok else "p8-no"}">{"✓" if ok else "✗"}</span> {_e(t)} &nbsp;'
                             for ok, t in plan.steps), unsafe_allow_html=True)
    if plan.picks:
        st.markdown("**Step 3 · The orders (paper first).** Buy at market, the stop-loss goes in with the order, "
                    "and the position is closed at 15:15 (the paper account squares off at 15:20 like a broker).")
        for p in plan.picks:
            c = st.columns([1.3, 1, 1, 1, 1, 1.2, 1.2])
            c[0].markdown(f"**{p.symbol}**  \nopened {p.gap_pct:+.2f}% ({p.rel_gap:+.2f} pts vs NIFTY)")
            c[1].metric("Price now", f"₹{p.ltp:,.2f}")
            c[2].metric("Stop-loss", f"₹{p.stop:,.2f}", f"{(p.stop / p.entry - 1) * 100:.2f}%", delta_color="off")
            c[3].metric("Quantity", f"{p.qty}")
            c[4].metric("Margin", f"₹{p.margin:,.0f}")
            c[5].metric("Loss if stopped", _rs(-p.loss_at_stop, dp=0), help="Charges included")
            c[6].button("Load into order ticket", key=f"load_{p.symbol}", on_click=_load_ticket,
                        args=(p.symbol, p.qty, p.stop, plan.tone == "trade", p.ltp), disabled=p.qty < 1,
                        width="stretch")
            if p.qty < 1:
                st.caption(f"{p.symbol}: even 1 share would risk more than your ₹{rules.risk_per_trade:,.0f} limit. Skip it.")
    with st.expander("The full playbook, step by step"):
        st.markdown(
            "1. **Before 09:15.** Set your limits (step 1). Do nothing else. No tips, no news trades.\n"
            "2. **09:15 to 09:20.** Look at the NIFTY 50's opening price. If it opened **less than 0.5% down**, today is a "
            "**no-trade day**. Close the app. That is most days (about 9 in 10).\n"
            "3. **If it opened 0.5% or more down** (a *panic open*), the page lists the **2 NIFTY 50 stocks that opened "
            "furthest below their previous close** (and below the index). Buy them **at market, before 09:30**. Do not pick "
            "different stocks, do not add a third.\n"
            "4. **Stop-loss** goes in with the order: **1 × the stock's average daily range (ATR, 14 days)** below your price. "
            "Never move it lower.\n"
            "5. **Quantity** comes from your max loss per trade: the loss if the stop is hit, charges included, stays within "
            "it. Leverage only changes the margin blocked.\n"
            "6. **No target.** Sit on your hands. **Exit at 15:15** (or let the stop take you out). In the test, cutting "
            "winners early made the record worse.\n"
            "7. **Daily loss limit hit, or 2 trades done?** Stop for the day.\n"
            "8. **Real money only after 20 paper trades with a profit after charges**, and then start with the smallest size.")


def _ticket(rules: safety.Rules, acct: dict, q: pd.DataFrame, ltps: dict) -> None:
    st.markdown("#### Order ticket")
    syms = sorted(market_flow.universe("NIFTY 500")["symbol"]) if len(market_flow.universe()) else _universe()
    if st.session_state.get("tk_sym") not in syms:
        st.session_state["tk_sym"] = "INFY" if "INFY" in syms else syms[0]
    for k, v in {"tk_side": "Buy", "tk_prod": "Intraday (MIS)", "tk_type": "Market", "tk_qty": 1, "tk_use_sl": True,
                 "tk_use_tg": False, "tk_plan": False}.items():
        st.session_state.setdefault(k, v)
    with st.container(border=True):
        top = st.columns([2, 1.4])
        sym = top[0].selectbox("Stock (NSE)", syms, key="tk_sym")
        side = top[1].radio("Side", ["Buy", "Sell"], key="tk_side", horizontal=True)
        ltp = ltps.get(sym)
        row = q[q["symbol"] == sym] if len(q) else pd.DataFrame()
        chg = float(row["pct_change"].iloc[0]) if len(row) and pd.notna(row["pct_change"].iloc[0]) else None
        if ltp is None:
            st.info(f"No live price for {sym} yet. Prices load in the background; refresh in a few seconds.")
            return
        st.markdown(f'<div class="p8t-head p8t-{side.lower()}"><b>{side.upper()} {_e(sym)} × '
                    f'{int(st.session_state.get("tk_qty", 1))} · NSE</b><span>₹{ltp:,.2f}'
                    f'{"" if chg is None else f" ({chg:+.2f}%)"}</span></div>', unsafe_allow_html=True)
        prod = PRODUCTS[st.radio("Product", list(PRODUCTS), horizontal=True, key="tk_prod")]
        c = st.columns(3)
        qty = int(c[0].number_input("Qty.", 1, 1_000_000, step=1, key="tk_qty"))
        otype = TYPES[st.radio("Order type", list(TYPES), key="tk_type", horizontal=True)]
        price = c[1].number_input("Price", 0.0, 1e7, float(pbk.to_tick(ltp)), 0.05, key=f"tk_px_{sym}",
                                  disabled=otype in ("MARKET", "SL-M"), format="%.2f")
        trig = c[2].number_input("Trigger price", 0.0, 1e7, float(pbk.to_tick(ltp)), 0.05, key=f"tk_tr_{sym}",
                                 disabled=otype not in ("SL", "SL-M"), format="%.2f")
        s = st.columns(2)
        buy = side == "Buy"
        if st.session_state.get("tk_last") != (sym, side):  # new stock or side: fresh 1% stop / 2% target defaults
            st.session_state["tk_sl"] = float(pbk.to_tick(ltp * (0.99 if buy else 1.01)))
            st.session_state["tk_tg"] = float(pbk.to_tick(ltp * (1.02 if buy else 0.98)))
            st.session_state["tk_last"] = (sym, side)
        use_sl = s[0].checkbox("Stoploss", key="tk_use_sl")
        sl = s[0].number_input("Stop-loss price", 0.0, 1e7, step=0.05, key="tk_sl", disabled=not use_sl, format="%.2f")
        use_tg = s[1].checkbox("Target", key="tk_use_tg")
        tg = s[1].number_input("Target price", 0.0, 1e7, step=0.05, key="tk_tg", disabled=not use_tg, format="%.2f")
        t = pbk.Ticket(sym, "BUY" if buy else "SELL", qty, prod, otype,
                       price if otype in ("LIMIT", "SL") else None, trig if otype in ("SL", "SL-M") else None,
                       sl if use_sl else None, tg if use_tg else None, bool(st.session_state.get("tk_plan")))
        pv = pbk.preview(t, ltp, acct["leverage"])
        f = pbk.funds(acct, ltps)
        st.markdown(
            f'<div class="p8t-foot"><span>Margin required <b>₹{pv["margin"]:,.2f}</b></span>'
            f'<span>Charges (this order) <b>₹{pv["charges_leg"]["total"]:,.2f}</b></span>'
            f'<span>Charges (exit) ≈ <b>₹{pv["charges_exit"]["total"]:,.2f}</b></span>'
            f'<span>Available <b>₹{f["available"]:,.2f}</b></span>'
            f'<span>Break-even move <b>{pv["breakeven_pct"]:.3f}%</b></span></div>', unsafe_allow_html=True)
        info = st.columns(3)
        if "loss_at_stop" in pv:
            info[0].caption(f"If the stop-loss is hit: **{_rs(-pv['loss_at_stop'])}** (charges, spread and slippage in)")
        if "profit_at_target" in pv:
            info[1].caption(f"If the target is hit: **{_rs(pv['profit_at_target'], sign=True)}** after charges")
        if "reward_risk" in pv:
            info[2].caption(f"Reward ÷ risk: **{pv['reward_risk']:.2f}**")
        with st.popover("Charges breakdown"):
            legs = {"This order": pv["charges_leg"], "Exit (estimate)": pv["charges_exit"]}
            names = {"brokerage": "Brokerage", "stt": "STT", "exchange": "Exchange txn charge", "sebi": "SEBI fee",
                     "gst": "GST (18%)", "stamp": "Stamp duty", "dp": "DP charge (delivery sell)", "total": "Total"}
            st.dataframe(pd.DataFrame({k: {names[n]: round(v[n], 2) for n in names} for k, v in legs.items()}),
                         width="stretch")
            st.caption(f"Plus about ₹{pv['spread_slippage']:,.2f} lost to the bid-ask spread and slippage on the round "
                       "trip, which the paper fills include. Rates are estimates from costs.py; check your broker's "
                       "contract note.")
        now = _now()
        trading_day = market_calendar.is_trading_day(now.date())
        cs = pbk.checks(acct, t, ltp, rules, now, trading_day, ltps)
        for ck in cs:
            mark = "✓" if ck.ok else ("✗" if ck.blocking else "!")
            cls = "p8-ok" if ck.ok and ck.blocking else "p8-no" if not ck.ok else ""
            st.markdown(f'<span class="{cls}">{mark}</span> <small>{_e(ck.text)}</small>', unsafe_allow_html=True)
        blocked = any(ck.blocking and not ck.ok for ck in cs)
        b = st.columns([1, 1, 2])
        if b[0].button(f"{side} (paper)", type="primary", disabled=blocked, width="stretch", key="tk_go"):
            ok, msg = pbk.place(acct, t, ltp, now, rules, trading_day, ltps)
            st.session_state["tk_msg"] = (ok, msg)
            if ok:
                st.session_state["tk_plan"] = False
                st.rerun()
        if st.session_state.get("tk_msg"):
            ok, msg = st.session_state.pop("tk_msg")
            (st.success if ok else st.error)(msg)
        if b[1].button("Clear", width="stretch", key="tk_clear"):
            for k in ("tk_qty", "tk_use_sl", "tk_use_tg", "tk_plan", "tk_sl", "tk_tg", "tk_type", "tk_side"):
                st.session_state.pop(k, None)
            st.rerun()
        if st.session_state.get("tk_plan"):
            b[2].caption("Loaded from today's playbook.")


def _book(acct: dict, ltps: dict) -> None:
    st.markdown("#### Positions, orders and P&L")
    msgs = _settle(acct, ltps)
    for m in msgs:
        st.toast(m)
    f = pbk.funds(acct, ltps)
    now = _now()
    ds = pbk.day_stats(acct, now.date(), ltps)
    pos = pbk.positions(acct, ltps)
    open_pos = pos[pos["qty"] != 0] if len(pos) else pos
    day_pnl = float(pos["net_pnl"].sum()) if len(pos) else 0.0
    m = st.columns(5)
    m[0].metric("Account value", _rs(f["equity"], dp=0), _rs(f["equity"] - f["opening"], sign=True, dp=0))
    m[1].metric("Available margin", _rs(f["available"], dp=0))
    m[2].metric("Margin used", _rs(f["used_margin"] + f["pending_margin"], dp=0))
    m[3].metric("Open P&L", _rs(f["unrealised"], sign=True))
    m[4].metric("Trades today", f"{ds['entries']}", f"net {_rs(ds['realised_net'], sign=True, dp=0)}",
                delta_color="normal" if ds["realised_net"] >= 0 else "inverse")
    view = st.radio("Show", ["Positions", "Orders", "Closed trades"], horizontal=True, key="pt_view",
                    label_visibility="collapsed")
    if view == "Positions":
        if open_pos.empty:
            st.caption("No open positions.")
        else:
            show = open_pos.assign(**{"P&L": open_pos["realised"] + open_pos["unrealised"],
                                      "P&L after charges": open_pos["net_pnl"]})
            st.dataframe(show[["symbol", "product", "qty", "avg", "ltp", "P&L", "charges", "P&L after charges"]].rename(
                columns={"symbol": "Instrument", "product": "Product", "qty": "Qty.", "avg": "Avg.", "ltp": "LTP",
                         "charges": "Charges"}).round(2), hide_index=True, width="stretch")
            c = st.columns([2, 1, 1])
            pick = c[0].selectbox("Position", [f"{r.symbol} · {r.product}" for r in open_pos.itertuples()], key="pt_exit_sel")
            if c[1].button("Exit at market", width="stretch", key="pt_exit"):
                s_, p_ = pick.split(" · ")
                ok, msg = pbk.exit_position(acct, s_, p_, ltps.get(s_, 0.0), now, "manual exit",
                                            market_calendar.is_trading_day(now.date()))
                (st.success if ok else st.error)(msg)
                st.rerun()
            if c[2].button("Exit all", width="stretch", key="pt_exit_all"):
                for r in open_pos.itertuples():
                    pbk.exit_position(acct, r.symbol, r.product, ltps.get(r.symbol, r.ltp), now, "manual exit",
                                      market_calendar.is_trading_day(now.date()))
                st.rerun()
    elif view == "Orders":
        ot = pbk.orders_table(acct)
        if ot.empty:
            st.caption("No orders yet.")
        else:
            st.dataframe(ot.rename(columns={"order_type": "type", "avg_price": "avg"}), hide_index=True,
                         width="stretch")
            live_ids = [o["id"] for o in acct["orders"] if o["status"] in pbk.LIVE]
            if live_ids:
                c = st.columns([2, 1])
                oid = c[0].selectbox("Open order", live_ids, key="pt_cancel_sel")
                if c[1].button("Cancel order", width="stretch", key="pt_cancel"):
                    ok, msg = pbk.cancel(acct, int(oid))
                    (st.success if ok else st.error)(msg)
                    st.rerun()
    else:
        rt = pbk.round_trips(acct)
        if rt.empty:
            st.caption("No closed trades yet.")
        else:
            st.dataframe(rt.drop(columns=["entry_id"]).sort_values("exit_time", ascending=False), hide_index=True,
                         width="stretch")
    st.caption("Prices: NSE's live feed when it is up, otherwise Yahoo Finance; both can lag the exchange by 1 to 3 "
               "minutes. Stop-loss, target and limit orders fill from real 1-minute candles printed after the order.")


def _record(acct: dict) -> None:
    st.markdown("#### Step 4 · Your practice record vs the tested record")
    r = pbk.record(acct)
    need = safety.PAPER_TRADES_TO_GRADUATE
    c = st.columns(5)
    c[0].metric("Practice trades", f"{r['trades']} / {need}")
    c[1].metric("Net after charges", _rs(r["net"], sign=True, dp=0))
    c[2].metric("Charges paid", _rs(r.get("charges", 0.0), dp=0))
    c[3].metric("On-plan trades", f"{r.get('plan_trades', 0)}", _rs(r.get("plan_net", 0.0), sign=True, dp=0))
    c[4].metric("Off-plan trades", f"{r.get('off_plan_trades', 0)}", _rs(r.get("off_plan_net", 0.0), sign=True, dp=0))
    if r["ready"]:
        st.success(f"{r['trades']} practice trades with a profit after charges. If you go live, start with the "
                   "smallest size and keep every rule. Your paper record is still not a promise.")
    else:
        st.info(f"Stay on paper until you have at least {need} practice trades and a profit after charges. "
                "Off-plan trades (anything not from the playbook) are counted separately so you can see whether "
                "your own picks help or hurt.")
    eq = pbk.equity_curve(acct)
    if len(eq) > 1:
        st.line_chart(eq.set_index("exit_time")["balance"], height=200)
    c = st.columns(3)
    c[0].download_button("Save my practice account (JSON)", pbk.to_json(acct).encode(), "pulse8_paper_account.json",
                         "application/json", width="stretch")
    up = c[1].file_uploader("Load a saved account", type=["json"], key="pt_upload", label_visibility="collapsed")
    if up is not None and st.session_state.get("pt_loaded") != up.file_id:
        try:
            st.session_state[ACCT] = pbk.from_json(up.getvalue().decode())
            st.session_state["pt_loaded"] = up.file_id
            st.rerun()
        except (ValueError, UnicodeDecodeError) as e:
            st.error(f"Could not read that file: {e}")
    if c[2].button("Reset practice account", width="stretch", key="pt_reset"):
        st.session_state.pop(ACCT, None)
        st.rerun()
    st.caption("Streamlit Cloud keeps no per-user storage: your practice account lives in this browser tab. Save it "
               "before you close the page and load it next time.")


def _strategy(rules: safety.Rules, lev: float) -> None:
    st.markdown("#### The strategy and its honest record")
    tables, meta, src = _research()
    if not meta:
        st.info("No tested record available yet.")
        return
    rows = []
    names = [("hourly", "Main test: 1-hour bars, real stops, exit 15:15"),
             ("walk_forward", "Walk-forward: settings re-picked monthly on the past year only"),
             ("daily", "Long view: 5 years of daily bars (exit at the close, approximate)"),
             ("five_min_0915", "Recent 60 days, 5-minute bars, entry 09:15"),
             ("five_min_0930", "Recent 60 days, 5-minute bars, entry 09:30"),
             ("baseline_signal_days_all_stocks", "Yardstick: buy ALL NIFTY 50 stocks on the same days"),
             ("baseline_every_day", "Yardstick: buy every stock at the open every day")]
    for k, label in names:
        s = meta.get(k, {}).get("summary")
        if not s or not s.get("trades"):
            continue
        rows.append({"Test": label, "Period": f"{s['first']} to {s['last']}", "Trades": s["trades"],
                     "Signal days": s.get("signal_days"), "Win rate %": round(s["win_rate_pct"], 1),
                     "Avg before costs %": round(s["avg_gross_pct"], 3), "Avg costs %": round(s["avg_cost_pct"], 3),
                     "Avg after costs %": round(s["avg_net_pct"], 3),
                     "90% range %": f"{s['ci_low_pct']:+.2f} to {s['ci_high_pct']:+.2f}", "Verdict": s["verdict"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Record {src}. 'Avg after costs' is per trade, as % of the position, after brokerage, STT, exchange, "
               "SEBI, GST, stamp duty, spread and slippage. '90% range' is a bootstrap range for that average: if its "
               "lower end is above zero, the result is unlikely to be pure luck *in this sample*.")
    main = meta.get("hourly", {}).get("summary", {})
    goal = st.session_state.get("pt_goal_val", 200.0)
    c = st.columns(2)
    money = c[0].number_input("Margin per trade for the reality check (₹)", 500, 1_000_000, 1_000, 500, key="pt_money")
    c[1].markdown(f"**Reality check for a ₹{goal:,.0f}/day goal.** {playbook.target_check(goal, main, money, lev)}")
    if "hourly" in tables and len(tables["hourly"]):
        h = tables["hourly"].sort_values("date")
        h = h.assign(**{"Cumulative ₹ (₹5,000 per trade)": (h["net_pct"] / 100 * playbook.NOTIONAL).cumsum()})
        st.line_chart(h.set_index("date")["Cumulative ₹ (₹5,000 per trade)"], height=220)
        by = pd.DataFrame(meta["hourly"]["by_year"])
        st.dataframe(by, hide_index=True)
        with st.expander("Every tested trade (main test)"):
            st.dataframe(h.drop(columns=["stop_atr"]).sort_values("date", ascending=False).round(3), hide_index=True,
                         width="stretch")
    with st.expander("Why this rule, what else was tried, and what can go wrong"):
        st.markdown(
            "**Research it rests on.** Prices that drop overnight tend to partly recover during the day (Lou, Polk & "
            "Skouras, *A tug of war: overnight versus intraday expected returns*, JFE 2019; Berkman et al., *Paying "
            "attention: overnight returns and the hidden cost of buying at the open*, JFQA 2012). Stocks hit hardest in a "
            "market-wide sell-off tend to bounce most (short-term reversal: Jegadeesh 1990; Lehmann 1990).\n\n"
            "**Tried and dropped** (lost money after the ~0.2% round-trip cost on NSE large caps): opening-range breakout on "
            "'stocks in play' (Zarattini, Barbon & Aziz 2024), fading every stock-specific gap, buying every gap-down, "
            "shorting gap-ups, VWAP and EMA scalps (see the Intraday scalping page), and simply buying at the open.\n\n"
            "**What can go wrong.**\n"
            "- The stock list is *today's* NIFTY 50. Companies that fell out of the index are missing, which flatters a "
            "buy-the-dip rule (survivorship bias).\n"
            "- The rule was chosen after looking at this same history. The walk-forward row reduces, but cannot remove, "
            "that bias. **Your paper record from today is the only truly new test.**\n"
            "- Only about 2 signal days a month. Some months have none; a few bad days can wipe out months.\n"
            "- In a real crash (2008, March 2020) gap-downs keep falling. The stop limits the damage; it does not prevent it.\n"
            "- Prices from Yahoo/NSE feeds are a minute or two late; real fills at 09:15 can be worse than tested.\n"
            "- Profits from trading are taxable as business income (intraday is speculative business income).")
    if st.button("Re-run the whole test with fresh prices (takes a few minutes)", key="pt_rerun"):
        with st.status("Downloading 5 years of daily, 2 years of hourly and 60 days of 5-minute prices for the NIFTY 50, "
                       "then re-testing...", expanded=False) as box:
            try:
                playbook.refresh_research(_universe(), RESEARCH_FRESH)
                box.update(label="Done", state="complete")
                st.rerun()
            except Exception as e:  # network or Yahoo changes
                box.update(label=f"Could not refresh: {e}", state="error")


def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    _banner()
    rules, lev = _limits()
    acct = _acct(rules, lev)
    q = _quotes()
    ltps = _ltp_map(q)
    _playbook(rules, lev, acct, q, ltps)
    st.divider()
    left, right = st.columns([1.05, 1.35], gap="large")
    with left:
        _ticket(rules, acct, q, ltps)
    with right:
        busy = any(o["status"] in pbk.LIVE for o in acct["orders"]) or (
            bool(acct["fills"]) and bool((pbk.positions(acct)["qty"] != 0).any()))
        live_now = busy and market_calendar.market_open(_now())  # refresh every minute only while it matters
        st.fragment(run_every=60 if live_now else None)(_book)(acct, ltps)
    st.divider()
    _record(acct)
    st.divider()
    _strategy(rules, lev)
    st.caption("Decision support for a student project, not investment advice. No rule or tool can guarantee profit.")
