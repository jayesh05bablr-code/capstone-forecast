# Morning playbook: what was tested, what survived, and how honest the numbers are

The **Paper trading (practice)** page guides a beginner through one opening rule, the only one Pulse8's tests found
that still made money after full intraday charges. This file records the evidence so the numbers on the page can be
checked. Code: `capstone/playbook.py` (strategy and tests), `capstone/paper_broker.py` (practice account),
`capstone/ui/tab_paper.py` (page). Tests: `tests/test_playbook.py`, `tests/test_paper_broker.py`, `tests/test_tab_paper.py`.
Saved results: `data/playbook/` (re-run from the page, or `python -m capstone.playbook`).

## The rule: "panic-open rebound" (buy only)

1. Trade only when the **NIFTY 50 opens at least 0.5% below yesterday's close**. Every other day: no trade.
2. Buy the **2 NIFTY 50 stocks that opened furthest below their previous close** (and below the index's own gap).
3. Enter at the open, no later than 09:30.
4. **Stop-loss = 1 × the stock's 14-day average daily range (ATR)** below the entry. No target.
5. **Exit at 15:15.** Size from the loss you accept at the stop, charges included.

**Research basis.** Overnight moves tend to partly reverse during the day (Lou, Polk & Skouras, JFE 2019; Berkman,
Koch, Tuttle & Zhang, JFQA 2012), and the stocks hit hardest in a broad sell-off tend to bounce most (short-term
reversal: Jegadeesh 1990; Lehmann 1990).

## Data

Yahoo Finance prices for today's NIFTY 50 (50 stocks) and the NIFTY 50 index, fetched 4 Dec 2026:
daily bars Dec 2021 to Dec 2026, 1-hour bars Dec 2023 to Dec 2026, 5-minute bars Sep to Dec 2026.
Stock-days where the intraday first price and the daily open disagree by more than 3% (split adjustments) are dropped.

## Costs

`costs.round_trip`, equity-intraday profile, on a ₹5,000 position (₹1,000 margin at 5x): brokerage 0.03% per order
(capped at ₹20), STT 0.025% on the sell, NSE transaction charge, SEBI fee, GST, stamp duty 0.003% on the buy, plus
half the bid-ask spread (0.02%) and slippage (0.03%) on **both** legs. **About 0.21% per round trip.**

## Results

| Test | Period | Trades | Signal days | Win rate | Avg before costs | Avg after costs | 90% range (bootstrap) |
|---|---|---:|---:|---:|---:|---:|---|
| **Main: 1-hour bars, real stop path, exit 15:15** | Dec 2023 to Nov 2026 | 130 | 65 | 60.8% | +0.90% | **+0.70%** | +0.37% to +1.01% |
| Walk-forward (settings re-picked monthly on the past year only) | Dec 2024 to Sep 2026 | 78 | 34 | 56.4% | +0.92% | **+0.71%** | +0.23% to +1.20% |
| 5 years of daily bars (exit at the official close: approximate) | Jan 2022 to Nov 2026 | 249 | 125 | 54.6% | +0.65% | **+0.45%** | +0.21% to +0.67% |
| Recent 5-minute bars, entry 09:15 | Sep to Nov 2026 | 8 | 4 | 75% | +1.13% | +0.92% | too few to judge |
| Recent 5-minute bars, entry 09:30 | Sep to Nov 2026 | 8 | 4 | 75% | +1.00% | +0.79% | too few to judge |
| Yardstick: buy ALL NIFTY 50 stocks on the same days | Dec 2021 to Nov 2026 | 6,243 | 126 | 48.4% | +0.14% | −0.07% | −0.10% to −0.03% |
| Yardstick: buy every stock at the open, every day | Dec 2021 to Dec 2026 | 61,276 | 1,234 | 40.8% | −0.04% | −0.25% | −0.26% to −0.24% |

By year (main test, after costs per trade): 2024 +0.59% (30 trades), 2025 +0.88% (30), 2026 +0.63% (68).
5-year daily view: 2022 +0.22% (104), 2023 +0.72% (17), 2024 +0.50% (30), 2025 +0.97% (30), 2026 +0.47% (68).
About 10% of trades were stopped out. Worst single trade −4.1% (main test).

## What this means in rupees

At ₹1,000 margin × 5x (a ₹5,000 position) the main test averages about **₹35 per trade** and **3.7 trades a month**,
i.e. about **₹130 a month** before tax. A target of ₹200 a day (≈ ₹4,200 a month) would need positions about 33 times
bigger, and the worst tested trade would then have lost about ₹6,700. The page prints this reality check for the
user's own numbers.

## Tried and dropped (lost money after costs on these stocks)

* Opening-range breakout on "stocks in play" (Zarattini, Barbon & Aziz 2024), 5- and 15-minute ranges, entries on the
  second bar, stops of 0.1 to 0.5 ATR: about +0.08% before costs with timing that avoids look-ahead, i.e. −0.12%
  after costs.
* Fading every stock-specific gap (both directions): long side marginal, short side negative in 2025 and 2026.
* Shorting gap-ups / "euphoria" fades: never selected by the walk-forward; negative recently.
* VWAP/EMA scalps and plain opening-range breakouts: see `SCALPING_RESULTS.md` (all negative after costs).

## Known weaknesses (shown on the page)

* **Survivorship bias:** the list is today's NIFTY 50. Stocks that dropped out of the index are missing, which
  flatters any buy-the-dip rule.
* **Researcher bias:** the rule family was chosen after looking at this history. Walk-forward fixes the parameter
  choice, not the family choice. **The paper record from now on is the only truly new test.**
* **Few signal days:** about 2 a month. Months without a signal are normal; a handful of bad days can erase months.
* **Crash risk:** in a sustained crash gap-downs keep falling; the stop caps, but does not prevent, losses.
* **Fills:** tested at the first traded price; real 09:15 fills can be worse, and free price feeds lag 1 to 3 minutes.
* **Daily view** exits at the official close, which an MIS order cannot reach; the 1-hour test (exit 15:15) is the
  main evidence.

Nothing here is a promise of profit. The page keeps every beginner-safety limit (stop-loss required, loss per
trade, daily loss limit, 2 trades a day, 20 profitable paper trades before real money).
