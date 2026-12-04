"""Market Pulse Challenge (owner said yes 2026-12-04): which subquestions to forecast this run.

Market Pulse asks number-range questions about markets (VIX, 10-year yield, NVDA against
MSFT/AAPL, Nasdaq against S&P, high-yield spread, gold and crude against S&P), one
subquestion per two-week period. Scoring is "spot peer": only the forecast standing when a
subquestion closes counts. So the bot forecasts a subquestion once when it first sees it
(a safety net in case later runs fail) and once more inside the final window before close,
when the newest prices are in. Forecasts in between would cost money and score nothing.

The record of what was forecast lives in the spending ledger under "market_pulse_done"
({question id: time of the last forecast}), which the workflow already commits.
"""
import os
from datetime import datetime, timedelta, timezone

ENABLED = os.getenv("MARKET_PULSE", "true").strip().lower() not in ("0", "false", "no", "off")
FINAL_HOURS = float(os.getenv("MARKET_PULSE_FINAL_HOURS", "48"))   # refresh once inside this window before close
KEEP_DAYS = 45                                                       # forget records older than this


def _parse(ts):
    try:
        t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _aware(t):
    if t is None:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def due(questions, done, now=None):
    """The open subquestions to forecast now, soonest close first.

    Due when we have never forecast it, or when it is inside the final window and our last
    forecast was made before that window began.
    """
    now = now or datetime.now(timezone.utc)
    picked = []
    for q in questions:
        close = _aware(getattr(q, "close_time", None))
        if close is None or close <= now:
            continue
        last = _parse(done.get(str(q.id_of_question), "")) if done.get(str(q.id_of_question)) else None
        window_start = close - timedelta(hours=FINAL_HOURS)
        if last is None or (now >= window_start and last < window_start):
            picked.append(q)
    picked.sort(key=lambda q: _aware(q.close_time))
    return picked


def mark(done, question_ids, now=None):
    now = now or datetime.now(timezone.utc)
    for qid in question_ids:
        done[str(qid)] = now.isoformat(timespec="seconds")
    cutoff = now - timedelta(days=KEEP_DAYS)
    for qid in [k for k, v in done.items() if (_parse(v) or now) < cutoff]:
        del done[qid]
    return done
