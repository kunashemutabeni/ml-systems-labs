# Retraining trigger policy.
# Retrain when EITHER:
#   1. a drift alert happened on 3 consecutive days, OR
#   2. accuracy on freshly labelled data dropped by more than 5 percentage points
#      below the accuracy at deployment (0.8865 -> retrain if below 0.8365).
# A day counts as "drift alert" if any drift check that day raised an alert.

import json
from datetime import date, timedelta
from pathlib import Path

CONSECUTIVE_DAYS = 3
MAX_ACCURACY_DROP = 0.05


def daily_alerts(alerts_path):
    days = {}
    with Path(alerts_path).open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                d = date.fromisoformat(r["day"] or r["checked_at"][:10])
                days[d] = days.get(d, False) or r["alert"]
    return days


def longest_alert_streak(days):
    best = run = 0
    prev = None
    for d in sorted(days):
        if days[d]:
            run = run + 1 if prev is not None and d - prev == timedelta(days=1) and days[prev] else 1
        else:
            run = 0
        best = max(best, run)
        prev = d
    return best


def should_retrain(days, baseline_acc=None, current_acc=None):
    reasons = []
    streak = longest_alert_streak(days)
    if streak >= CONSECUTIVE_DAYS:
        reasons.append(f"drift alert on {streak} consecutive days (limit {CONSECUTIVE_DAYS})")
    if baseline_acc is not None and current_acc is not None and baseline_acc - current_acc > MAX_ACCURACY_DROP:
        reasons.append(f"accuracy dropped {baseline_acc - current_acc:.3f} (> {MAX_ACCURACY_DROP})")
    return bool(reasons), reasons
