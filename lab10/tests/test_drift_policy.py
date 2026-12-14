from datetime import date

import numpy as np

from drift import check_drift, psi
from policy import should_retrain

rng = np.random.default_rng(0)
REF = rng.normal(0.29, 0.12, 20000)


def test_no_drift_on_same_distribution():
    r = check_drift(rng.normal(0.29, 0.12, 500), REF)
    assert not r["alert"]


def test_shift_triggers_alert():
    r = check_drift(rng.normal(0.29, 0.12, 500) + 0.2, REF)
    assert r["alert"] and r["ks_p_value"] < 0.01 and r["psi"] > 0.2


def test_psi_zero_for_identical():
    assert psi(REF, REF) < 1e-6


def test_three_consecutive_days_triggers():
    days = {date(2026, 12, 1): True, date(2026, 12, 2): True, date(2026, 12, 3): True}
    assert should_retrain(days)[0]


def test_gap_breaks_streak():
    days = {date(2026, 12, 1): True, date(2026, 12, 2): True,
            date(2026, 12, 3): False, date(2026, 12, 4): True}
    assert not should_retrain(days)[0]


def test_missing_day_breaks_streak():
    days = {date(2026, 12, 1): True, date(2026, 12, 2): True, date(2026, 12, 4): True}
    assert not should_retrain(days)[0]


def test_accuracy_drop_triggers():
    assert should_retrain({}, baseline_acc=0.8865, current_acc=0.83)[0]
    assert not should_retrain({}, baseline_acc=0.8865, current_acc=0.85)[0]
