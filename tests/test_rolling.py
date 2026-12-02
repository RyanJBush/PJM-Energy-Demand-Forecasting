"""Synthetic checks for eia930/rolling.py: fold-window gap arithmetic and checksum refusal.

No real EIA data is read. The module is imported as a whole because its `test_windows`
helper would otherwise be collected by pytest as a test.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from eia930 import rolling

DAY = timedelta(days=1)
FIX = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC = {"fit_start": "2024-01-01", "tune_days": 10}


@pytest.mark.parametrize("month, test_end", [
    ("2024-02", datetime(2024, 2, 29)),
    ("2024-03", datetime(2024, 3, 31)),
    ("2024-04", datetime(2024, 4, 30)),
])
def test_windows_leave_one_unused_origin_date_on_each_side(month, test_end):
    windows = rolling.test_windows(SYNTHETIC, month)
    (fit_start, fit_end), (tune_start, tune_end), (test_start, end) = (
        windows["fit"], windows["tune"], windows["test"])
    assert test_start == datetime.strptime(month, "%Y-%m") and end == test_end
    assert fit_start == datetime(2024, 1, 1)
    # One full origin date unused between tune and test, and between fit and tune.
    assert tune_end == test_start - 2 * DAY
    assert fit_end == tune_start - 2 * DAY
    assert fit_end < tune_start - DAY < tune_start
    # Ten inclusive tuning origin dates.
    assert (tune_end - tune_start) == (SYNTHETIC["tune_days"] - 1) * DAY


def test_windows_for_the_frozen_protocol_months():
    protocol = json.loads(rolling.PROTOCOL.read_text())
    got = {m: rolling.test_windows(protocol, m) for m in protocol["test_months"]}
    august = got["2024-08"]
    assert august["fit"] == (datetime(2024, 7, 9), datetime(2024, 7, 19))
    assert august["tune"] == (datetime(2024, 7, 21), datetime(2024, 7, 30))
    assert august["test"] == (datetime(2024, 8, 1), datetime(2024, 8, 31))
    for windows in got.values():
        assert windows["fit"][1] + 2 * DAY == windows["tune"][0]
        assert windows["tune"][1] + 2 * DAY == windows["test"][0]


def test_compare_refuses_a_snapshot_with_the_wrong_checksum(tmp_path):
    # The synthetic fixture relabelled to the protocol's balancing authority parses cleanly,
    # so the refusal comes from the checksum, before any fold is simulated.
    text = (FIX / "synthetic_eia930.csv").read_text(encoding="utf-8")
    csv = tmp_path / "relabelled.csv"
    csv.write_text(text.replace('"SYN"', '"PJM"'), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot checksum mismatch"):
        rolling.compare(str(csv))
