"""Monthly rolling-origin comparison on the checksum-pinned EIA-930 snapshot."""
import argparse
import calendar
import json
from datetime import datetime, timedelta
from pathlib import Path

from .ingest import read_observations
from .ridge import interval_start_ny
from .simulate import mae, rmse, run_simulation

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/rolling-v2-protocol.json"
DAY = timedelta(days=1)


def test_windows(protocol, month):
    start = datetime.strptime(month, "%Y-%m")
    tune_end = start - 2 * DAY
    tune_start = tune_end - (protocol["tune_days"] - 1) * DAY
    return {
        "fit": (datetime.fromisoformat(protocol["fit_start"]), tune_start - 2 * DAY),
        "tune": (tune_start, tune_end),
        "test": (start, start.replace(day=calendar.monthrange(start.year, start.month)[1])),
    }


def compare(csv):
    protocol = json.loads(PROTOCOL.read_text())
    obs = read_observations(csv, protocol["ba"])
    if obs.sha256 != protocol["snapshot_sha256"]:
        raise ValueError("snapshot checksum mismatch")
    holidays = {date: [] for date in protocol["holiday_interval_start_dates_ny"]}
    folds = []
    for month in protocol["test_months"]:
        sim = run_simulation(obs, protocol["delay_hours"], periods=test_windows(protocol, month))
        summary = sim.summary
        folds.append({key: summary[key] for key in (
            "periods", "fit_rows", "tune_rows", "chosen_alpha", "frozen_digest_sha256",
            "test_scheduled", "test_common_rows", "lags_after_cutoff_used", "overall", "by_horizon")})
        for row in sim.paired:
            date = interval_start_ny(row.case.slot.target).date().isoformat()
            if row.in_common and date in holidays:
                holidays[date].append(row)
    by_holiday = {}
    for date, rows in holidays.items():
        by_holiday[date] = {"common": len(rows)}
        for model in ("ridge", "baseline"):
            errors = [getattr(row, model) - row.case.actual for row in rows]
            by_holiday[date][model] = {"mae_mw": mae(errors), "rmse_mw": rmse(errors)}
    return {"snapshot_sha256": obs.sha256, "folds": folds, "holiday_errors": by_holiday}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.csv), indent=2))
