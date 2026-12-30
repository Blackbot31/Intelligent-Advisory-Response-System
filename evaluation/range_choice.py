"""
Chooses how the likely range learns from local errors. Uses COVID-19 and mpox only.

    python -m evaluation.range_choice

Compares the number of starting errors and the speed of the moving target.
The lowest average interval score wins.
"""
import json
import os

import numpy as np

import subsystems.outcome as outcome
from evaluation.data import load
from evaluation.outcome_study import NET, RESULTS, fixed_width

if __name__ == "__main__":
    errors = {}
    for name in ("covid_dev", "covid", "mpox"):
        _, _, future, averages, _, area, week = load(name)
        errors[name] = (np.abs(outcome.log_error(NET.weekly_totals(NET.roll(averages, 14)), future.sum(1))), area, week)
    interval_score = lambda e, w: float((2 * w + 10 * np.maximum(e - w, 0)).mean())
    fixed, out = fixed_width(), {}
    base = {n: interval_score(errors[n][0], np.full(len(errors[n][0]), fixed)) for n in ("covid", "mpox")}
    for n0 in (5, 10, 20, 40):
        prior = np.quantile(errors["covid_dev"][0], (np.arange(n0) + 0.5) / n0)
        for gamma in (0, 0.02, 0.05):
            outcome.GAMMA, row = gamma, {}
            for name in ("covid", "mpox"):
                e, area, week = errors[name]
                w = np.empty(len(e))
                for a in np.unique(area):
                    w[area == a] = outcome.local_widths(week[area == a], e[area == a], prior)
                row[name] = {"inside": round(float((e <= w).mean()), 3), "score": round(interval_score(e, w) / base[name], 3)}
            row["average"] = round((row["covid"]["score"] + row["mpox"]["score"]) / 2, 4)
            out[f"{n0} starting errors, speed {gamma}"] = row
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "range_choice.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k in sorted(out, key=lambda k: out[k]["average"]):
        print(k, out[k])
