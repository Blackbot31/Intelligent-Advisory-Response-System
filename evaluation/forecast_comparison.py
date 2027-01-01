"""
Compares the recurrent network with ARIMA and exponential smoothing.

    python -m evaluation.forecast_comparison cholera
    python -m evaluation.forecast_comparison cholera simple

Needs the package statsforecast. The rules are in evaluation/PROTOCOL.md, Part 3.
"simple" uses ARIMA(1,1,0) and a damped trend in place of the automatic choice.
"""
import json
import os
import sys
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

from evaluation import data as source
from evaluation.learning_study import simulate
from evaluation.outcome_study import DRAWS, RESULTS, interval, percent_error, prepare, thin
from subsystems.outcome import log_error, outcome_score

WEEKS, DAYS = 104, 56


def histories(name):
    """Weekly and daily counts of each test week's place up to the decision, in the order of load()."""
    weekly, daily = [], []
    if name in ("covid", "mpox"):
        keep, reports = {"covid": (lambda c, d: not source.train_country(c) and d > source.CUT, 10),
                         "mpox": (lambda c, d: True, 2)}[name]
        for c, (days, x) in getattr(source, name)().items():
            for i in range(28, len(x) - 13, 7):
                w = x[i-28:i]
                if keep(c, days[i]) and w[-7:].sum() >= 20 and (w[-14:] > 0).sum() >= reports and w[-14:-7].sum() > 0:
                    weekly.append(x[i % 7:i].reshape(-1, 7).sum(1)[-WEEKS:])
                    daily.append(x[max(0, i - DAYS):i])
        return weekly, daily
    for v in getattr(source, name)().values():
        for d in sorted(v):
            w = [v.get(d + source.dt.timedelta(7 * k), np.nan) for k in range(-2, 3)]
            if not np.isnan(w).any() and w[2] >= 20 and w[1] >= 1:
                past = []
                while len(past) < WEEKS and not np.isnan(v.get(d - source.dt.timedelta(7 * len(past)), np.nan)):
                    past.append(v[d - source.dt.timedelta(7 * len(past))])
                weekly.append(np.array(past[::-1]))
    return weekly, None


def one(task):
    """Expected count of the next 14 days. Repeats the last week if the method cannot be fitted."""
    from statsforecast.models import ARIMA, AutoARIMA, AutoETS
    method, counts, step, season = task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = {"arima": lambda: AutoARIMA(season_length=season), "smoothing": lambda: AutoETS(season_length=season),
                     "arima110": lambda: ARIMA(order=(1, 1, 0)), "damped": lambda: AutoETS(model="AAN", damped=True)}[method]()
            future = model.forecast(y=np.log(np.asarray(counts, float) + 1), h=14 // step)["mean"]
            total = np.maximum(np.exp(np.minimum(future, 50)) - 1, 0).sum()
            if np.isfinite(total):
                return float(total), False
        except Exception:
            pass
    return float(2 * np.sum(counts[-7 // step:])), True


def run(name, simple, workers):
    from multiprocessing import Pool
    weekly, daily = histories(name)
    jobs = {"ARIMA": [("arima", h, 7, 1) for h in weekly], "Exponential smoothing": [("smoothing", h, 7, 1) for h in weekly]}
    if simple:
        jobs = {"ARIMA(1,1,0)": [("arima110", h, 7, 1) for h in weekly], "Damped trend": [("damped", h, 7, 1) for h in weekly]}
    elif daily:
        jobs["ARIMA, daily counts"] = [("arima", h, 1, 7) for h in daily]
        jobs["Exponential smoothing, daily counts"] = [("smoothing", h, 1, 7) for h in daily]
    with Pool(workers) as pool:
        return weekly, {k: np.array(pool.map(one, v, chunksize=8)) for k, v in jobs.items()}


def study(name, simple=False, workers=2):
    prev, last, future, expected, group, error, local = prepare(name)
    true = future.sum(1)
    weekly, found = run(name, simple, workers)
    assert np.allclose([h[-1] for h in weekly], last) and np.allclose([h[-2] for h in weekly], prev)
    forecasts = {"Recurrent network": expected, "Last week repeated": 2 * last, **{k: v[:, 0] for k, v in found.items()}}
    out = {"disease": name, "weeks": len(true), "methods": {}}
    for k, e in forecasts.items():
        own, aucs, first = np.abs(log_error(e, true)), {}, {}
        for delay in (0, 5):
            scores, effects = [], []
            for draw in range(DRAWS):
                rng = np.random.default_rng(1000 + draw)
                effect = np.where(rng.random(len(true)) < 0.3, 0, rng.uniform(0, 0.8, len(true)))
                scores.append(outcome_score(e, thin(rng, future, effect, delay))); effects.append(effect)
            effects, scores = np.concatenate(effects), np.concatenate(scores)
            used = (effects == 0) | (effects >= 0.4)
            aucs[f"delay_{delay}"] = round(float(roc_auc_score(effects[used] >= 0.4, scores[used])), 3)
            data = (prev, last, future, e, group, own, local)
            share = simulate(np.random.default_rng(3), data, np.arange(len(true)), 1, delay, 4000, (10, 25, 50, 100, 200, 400))
            first[f"delay_{delay}"] = round(float(share["forecast"][3]), 3)
        gap = error - own
        out["methods"][k] = {
            "median_error": percent_error(e, true), "log_error": round(float(own.mean()), 3),
            "network_minus_method": {"mean": round(float(gap.mean()), 3), "CI": interval(group, lambda i: gap[i].mean())},
            "AUC": aucs, "best_action_first_after_100": first,
            "not_fitted": int(found[k][:, 1].sum()) if k in found else 0}
    return out, forecasts


if __name__ == "__main__":
    name, simple = sys.argv[1], "simple" in sys.argv
    result, _ = study(name, simple, int(os.environ.get("IARMS_WORKERS", 2)))
    with open(os.path.join(RESULTS, f"comparison_{name}{'_simple' if simple else ''}.json"), "w") as f:
        json.dump(result, f, indent=1)
    for k, v in result["methods"].items():
        print(name, "|", k, v)
