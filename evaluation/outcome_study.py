"""
Tests the outcome score, the forecast and the likely range on real case counts.

    python -m evaluation.outcome_study cholera

Real records do not say what an action achieved, so a known effect is added.
Future cases are thinned by a cut that builds up over 7 days. The rules are in
evaluation/PROTOCOL.md.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from evaluation.data import load
from subsystems.outcome import LEVEL, conformal_quantile, load_prior, local_widths, log_error, outcome_score
from subsystems.rnn import Forecaster

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DRAWS, NET = 40, Forecaster()


def before_after(before, after):
    """The score used in the first version of the system."""
    change = after - before
    return np.where(change < 0, 1.0, np.where(change == 0, 0.7, np.maximum(0.1, 0.5 - change / np.maximum(before, 1))))


def interval(groups, statistic, n=400):
    """95% interval from resampling whole countries, districts or seasons."""
    rng, index = np.random.default_rng(0), [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = [statistic(np.concatenate([index[j] for j in rng.integers(len(index), size=len(index))])) for _ in range(n)]
    return [round(float(q), 3) for q in np.quantile(values, [0.025, 0.975])]


def percent_error(predicted, true):
    return round(float(np.median(np.abs(predicted - true) / np.maximum(true, 1)) * 100), 1)


def fixed_width():
    _, _, future, averages, *_ = load("covid_dev")
    expected = NET.weekly_totals(NET.roll(averages, 14))
    return conformal_quantile(np.abs(log_error(expected, future.sum(1))), LEVEL)


def thin(rng, future, effect, delay):
    """Observed counts when cases are cut by `effect` after `delay` days."""
    ramp = np.clip((np.arange(1, 15) - delay) / 7, 0, 1)
    return (rng.binomial(future[:, 0].astype(int), 1 - effect * ramp[:7].mean())
            + rng.binomial(future[:, 1].astype(int), 1 - effect * ramp[7:].mean()))


def prepare(name):
    prev, last, future, averages, group, area, week = load(name)
    expected, true = NET.weekly_totals(NET.roll(averages, 14)), future.sum(1)
    error, prior, local = np.abs(log_error(expected, true)), load_prior(), np.empty(len(true))
    for a in np.unique(area):
        local[area == a] = local_widths(week[area == a], error[area == a], prior)
    return prev, last, future, expected, group, error, local


def study(name):
    prev, last, future, expected, group, error, local = prepare(name)
    true, baseline = future.sum(1), 2 * last
    gain = error - np.abs(log_error(baseline, true))
    widths = {"fixed": np.full(len(true), fixed_width()), "local": local}
    out = {
        "disease": name, "weeks": len(true), "groups": len(np.unique(group)),
        "median_error": {"forecast": percent_error(expected, true), "last_week_repeated": percent_error(baseline, true)},
        "log_error_change": {"mean": round(float(gain.mean()), 3), "CI": interval(group, lambda i: gain[i].mean())},
        "inside_range": {k: {"share": round(float((error <= w).mean()), 3),
                             "CI": interval(group, lambda i: (error <= w)[i].mean())} for k, w in widths.items()}}

    for delay in (0, 5):
        scores = {k: [] for k in ("before_after", "graded", "forecast")}
        effects, single = [], {k: [] for k in widths}
        for draw in range(DRAWS):
            rng = np.random.default_rng(1000 + draw)
            effect = np.where(rng.random(len(true)) < 0.3, 0, rng.uniform(0, 0.8, len(true)))
            seen = thin(rng, future, effect, delay)
            effects.append(effect)
            scores["before_after"].append(before_after(baseline, seen))
            scores["graded"].append(outcome_score(baseline, seen))
            scores["forecast"].append(outcome_score(expected, seen))
            shift = log_error(expected, seen)
            for k, w in widths.items():
                held, credit = np.abs(shift) <= w, shift < -w
                single[k].append([held[effect == 0].mean(), credit[effect == 0].mean(),
                                held[effect >= 0.4].mean(), credit[effect >= 0.4].mean()])
        effects = np.concatenate(effects)
        used = (effects == 0) | (effects >= 0.4)
        strong, groups = effects[used] >= 0.4, np.tile(group, DRAWS)[used]
        scores = {k: np.concatenate(v)[used] for k, v in scores.items()}
        auc = lambda k, i=slice(None): roc_auc_score(strong[i], scores[k][i])
        better = lambda a, b: {"gain": round(auc(a) - auc(b), 3),
                               "CI": interval(groups, lambda i: auc(a, i) - auc(b, i), 200)}
        out[f"delay_{delay}"] = {
            "AUC": {k: round(auc(k), 3) for k in scores},
            "useless_given_full_marks": round(float((scores["before_after"][~strong] == 1).mean()), 3),
            "graded_over_before_after": better("graded", "before_after"),
            "forecast_over_graded": better("forecast", "graded"),
            "single_result": {k: dict(zip(("useless_held", "useless_credited", "strong_held", "strong_credited"),
                                 np.mean(v, 0).round(3).tolist())) for k, v in single.items()}}
    return out


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    result = study(sys.argv[1])
    with open(os.path.join(RESULTS, f"outcome_{sys.argv[1]}.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(sys.argv[1], result["delay_0"]["AUC"], result["inside_range"])
