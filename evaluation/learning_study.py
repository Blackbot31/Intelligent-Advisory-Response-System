"""
Does a better score help the system find the best action?

    python -m evaluation.learning_study cholera

Four actions cut cases by 0, 20, 40 and 60%. Each recorded outcome adds to the
average score of the action taken. The test counts how often the best action
is ranked first after a number of outcomes. Actions are taken at random, or
the stronger ones are taken more often when cases are rising, as in practice.
"clear results only" leaves out results that fall inside the likely range.
This test was added after the main one and is exploratory.
"""
import json
import os
import sys

import numpy as np

from evaluation.outcome_study import RESULTS, before_after, prepare, thin
from subsystems.outcome import log_error, outcome_score

EFFECTS, STEPS = np.array([0, 0.2, 0.4, 0.6]), (10, 25, 50, 100, 200, 400)


def simulate(rng, data, rows, rising, delay, runs, steps):
    """Share of runs in which the best action is ranked first after each number of outcomes."""
    prev, last, future, expected, _, _, local = data
    growth = np.log((last + 1) / (prev + 1))
    growth = (growth - growth.mean()) / growth.std()
    i = rows[rng.integers(len(rows), size=(runs, max(steps)))]
    chance = np.exp(growth[i][..., None] * (EFFECTS - 0.3) / 0.22 * rising)
    chance /= chance.sum(-1, keepdims=True)
    action = (rng.random(i.shape)[..., None] > chance.cumsum(-1)).sum(-1).clip(0, 3)
    seen = thin(rng, future[i.ravel()], EFFECTS[action.ravel()], delay).reshape(i.shape)
    forecast = outcome_score(expected[i], seen)
    clear = np.abs(log_error(expected[i], seen)) > local[i]
    scores = {"before_after": (before_after(2 * last[i], seen), 1), "graded": (outcome_score(2 * last[i], seen), 1),
              "forecast": (forecast, 1), "forecast, clear results only": (forecast, clear)}
    taken, out = action[..., None] == np.arange(4), {}
    for name, (score, use) in scores.items():
        w = taken * (np.ones(i.shape) * use)[..., None]
        total, count = (score[..., None] * w).cumsum(1), w.cumsum(1)
        mean = np.where(count > 0, total / np.maximum(count, 1), 0)[:, np.array(steps) - 1]
        top = mean == mean.max(-1, keepdims=True)
        out[name] = (top[..., 3] / top.sum(-1)).mean(0)
    return out


def study(name):
    data, out = prepare(name), {}
    group = data[4]
    index = [np.flatnonzero(group == g) for g in np.unique(group)]
    for label, rising in (("random", 0), ("stronger when rising", 1)):
        for delay in (0, 5):
            rng = np.random.default_rng(3)
            share = simulate(rng, data, np.arange(len(group)), rising, delay, 4000, STEPS)
            gains = {"forecast over before_after": [], "forecast over graded": [], "all over clear only": []}
            for _ in range(200):                           # resamples whole countries, districts or seasons
                rows = np.concatenate([index[j] for j in rng.integers(len(index), size=len(index))])
                s = {k: v[0] for k, v in simulate(rng, data, rows, rising, delay, 400, (100,)).items()}
                gains["forecast over before_after"].append(s["forecast"] - s["before_after"])
                gains["forecast over graded"].append(s["forecast"] - s["graded"])
                gains["all over clear only"].append(s["forecast"] - s["forecast, clear results only"])
            out[f"{label}, delay {delay}"] = {
                "share": {k: dict(zip(map(str, STEPS), v.round(3).tolist())) for k, v in share.items()},
                "gain_after_100_CI": {k: np.quantile(v, [0.025, 0.975]).round(3).tolist() for k, v in gains.items()}}
    return out


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    result = study(sys.argv[1])
    with open(os.path.join(RESULTS, f"learning_{sys.argv[1]}.json"), "w") as f:
        json.dump(result, f, indent=1)
    for k, v in result.items():
        print(sys.argv[1], "|", k, {m: s["100"] for m, s in v["share"].items()}, v["gain_after_100_CI"])
