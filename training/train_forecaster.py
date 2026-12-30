"""
Trains the case forecaster once on COVID-19 curves.

    python -m training.train_forecaster

Uses half of the countries up to 30 June 2021. The network has two layers of
64 tanh units, the same shape as OutbreakRNN. It is written in numpy so that
a run gives the same weights on any machine.
"""
import json
import os

import numpy as np

from evaluation.data import CUT, covid, train_country
from subsystems.rnn import MODELS, Forecaster

UNITS, WINDOW, STEPS, BATCH = 64, 7, 4000, 256


def examples():
    X, Y = [], []
    for country, (days, x) in covid().items():
        if train_country(country):
            s = np.convolve(x[:sum(d <= CUT for d in days)], np.ones(7) / 7, "valid")
            for i in range(len(s) - WINDOW):
                top = s[i:i+WINDOW].max()
                if top >= 3:
                    X.append(s[i:i+WINDOW] / top)
                    Y.append(min(s[i+WINDOW] / top, 4))
    return np.array(X), np.array(Y)[:, None]


def train(seed=0):
    rng, (X, Y) = np.random.default_rng(seed), examples()
    k = 1 / np.sqrt(UNITS)
    size = dict(W1=(1, UNITS), U1=(UNITS, UNITS), b1=(UNITS,), W2=(UNITS, UNITS), U2=(UNITS, UNITS),
                b2=(UNITS,), V=(UNITS, 1), c=(1,))
    p = {n: rng.uniform(-k, k, s) for n, s in size.items()}
    m, v = ({n: np.zeros_like(w) for n, w in p.items()} for _ in range(2))
    for step in range(1, STEPS + 1):
        pick = rng.integers(len(X), size=BATCH)
        x, y, a, b = X[pick], Y[pick], [np.zeros((BATCH, UNITS))], [np.zeros((BATCH, UNITS))]
        for t in range(WINDOW):
            a.append(np.tanh(x[:, t:t+1] @ p["W1"] + a[-1] @ p["U1"] + p["b1"]))
            b.append(np.tanh(a[-1] @ p["W2"] + b[-1] @ p["U2"] + p["b2"]))
        error = 2 * (b[-1] @ p["V"] + p["c"] - y) / BATCH
        g = {n: np.zeros_like(w) for n, w in p.items()}
        g["V"], g["c"] = b[-1].T @ error, error.sum(0)
        db, da = error @ p["V"].T, np.zeros((BATCH, UNITS))
        for t in range(WINDOW, 0, -1):                  # back through time
            z = db * (1 - b[t] ** 2)
            g["W2"] += a[t].T @ z; g["U2"] += b[t-1].T @ z; g["b2"] += z.sum(0)
            q = (da + z @ p["W2"].T) * (1 - a[t] ** 2)
            g["W1"] += x[:, t-1:t].T @ q; g["U1"] += a[t-1].T @ q; g["b1"] += q.sum(0)
            db, da = z @ p["U2"].T, q @ p["U1"].T
        norm = np.sqrt(sum((w ** 2).sum() for w in g.values()))
        rate = 1e-3 * (1 - (step - 1) / STEPS) + 1e-5
        for n in p:                                     # Adam with clipped gradients
            grad = g[n] * min(1, 1 / (norm + 1e-9))
            m[n] = 0.9 * m[n] + 0.1 * grad
            v[n] = 0.999 * v[n] + 0.001 * grad ** 2
            p[n] -= rate * (m[n] / (1 - 0.9 ** step)) / (np.sqrt(v[n] / (1 - 0.999 ** step)) + 1e-8)
    return p


def save_prior(count=20):
    """Evenly spaced errors from later weeks of the training countries, used to start the likely range."""
    from evaluation.data import load
    from subsystems.outcome import log_error
    _, _, future, averages, *_ = load("covid_dev")
    net = Forecaster()
    error = np.abs(log_error(net.weekly_totals(net.roll(averages, 14)), future.sum(1)))
    with open(os.path.join(MODELS, "range_prior.json"), "w") as f:
        json.dump(np.quantile(error, (np.arange(count) + 0.5) / count).round(6).tolist(), f)


if __name__ == "__main__":
    weights = train()
    with open(os.path.join(MODELS, "rnn_forecaster.json"), "w") as f:
        json.dump({n: [list(w.shape), [round(float(z), 5) for z in w.ravel()]] for n, w in weights.items()}, f)
    save_prior()
    print("Saved models/rnn_forecaster.json and models/range_prior.json")
