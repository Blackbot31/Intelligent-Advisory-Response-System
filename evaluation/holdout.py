"""
Trains on the 27 scenarios and tests on 600 synthetic outbreak states.

    python -m evaluation.holdout

The label of each state is given by the transparent rule, so this test shows
how well a learned model recovers the rule. It is not a test on field data.
"""
import json
import os

import numpy as np
from sklearn.metrics import confusion_matrix

from evaluation.coordination import measures
from evaluation.models import CorrectedDQN, SupervisedCCE
from evaluation.outcome_study import RESULTS
from subsystems.cce import rule_action
from training.scenarios import SCENARIOS


def synthetic_states(n=600, seed=42, noise=0.05):
    """Risk and supply are drawn evenly. The other measures follow risk, with noise."""
    rng, X = np.random.default_rng(seed), np.zeros((n, 10), dtype=np.float32)
    for i in range(n):
        risk, supply, days = rng.uniform(0.05, 0.98), rng.uniform(0.05, 0.95), rng.integers(1, 45)
        cases = max(1, int(rng.normal(risk * 700, 60)))
        deaths = max(0, int(cases * risk * rng.uniform(0.05, 0.15)))
        hospitals = max(1, int(rng.normal(8 - risk * 6, 1)))
        personnel = max(1, int(rng.normal(50 - risk * 45, 4)))
        resources = np.clip(supply + rng.normal(0, noise), 0, 1)
        coordination = rng.uniform(0.1, 0.9)
        response = np.clip(0.2 + risk * 0.7 + rng.normal(0, noise), 0, 1)
        X[i] = [cases, deaths, resources, hospitals, personnel, risk, supply, coordination, days, response]
    return X, np.array([rule_action(x) for x in X])


def main():
    X = np.array([s["state"] for s in SCENARIOS], dtype=np.float32)
    y = np.array([s["best_action"] for s in SCENARIOS])
    Xt, yt = synthetic_states()
    learned = CorrectedDQN(seed=0).fit(X, y)
    guesses = {"Random": np.random.default_rng(0).integers(0, 4, len(yt)),
               "Majority class": np.full(len(yt), np.bincount(y).argmax()),
               "Transparent rule": np.array([rule_action(x) for x in Xt]),
               "Deep Q-Network": learned.predict(Xt),
               "Supervised classifier": SupervisedCCE(seed=0).fit(X, y).predict(Xt)}
    result = {
        "states": len(yt),
        "fit_accuracy_on_27_scenarios": round(float((learned.predict(X) == y).mean()), 3),
        "methods": {m: dict(zip(("accuracy", "precision", "recall", "f1"), np.round(measures(yt, p), 3).tolist()))
                    for m, p in guesses.items()},
        "confusion_deep_q_network": confusion_matrix(yt, guesses["Deep Q-Network"], labels=range(4)).tolist(),
        "learning_curve": [[e, round(a, 3)] for e, a in learned.learning_curve]}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "holdout.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "learning_curve"}, indent=1))


if __name__ == "__main__":
    main()
