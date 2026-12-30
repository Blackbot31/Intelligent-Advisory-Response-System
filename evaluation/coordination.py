"""
Compares the learned coordination policy with the rule on the 27 scenarios,
and tests the review gate.

    python -m evaluation.coordination
"""
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from evaluation.models import CorrectedDQN, SupervisedCCE
from evaluation.outcome_study import RESULTS
from subsystems.cce import rule_action
from training.scenarios import SCENARIOS

SEEDS = range(5)


def measures(y, p):
    return [accuracy_score(y, p)] + [f(y, p, average="macro", zero_division=0) for f in (precision_score, recall_score, f1_score)]


def main():
    X = np.array([s["state"] for s in SCENARIOS], dtype=np.float32)
    y = np.array([s["best_action"] for s in SCENARIOS])
    rule = np.array([rule_action(s) for s in X])
    methods = {m: [] for m in ("Random", "Majority class", "Transparent rule", "Deep Q-Network", "Supervised classifier")}
    gate = []
    for seed in SEEDS:
        folds, out = {m: [] for m in methods}, np.zeros(len(y), int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            out[te] = CorrectedDQN(seed=seed).fit(X[tr], y[tr]).predict(X[te])
            guesses = {"Random": np.random.default_rng(seed).integers(0, 4, len(te)),
                       "Majority class": np.full(len(te), np.bincount(y[tr]).argmax()),
                       "Transparent rule": rule[te], "Deep Q-Network": out[te],
                       "Supervised classifier": SupervisedCCE(seed=seed).fit(X[tr], y[tr]).predict(X[te])}
            for m, p in guesses.items():
                folds[m].append(measures(y[te], p))
        for m in methods:
            methods[m].append(np.mean(folds[m], 0))
        same = out == rule
        gate.append([same.mean(), (out == y)[same].mean(), (rule == y)[~same].mean(), (out == y)[~same].mean()])
    result = {
        "scenarios": len(y),
        "methods": {m: dict(zip(("accuracy", "precision", "recall", "f1"), np.mean(v, 0).round(3).tolist())) for m, v in methods.items()},
        "review_gate": dict(zip(("share_agree", "accuracy_when_agree", "rule_accuracy_when_not", "learned_accuracy_when_not"),
                                np.mean(gate, 0).round(3).tolist()))}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "coordination.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
