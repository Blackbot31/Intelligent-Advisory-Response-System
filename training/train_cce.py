"""
Trains the Coordination and Control Engine on the 27 scenarios.

    python -m training.train_cce

Each scenario is one step. Actions are chosen epsilon-greedily so that all four
are tried, and the reward is +1 for the recommended action and -1 for any other.
"""
import numpy as np

from subsystems.cce import CoordinationControlEngine
from training.scenarios import SCENARIOS


def train(episodes=4000, seed=0, verbose=True):
    import random
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)

    cce = CoordinationControlEngine(state_size=10, action_size=4)
    X = [s["state"] for s in SCENARIOS]
    y = [s["best_action"] for s in SCENARIOS]
    n = len(X)

    for ep in range(episodes):
        i = np.random.randint(n)
        state, best = X[i], y[i]
        action = cce.act(state)                      # epsilon-greedy
        reward = 1.0 if action == best else -1.0     # contrastive reward
        next_state = [max(0, s * 0.95) for s in state]
        cce.remember(state, action, reward, next_state, True)
        cce.replay(batch_size=min(32, len(cce.memory)))

    # greedy accuracy on the expert scenarios
    cce.epsilon = 0.0
    import torch
    correct = 0
    for s in SCENARIOS:
        with torch.no_grad():
            q = cce.model(torch.FloatTensor(s["state"]).unsqueeze(0)).numpy()[0]
        if int(np.argmax(q)) == s["best_action"]:
            correct += 1
    acc = correct / n * 100

    cce.save_model()
    if verbose:
        print(f"CCE trained for {episodes} episodes.")
        print(f"  Fit accuracy on {n} expert scenarios: {acc:.1f}%")
        print(f"  Model saved: models/cce_model.pt")
    return acc


if __name__ == "__main__":
    train()
